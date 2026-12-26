package router

import (
	"context"
	"database/sql"
	"errors"
	"math/rand/v2"
	"strings"
	"sync"
	"time"

	"github.com/crushthenet/aura-ai/stats"
)

const (
	defaultTopN             = 3
	defaultMinCallsPerModel = 3
	defaultEpsilon          = 0.15
)

// Reason explains why a model was chosen by AdaptiveRouter.
type Reason string

const (
	// ReasonColdStart indicates the model has fewer than MinCallsPerModel recorded calls.
	ReasonColdStart Reason = "cold_start"
	// ReasonExplore indicates an epsilon-greedy exploration pick outside TopN.
	ReasonExplore Reason = "explore"
	// ReasonExploit indicates a pick from the TopN highest-ranked models.
	ReasonExploit Reason = "exploit"
)

// Selection represents a single model chosen by AdaptiveRouter.
type Selection struct {
	Model  string
	Reason Reason
	Score  float64
	Calls  int
}

// Config configures an AdaptiveRouter.
type Config struct {
	// DB is the *sql.DB containing the ai_call_metrics table (SQLite or Postgres).
	DB *sql.DB

	// Candidates is the pool of OpenRouter model slugs eligible for selection.
	Candidates []string

	// Weights configures leaderboard scoring. If all zero, stats.DefaultWeights() is used.
	Weights stats.Weights

	// TopN is the number of top-ranked warm models eligible for exploitation picks.
	// Defaults to 3 (clamped to len(Candidates)).
	TopN int

	// MinCallsPerModel is the minimum number of recorded calls required before
	// a candidate leaves the cold-start phase. Defaults to 3.
	// Set to a negative value (e.g. -1) to disable cold-start prioritization.
	MinCallsPerModel int

	// Epsilon is the probability in [0.0, 1.0] of exploring a warm model outside TopN.
	// Defaults to 0.15 when 0 and DisableExplore is false.
	Epsilon float64

	// DisableExplore forces 0% exploration (strict TopN exploitation once warm).
	DisableExplore bool

	// CacheTTL optionally caches stats.RankModels results per use case to avoid
	// querying ai_call_metrics on every call. Zero disables caching.
	CacheTTL time.Duration
}

type cacheEntry struct {
	ranked    []stats.RankedModel
	expiresAt time.Time
}

// AdaptiveRouter selects models from a candidate pool using cold-start
// prioritization, Top-N exploitation, and epsilon-greedy exploration backed
// by stats.RankModels.
type AdaptiveRouter struct {
	db             *sql.DB
	candidates     []string
	weights        stats.Weights
	topN           int
	minCalls       int
	epsilon        float64
	disableExplore bool
	cacheTTL       time.Duration

	mu    sync.RWMutex
	cache map[string]cacheEntry

	// Overridable in tests for deterministic behavior.
	nowFn       func() time.Time
	randFloatFn func() float64
	randIntnFn  func(int) int
}

// New creates a new AdaptiveRouter.
func New(cfg Config) (*AdaptiveRouter, error) {
	if cfg.DB == nil {
		return nil, errors.New("auraai/router: DB is required")
	}

	candidates := dedupeCandidates(cfg.Candidates)
	if len(candidates) == 0 {
		return nil, errors.New("auraai/router: at least one candidate model is required")
	}

	topN := cfg.TopN
	if topN <= 0 {
		topN = defaultTopN
	}
	if topN > len(candidates) {
		topN = len(candidates)
	}

	minCalls := cfg.MinCallsPerModel
	if minCalls == 0 {
		minCalls = defaultMinCallsPerModel
	} else if minCalls < 0 {
		minCalls = 0
	}

	epsilon := cfg.Epsilon
	if cfg.DisableExplore {
		epsilon = 0
	} else if epsilon <= 0 {
		epsilon = defaultEpsilon
	} else if epsilon > 1 {
		epsilon = 1
	}

	return &AdaptiveRouter{
		db:             cfg.DB,
		candidates:     candidates,
		weights:        cfg.Weights,
		topN:           topN,
		minCalls:       minCalls,
		epsilon:        epsilon,
		disableExplore: cfg.DisableExplore,
		cacheTTL:       cfg.CacheTTL,
		cache:          make(map[string]cacheEntry),
		nowFn:          time.Now,
		randFloatFn:    rand.Float64,
		randIntnFn:     rand.IntN,
	}, nil
}

// SelectModel picks a single model for useCase using cold-start, Top-N, and epsilon-greedy logic.
func (r *AdaptiveRouter) SelectModel(ctx context.Context, useCase string) (Selection, error) {
	sels, err := r.SelectModels(ctx, useCase, 1)
	if err != nil {
		return Selection{}, err
	}
	return sels[0], nil
}

// SelectModels picks up to count distinct models for useCase (clamped to len(Candidates)).
// Useful for parallel multi-model generation or A/B fan-out.
func (r *AdaptiveRouter) SelectModels(ctx context.Context, useCase string, count int) ([]Selection, error) {
	if count <= 0 {
		return nil, errors.New("auraai/router: count must be >= 1")
	}
	if count > len(r.candidates) {
		count = len(r.candidates)
	}

	ranked, err := r.getRanked(ctx, useCase)
	if err != nil {
		return nil, err
	}

	// Split candidates into cold-start (< minCalls) and warm (>= minCalls).
	var cold, warm []stats.RankedModel
	for _, m := range ranked {
		if m.Stats.CallCount < r.minCalls {
			cold = append(cold, m)
		} else {
			warm = append(warm, m)
		}
	}

	// Split warm models into TopN (exploit pool) and rest (explore pool).
	topLimit := r.topN
	if topLimit > len(warm) {
		topLimit = len(warm)
	}
	topPool := append([]stats.RankedModel(nil), warm[:topLimit]...)
	restPool := append([]stats.RankedModel(nil), warm[topLimit:]...)

	selections := make([]Selection, 0, count)
	for len(selections) < count {
		// 1. Cold-start priority: pick randomly among the lowest-call-count cold candidates.
		if len(cold) > 0 {
			picked, remaining := r.pickColdStart(cold)
			cold = remaining
			selections = append(selections, Selection{
				Model:  picked.Model,
				Reason: ReasonColdStart,
				Score:  picked.Score,
				Calls:  picked.Stats.CallCount,
			})
			continue
		}

		// 2. Epsilon-greedy exploration outside TopN.
		if !r.disableExplore && len(restPool) > 0 && r.randFloatFn() < r.epsilon {
			idx := r.randIntnFn(len(restPool))
			picked := restPool[idx]
			restPool = removeAt(restPool, idx)
			selections = append(selections, Selection{
				Model:  picked.Model,
				Reason: ReasonExplore,
				Score:  picked.Score,
				Calls:  picked.Stats.CallCount,
			})
			continue
		}

		// 3. Exploit from TopN.
		if len(topPool) > 0 {
			idx := r.randIntnFn(len(topPool))
			picked := topPool[idx]
			topPool = removeAt(topPool, idx)
			selections = append(selections, Selection{
				Model:  picked.Model,
				Reason: ReasonExploit,
				Score:  picked.Score,
				Calls:  picked.Stats.CallCount,
			})
			continue
		}

		// 4. If count > TopN and topPool is exhausted, fill remaining slots from restPool.
		if len(restPool) > 0 {
			idx := r.randIntnFn(len(restPool))
			picked := restPool[idx]
			restPool = removeAt(restPool, idx)
			selections = append(selections, Selection{
				Model:  picked.Model,
				Reason: ReasonExplore,
				Score:  picked.Score,
				Calls:  picked.Stats.CallCount,
			})
			continue
		}

		break
	}

	return selections, nil
}

// InvalidateCache clears all cached leaderboard rankings.
func (r *AdaptiveRouter) InvalidateCache() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cache = make(map[string]cacheEntry)
}

func (r *AdaptiveRouter) getRanked(ctx context.Context, useCase string) ([]stats.RankedModel, error) {
	if r.cacheTTL > 0 {
		now := r.nowFn()
		r.mu.RLock()
		entry, ok := r.cache[useCase]
		r.mu.RUnlock()
		if ok && now.Before(entry.expiresAt) {
			return entry.ranked, nil
		}
	}

	ranked, err := stats.RankModels(ctx, r.db, stats.RankQuery{
		UseCase:    useCase,
		Candidates: r.candidates,
		Weights:    r.weights,
	})
	if err != nil {
		return nil, err
	}

	if r.cacheTTL > 0 {
		r.mu.Lock()
		r.cache[useCase] = cacheEntry{
			ranked:    ranked,
			expiresAt: r.nowFn().Add(r.cacheTTL),
		}
		r.mu.Unlock()
	}

	return ranked, nil
}

func (r *AdaptiveRouter) pickColdStart(cold []stats.RankedModel) (stats.RankedModel, []stats.RankedModel) {
	minCount := cold[0].Stats.CallCount
	for _, m := range cold[1:] {
		if m.Stats.CallCount < minCount {
			minCount = m.Stats.CallCount
		}
	}

	tiedIndices := make([]int, 0, len(cold))
	for i, m := range cold {
		if m.Stats.CallCount == minCount {
			tiedIndices = append(tiedIndices, i)
		}
	}

	chosenIdx := tiedIndices[r.randIntnFn(len(tiedIndices))]
	picked := cold[chosenIdx]
	return picked, removeAt(cold, chosenIdx)
}

func removeAt(slice []stats.RankedModel, idx int) []stats.RankedModel {
	out := make([]stats.RankedModel, 0, len(slice)-1)
	out = append(out, slice[:idx]...)
	out = append(out, slice[idx+1:]...)
	return out
}

func dedupeCandidates(raw []string) []string {
	seen := make(map[string]struct{}, len(raw))
	out := make([]string, 0, len(raw))
	for _, c := range raw {
		trimmed := strings.TrimSpace(c)
		if trimmed == "" {
			continue
		}
		if _, dup := seen[trimmed]; dup {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	return out
}
