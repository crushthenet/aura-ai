package stats

import (
	"context"
	"database/sql"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strings"
)

// ModelStats holds aggregated telemetry metrics for a single model.
type ModelStats struct {
	Model           string
	CallCount       int
	SuccessCount    int
	SuccessRate     float64 // 0.0 to 100.0
	AvgTTFTMs       float64
	MedianTTFTMs    float64
	AvgLatencyMs    float64
	AvgTokensPerSec float64
	AvgCostUSD      float64
	TotalSpendUSD   float64
	FeedbackCount   int
	AvgFeedback     float64
	HasFeedback     bool
}

// Weights configures the relative importance of each ranking dimension.
// Weights are automatically normalized to sum to 1.0.
type Weights struct {
	Feedback    float64
	Speed       float64
	Cost        float64
	Reliability float64
}

// DefaultWeights returns the default balanced leaderboard weights.
func DefaultWeights() Weights {
	return Weights{
		Feedback:    0.45,
		Speed:       0.25,
		Cost:        0.20,
		Reliability: 0.10,
	}
}

// RankQuery configures a model leaderboard ranking query.
type RankQuery struct {
	// UseCase filters metrics to a specific task tag. If empty, all use cases are included.
	UseCase string
	// Candidates optionally restricts ranking to a specific pool of model slugs.
	// Candidate models with no recorded calls yet are included with neutral scores.
	Candidates []string
	// Weights configures scoring weights. If all zero, DefaultWeights() is used.
	Weights Weights
	// Limit optionally caps the number of returned ranked models (0 = no limit).
	Limit int
}

// RankedModel pairs a model's composite leaderboard score with its underlying stats.
type RankedModel struct {
	Model            string
	Score            float64
	FeedbackScore    float64
	SpeedScore       float64
	CostScore        float64
	ReliabilityScore float64
	Stats            ModelStats
}

type rawMetricRow struct {
	model         string
	status        string
	ttftMs        int64
	latencyMs     int64
	tokensPerSec  float64
	costUSD       float64
	feedbackScore sql.NullFloat64
}

// GetModelStats queries ai_call_metrics and returns per-model aggregated statistics
// for the given useCase (or across all use cases if useCase is empty).
// Works with both SQLite and PostgreSQL *sql.DB connections.
func GetModelStats(ctx context.Context, db *sql.DB, useCase string) ([]ModelStats, error) {
	var (
		rows *sql.Rows
		err  error
	)

	if useCase == "" {
		rows, err = db.QueryContext(ctx, `
			SELECT model_requested, status, ttft_ms, total_latency_ms, tokens_per_sec, cost_usd, feedback_score
			FROM ai_call_metrics
		`)
	} else {
		q := fmt.Sprintf(`
			SELECT model_requested, status, ttft_ms, total_latency_ms, tokens_per_sec, cost_usd, feedback_score
			FROM ai_call_metrics
			WHERE use_case = %s
		`, placeholder(db, 1))
		rows, err = db.QueryContext(ctx, q, useCase)
	}
	if err != nil {
		return nil, fmt.Errorf("auraai/stats: query ai_call_metrics: %w", err)
	}
	defer rows.Close()

	type accum struct {
		callCount    int
		successCount int
		ttfts        []float64
		sumTTFT      float64
		sumLatency   float64
		sumTPS       float64
		tpsCount     int
		totalSpend   float64
		fbCount      int
		sumFeedback  float64
	}

	byModel := make(map[string]*accum)

	for rows.Next() {
		var r rawMetricRow
		if err := rows.Scan(&r.model, &r.status, &r.ttftMs, &r.latencyMs, &r.tokensPerSec, &r.costUSD, &r.feedbackScore); err != nil {
			return nil, fmt.Errorf("auraai/stats: scan metric row: %w", err)
		}

		a, ok := byModel[r.model]
		if !ok {
			a = &accum{}
			byModel[r.model] = a
		}

		a.callCount++
		if r.status == "success" {
			a.successCount++
		}
		a.ttfts = append(a.ttfts, float64(r.ttftMs))
		a.sumTTFT += float64(r.ttftMs)
		a.sumLatency += float64(r.latencyMs)
		if r.tokensPerSec > 0 {
			a.sumTPS += r.tokensPerSec
			a.tpsCount++
		}
		a.totalSpend += r.costUSD
		if r.feedbackScore.Valid {
			a.fbCount++
			a.sumFeedback += r.feedbackScore.Float64
		}
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("auraai/stats: iterate metric rows: %w", err)
	}

	result := make([]ModelStats, 0, len(byModel))
	for model, a := range byModel {
		ms := ModelStats{
			Model:         model,
			CallCount:     a.callCount,
			SuccessCount:  a.successCount,
			SuccessRate:   (float64(a.successCount) / float64(a.callCount)) * 100.0,
			AvgTTFTMs:     a.sumTTFT / float64(a.callCount),
			MedianTTFTMs:  median(a.ttfts),
			AvgLatencyMs:  a.sumLatency / float64(a.callCount),
			AvgCostUSD:    a.totalSpend / float64(a.callCount),
			TotalSpendUSD: a.totalSpend,
			FeedbackCount: a.fbCount,
			HasFeedback:   a.fbCount > 0,
		}
		if a.tpsCount > 0 {
			ms.AvgTokensPerSec = a.sumTPS / float64(a.tpsCount)
		}
		if a.fbCount > 0 {
			ms.AvgFeedback = a.sumFeedback / float64(a.fbCount)
		}
		result = append(result, ms)
	}

	sort.Slice(result, func(i, j int) bool {
		return result[i].Model < result[j].Model
	})
	return result, nil
}

// RankModels queries model stats and ranks them by normalized feedback (higher is better),
// speed (lower median TTFT is better), cost (lower avg cost is better), and reliability
// (higher success rate is better) using the configured Weights.
func RankModels(ctx context.Context, db *sql.DB, query RankQuery) ([]RankedModel, error) {
	allStats, err := GetModelStats(ctx, db, query.UseCase)
	if err != nil {
		return nil, err
	}

	statsMap := make(map[string]ModelStats, len(allStats))
	for _, s := range allStats {
		statsMap[s.Model] = s
	}

	var pool []ModelStats
	if len(query.Candidates) > 0 {
		seen := make(map[string]struct{}, len(query.Candidates))
		for _, c := range query.Candidates {
			if _, dup := seen[c]; dup {
				continue
			}
			seen[c] = struct{}{}
			if s, ok := statsMap[c]; ok {
				pool = append(pool, s)
			} else {
				pool = append(pool, ModelStats{Model: c})
			}
		}
	} else {
		pool = allStats
	}

	if len(pool) == 0 {
		return nil, nil
	}

	w := normalizeWeights(query.Weights)

	// Compute min/max ranges across models that have recorded calls.
	var (
		minCost, maxCost       = math.Inf(1), math.Inf(-1)
		minTTFT, maxTTFT       = math.Inf(1), math.Inf(-1)
		minFB, maxFB           = math.Inf(1), math.Inf(-1)
		hasObserved, hasAnyFB  bool
	)

	for _, s := range pool {
		if s.CallCount == 0 {
			continue
		}
		hasObserved = true
		if s.AvgCostUSD < minCost {
			minCost = s.AvgCostUSD
		}
		if s.AvgCostUSD > maxCost {
			maxCost = s.AvgCostUSD
		}
		if s.MedianTTFTMs < minTTFT {
			minTTFT = s.MedianTTFTMs
		}
		if s.MedianTTFTMs > maxTTFT {
			maxTTFT = s.MedianTTFTMs
		}
		if s.HasFeedback {
			hasAnyFB = true
			if s.AvgFeedback < minFB {
				minFB = s.AvgFeedback
			}
			if s.AvgFeedback > maxFB {
				maxFB = s.AvgFeedback
			}
		}
	}

	ranked := make([]RankedModel, 0, len(pool))
	for _, s := range pool {
		var costScore, speedScore, fbScore, relScore float64

		if s.CallCount == 0 || !hasObserved {
			// Cold-start candidate: neutral scores across all dimensions.
			costScore = 0.5
			speedScore = 0.5
			fbScore = 0.5
			relScore = 0.5
		} else {
			relScore = s.SuccessRate / 100.0
			costScore = normalizeLowerBetter(s.AvgCostUSD, minCost, maxCost)
			speedScore = normalizeLowerBetter(s.MedianTTFTMs, minTTFT, maxTTFT)

			if !hasAnyFB || !s.HasFeedback {
				fbScore = 0.5
			} else if maxFB == minFB {
				if s.AvgFeedback > 0 {
					fbScore = 1.0
				} else if s.AvgFeedback < 0 {
					fbScore = 0.0
				} else {
					fbScore = 0.5
				}
			} else {
				fbScore = (s.AvgFeedback - minFB) / (maxFB - minFB)
			}
		}

		composite := w.Feedback*fbScore + w.Speed*speedScore + w.Cost*costScore + w.Reliability*relScore
		ranked = append(ranked, RankedModel{
			Model:            s.Model,
			Score:            composite,
			FeedbackScore:    fbScore,
			SpeedScore:       speedScore,
			CostScore:        costScore,
			ReliabilityScore: relScore,
			Stats:            s,
		})
	}

	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].Score != ranked[j].Score {
			return ranked[i].Score > ranked[j].Score
		}
		if ranked[i].Stats.SuccessRate != ranked[j].Stats.SuccessRate {
			return ranked[i].Stats.SuccessRate > ranked[j].Stats.SuccessRate
		}
		if ranked[i].Stats.AvgCostUSD != ranked[j].Stats.AvgCostUSD {
			return ranked[i].Stats.AvgCostUSD < ranked[j].Stats.AvgCostUSD
		}
		return ranked[i].Model < ranked[j].Model
	})

	if query.Limit > 0 && len(ranked) > query.Limit {
		ranked = ranked[:query.Limit]
	}
	return ranked, nil
}

func normalizeLowerBetter(val, minVal, maxVal float64) float64 {
	if maxVal <= minVal {
		return 1.0
	}
	return (maxVal - val) / (maxVal - minVal)
}

func normalizeWeights(w Weights) Weights {
	sum := w.Feedback + w.Speed + w.Cost + w.Reliability
	if sum <= 0 {
		w = DefaultWeights()
		sum = w.Feedback + w.Speed + w.Cost + w.Reliability
	}
	return Weights{
		Feedback:    w.Feedback / sum,
		Speed:       w.Speed / sum,
		Cost:        w.Cost / sum,
		Reliability: w.Reliability / sum,
	}
}

func median(vals []float64) float64 {
	n := len(vals)
	if n == 0 {
		return 0
	}
	cp := make([]float64, n)
	copy(cp, vals)
	sort.Float64s(cp)
	mid := n / 2
	if n%2 == 0 {
		return (cp[mid-1] + cp[mid]) / 2.0
	}
	return cp[mid]
}

func placeholder(db *sql.DB, index int) string {
	if db == nil {
		return "?"
	}
	typeName, pkgPath := driverIdentity(db.Driver())
	if isPostgresDriver(typeName, pkgPath) {
		return fmt.Sprintf("$%d", index)
	}
	return "?"
}

func driverIdentity(d any) (typeName, pkgPath string) {
	if d == nil {
		return "", ""
	}
	t := reflect.TypeOf(d)
	typeName = t.String()
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	pkgPath = t.PkgPath()
	return typeName, pkgPath
}

func isPostgresDriver(typeName, pkgPath string) bool {
	lt := strings.ToLower(typeName)
	lp := strings.ToLower(pkgPath)

	for _, needle := range []string{"pgx", "postgres", "lib/pq", "pgdriver"} {
		if strings.Contains(lp, needle) {
			return true
		}
	}
	for _, needle := range []string{"pg", "pq", "postgres"} {
		if strings.Contains(lt, needle) {
			return true
		}
	}
	return false
}
