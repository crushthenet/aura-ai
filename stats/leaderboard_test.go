package stats

import (
	"context"
	"database/sql"
	"math"
	"testing"
	"time"

	auraai "github.com/crushthenet/aura-ai"
	"github.com/crushthenet/aura-ai/sink"
	_ "modernc.org/sqlite"
)

func seedMetrics(t *testing.T, db *sql.DB) {
	t.Helper()
	ctx := context.Background()
	s := sink.NewSQLiteSink(db)
	if err := s.Migrate(ctx); err != nil {
		t.Fatalf("migrate: %v", err)
	}

	records := []struct {
		metric auraai.CallMetric
		score  *float64
	}{
		// model-fast-cheap: 2/2 success, fast (100ms, 140ms -> med 120ms), cheap ($0.0001), great feedback (5.0)
		{
			metric: auraai.CallMetric{
				ID: "c1", UseCase: "idea_to_prompts", ModelRequested: "model-fast-cheap", ModelServed: "model-fast-cheap",
				TTFTMs: 100, TotalLatencyMs: 200, TokensPerSec: 80, CostUSD: 0.0001, Status: auraai.StatusSuccess, AttemptCount: 1, CreatedAt: time.Now(),
			},
			score: ptrFloat(5.0),
		},
		{
			metric: auraai.CallMetric{
				ID: "c2", UseCase: "idea_to_prompts", ModelRequested: "model-fast-cheap", ModelServed: "model-fast-cheap",
				TTFTMs: 140, TotalLatencyMs: 240, TokensPerSec: 70, CostUSD: 0.0001, Status: auraai.StatusSuccess, AttemptCount: 1, CreatedAt: time.Now(),
			},
			score: ptrFloat(5.0),
		},
		// model-slow-expensive: 2/2 success, slow (900ms, 1100ms -> med 1000ms), expensive ($0.01), lower feedback (2.0)
		{
			metric: auraai.CallMetric{
				ID: "c3", UseCase: "idea_to_prompts", ModelRequested: "model-slow-expensive", ModelServed: "model-slow-expensive",
				TTFTMs: 900, TotalLatencyMs: 1200, TokensPerSec: 20, CostUSD: 0.01, Status: auraai.StatusSuccess, AttemptCount: 1, CreatedAt: time.Now(),
			},
			score: ptrFloat(2.0),
		},
		{
			metric: auraai.CallMetric{
				ID: "c4", UseCase: "idea_to_prompts", ModelRequested: "model-slow-expensive", ModelServed: "model-slow-expensive",
				TTFTMs: 1100, TotalLatencyMs: 1400, TokensPerSec: 20, CostUSD: 0.01, Status: auraai.StatusSuccess, AttemptCount: 1, CreatedAt: time.Now(),
			},
			score: ptrFloat(2.0),
		},
		// model-flaky: 1/2 success (50%), medium speed (500ms), medium cost ($0.002), medium feedback (3.5)
		{
			metric: auraai.CallMetric{
				ID: "c5", UseCase: "idea_to_prompts", ModelRequested: "model-flaky", ModelServed: "model-flaky",
				TTFTMs: 500, TotalLatencyMs: 600, TokensPerSec: 40, CostUSD: 0.002, Status: auraai.StatusSuccess, AttemptCount: 1, CreatedAt: time.Now(),
			},
			score: ptrFloat(3.5),
		},
		{
			metric: auraai.CallMetric{
				ID: "c6", UseCase: "idea_to_prompts", ModelRequested: "model-flaky", ModelServed: "model-flaky",
				TTFTMs: 500, TotalLatencyMs: 500, TokensPerSec: 0, CostUSD: 0.0, Status: auraai.StatusHTTPError, HTTPStatus: 503, AttemptCount: 1, CreatedAt: time.Now(),
			},
		},
		// Different use case: should be excluded when filtering by "idea_to_prompts"
		{
			metric: auraai.CallMetric{
				ID: "c7", UseCase: "other_task", ModelRequested: "model-other", ModelServed: "model-other",
				TTFTMs: 50, TotalLatencyMs: 60, TokensPerSec: 100, CostUSD: 0.00001, Status: auraai.StatusSuccess, AttemptCount: 1, CreatedAt: time.Now(),
			},
			score: ptrFloat(5.0),
		},
	}

	for _, rec := range records {
		if err := s.Record(ctx, rec.metric); err != nil {
			t.Fatalf("record %s: %v", rec.metric.ID, err)
		}
		if rec.score != nil {
			if err := s.RecordFeedback(ctx, rec.metric.ID, *rec.score, ""); err != nil {
				t.Fatalf("feedback %s: %v", rec.metric.ID, err)
			}
		}
	}
}

func ptrFloat(v float64) *float64 { return &v }

func TestGetModelStats(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	defer db.Close()

	seedMetrics(t, db)

	list, err := GetModelStats(context.Background(), db, "idea_to_prompts")
	if err != nil {
		t.Fatalf("GetModelStats error: %v", err)
	}
	if len(list) != 3 {
		t.Fatalf("expected 3 models for idea_to_prompts, got %d", len(list))
	}

	byModel := make(map[string]ModelStats)
	for _, m := range list {
		byModel[m.Model] = m
	}

	fc := byModel["model-fast-cheap"]
	if fc.CallCount != 2 || fc.SuccessRate != 100.0 || fc.MedianTTFTMs != 120.0 || math.Abs(fc.TotalSpendUSD-0.0002) > 1e-9 || fc.AvgFeedback != 5.0 {
		t.Errorf("unexpected stats for model-fast-cheap: %+v", fc)
	}

	flaky := byModel["model-flaky"]
	if flaky.CallCount != 2 || flaky.SuccessRate != 50.0 || flaky.FeedbackCount != 1 || flaky.AvgFeedback != 3.5 {
		t.Errorf("unexpected stats for model-flaky: %+v", flaky)
	}
}

func TestRankModelsAndLimit(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	defer db.Close()

	seedMetrics(t, db)

	ranked, err := RankModels(context.Background(), db, RankQuery{
		UseCase: "idea_to_prompts",
		Candidates: []string{
			"model-slow-expensive",
			"model-flaky",
			"model-fast-cheap",
			"model-unseen",
		},
		Weights: Weights{
			Feedback:    0.45,
			Speed:       0.25,
			Cost:        0.20,
			Reliability: 0.10,
		},
	})
	if err != nil {
		t.Fatalf("RankModels error: %v", err)
	}
	if len(ranked) != 4 {
		t.Fatalf("expected 4 ranked candidates, got %d", len(ranked))
	}
	if ranked[0].Model != "model-fast-cheap" {
		t.Errorf("expected model-fast-cheap to rank #1, got %s (score=%.3f)", ranked[0].Model, ranked[0].Score)
	}
	if ranked[len(ranked)-1].Model != "model-slow-expensive" {
		t.Errorf("expected model-slow-expensive to rank last, got %s (score=%.3f)", ranked[len(ranked)-1].Model, ranked[len(ranked)-1].Score)
	}

	// Verify Limit works
	top2, err := RankModels(context.Background(), db, RankQuery{
		UseCase: "idea_to_prompts",
		Limit:   2,
	})
	if err != nil {
		t.Fatalf("RankModels with limit error: %v", err)
	}
	if len(top2) != 2 || top2[0].Model != "model-fast-cheap" {
		t.Errorf("unexpected top2: %+v", top2)
	}
}

func TestIsPostgresDriver(t *testing.T) {
	cases := []struct {
		name     string
		typeName string
		pkgPath  string
		want     bool
	}{
		{
			name:     "pgx v5 stdlib",
			typeName: "*stdlib.Driver",
			pkgPath:  "github.com/jackc/pgx/v5/stdlib",
			want:     true,
		},
		{
			name:     "pgx v4 stdlib",
			typeName: "*stdlib.Driver",
			pkgPath:  "github.com/jackc/pgx/v4/stdlib",
			want:     true,
		},
		{
			name:     "lib/pq",
			typeName: "*pq.Driver",
			pkgPath:  "github.com/lib/pq",
			want:     true,
		},
		{
			name:     "bun pgdriver",
			typeName: "*pgdriver.Driver",
			pkgPath:  "github.com/uptrace/bun/driver/pgdriver",
			want:     true,
		},
		{
			name:     "modernc sqlite",
			typeName: "*sqlite.Driver",
			pkgPath:  "modernc.org/sqlite",
			want:     false,
		},
		{
			name:     "mattn go-sqlite3",
			typeName: "*sqlite3.SQLiteDriver",
			pkgPath:  "github.com/mattn/go-sqlite3",
			want:     false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isPostgresDriver(tc.typeName, tc.pkgPath); got != tc.want {
				t.Errorf("isPostgresDriver(%q, %q) = %v, want %v", tc.typeName, tc.pkgPath, got, tc.want)
			}
		})
	}
}

func TestPlaceholderWithSQLite(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	defer db.Close()

	if got := placeholder(db, 1); got != "?" {
		t.Errorf("placeholder(sqlite, 1) = %q, want %q", got, "?")
	}
}
