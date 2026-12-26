package router

import (
	"context"
	"database/sql"
	"fmt"
	"testing"
	"time"

	auraai "github.com/crushthenet/aura-ai"
	"github.com/crushthenet/aura-ai/sink"
	_ "modernc.org/sqlite"
)

func setupTestDB(t *testing.T) (*sql.DB, *sink.SQLiteSink) {
	t.Helper()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	s := sink.NewSQLiteSink(db)
	if err := s.Migrate(context.Background()); err != nil {
		t.Fatalf("migrate: %v", err)
	}
	return db, s
}

func recordCalls(t *testing.T, s *sink.SQLiteSink, useCase, model string, count int, ttftMs int64, costUSD, feedback float64) {
	t.Helper()
	ctx := context.Background()
	for i := 0; i < count; i++ {
		id := fmt.Sprintf("%s-%s-%d-%d", useCase, model, i, time.Now().UnixNano())
		err := s.Record(ctx, auraai.CallMetric{
			ID:             id,
			UseCase:        useCase,
			ModelRequested: model,
			ModelServed:    model,
			TTFTMs:         ttftMs,
			TotalLatencyMs: ttftMs,
			CostUSD:        costUSD,
			Status:         auraai.StatusSuccess,
			AttemptCount:   1,
			CreatedAt:      time.Now().UTC(),
		})
		if err != nil {
			t.Fatalf("record metric: %v", err)
		}
		if feedback > 0 {
			if err := s.RecordFeedback(ctx, id, feedback, ""); err != nil {
				t.Fatalf("record feedback: %v", err)
			}
		}
	}
}

func TestColdStartPrioritizesLeastCalled(t *testing.T) {
	db, s := setupTestDB(t)
	recordCalls(t, s, "prompts", "model-a", 5, 200, 0.001, 5.0)
	recordCalls(t, s, "prompts", "model-b", 2, 250, 0.001, 4.5)
	// model-c has 0 calls

	r, err := New(Config{
		DB:               db,
		Candidates:       []string{"model-a", "model-b", "model-c"},
		MinCallsPerModel: 3,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	// First pick must be model-c (0 calls < 2 calls < 3).
	sel, err := r.SelectModel(context.Background(), "prompts")
	if err != nil {
		t.Fatalf("SelectModel: %v", err)
	}
	if sel.Model != "model-c" || sel.Reason != ReasonColdStart || sel.Calls != 0 {
		t.Errorf("got %+v, want model-c cold_start with 0 calls", sel)
	}

	// Batch pick of 3 should select model-c (cold), then model-b (cold), then model-a (exploit).
	sels, err := r.SelectModels(context.Background(), "prompts", 3)
	if err != nil {
		t.Fatalf("SelectModels: %v", err)
	}
	if len(sels) != 3 {
		t.Fatalf("len(sels) = %d, want 3", len(sels))
	}
	if sels[0].Model != "model-c" || sels[0].Reason != ReasonColdStart {
		t.Errorf("sels[0] = %+v, want model-c cold_start", sels[0])
	}
	if sels[1].Model != "model-b" || sels[1].Reason != ReasonColdStart {
		t.Errorf("sels[1] = %+v, want model-b cold_start", sels[1])
	}
	if sels[2].Model != "model-a" || sels[2].Reason != ReasonExploit {
		t.Errorf("sels[2] = %+v, want model-a exploit", sels[2])
	}
}

func TestTopNExploitAndEpsilonExplore(t *testing.T) {
	db, s := setupTestDB(t)
	// All 4 models are warm (>= 3 calls).
	recordCalls(t, s, "chat", "model-1", 5, 100, 0.0001, 5.0)
	recordCalls(t, s, "chat", "model-2", 5, 150, 0.0002, 4.8)
	recordCalls(t, s, "chat", "model-3", 5, 800, 0.0050, 2.5)
	recordCalls(t, s, "chat", "model-4", 5, 900, 0.0080, 2.0)

	r, err := New(Config{
		DB:               db,
		Candidates:       []string{"model-1", "model-2", "model-3", "model-4"},
		TopN:             2,
		MinCallsPerModel: 3,
		Epsilon:          0.20,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	// Force exploitation (randFloat >= epsilon).
	r.randFloatFn = func() float64 { return 0.99 }
	r.randIntnFn = func(n int) int { return 0 }

	sel, err := r.SelectModel(context.Background(), "chat")
	if err != nil {
		t.Fatalf("SelectModel exploit: %v", err)
	}
	if sel.Reason != ReasonExploit || (sel.Model != "model-1" && sel.Model != "model-2") {
		t.Errorf("expected TopN exploit pick (model-1 or model-2), got %+v", sel)
	}

	// Force exploration (randFloat < epsilon).
	r.randFloatFn = func() float64 { return 0.05 }
	r.randIntnFn = func(n int) int { return 0 }

	sel, err = r.SelectModel(context.Background(), "chat")
	if err != nil {
		t.Fatalf("SelectModel explore: %v", err)
	}
	if sel.Reason != ReasonExplore || (sel.Model != "model-3" && sel.Model != "model-4") {
		t.Errorf("expected non-TopN explore pick (model-3 or model-4), got %+v", sel)
	}
}

func TestCacheTTLAndInvalidate(t *testing.T) {
	db, s := setupTestDB(t)
	recordCalls(t, s, "qa", "model-a", 4, 100, 0.0001, 5.0)
	// model-b has 0 calls initially

	now := time.Now()
	r, err := New(Config{
		DB:               db,
		Candidates:       []string{"model-a", "model-b"},
		MinCallsPerModel: 3,
		CacheTTL:         30 * time.Second,
		DisableExplore:   true,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	r.nowFn = func() time.Time { return now }

	// Initial query caches model-b as cold_start.
	sel, err := r.SelectModel(context.Background(), "qa")
	if err != nil || sel.Model != "model-b" || sel.Reason != ReasonColdStart {
		t.Fatalf("expected model-b cold_start, got %+v (err=%v)", sel, err)
	}

	// Warm up model-b in DB with worse stats than model-a.
	recordCalls(t, s, "qa", "model-b", 4, 2000, 0.01, 1.0)

	// Within CacheTTL, cached view still sees model-b as cold_start.
	sel, err = r.SelectModel(context.Background(), "qa")
	if err != nil || sel.Reason != ReasonColdStart {
		t.Fatalf("expected cached cold_start before TTL expiry, got %+v (err=%v)", sel, err)
	}

	// After InvalidateCache, fresh DB query sees both warm -> exploits TopN.
	r.InvalidateCache()
	r.randIntnFn = func(int) int { return 0 }
	sel, err = r.SelectModel(context.Background(), "qa")
	if err != nil || sel.Reason != ReasonExploit || sel.Model != "model-a" {
		t.Fatalf("expected model-a exploit after InvalidateCache, got %+v (err=%v)", sel, err)
	}
}

func TestValidation(t *testing.T) {
	db, _ := setupTestDB(t)
	if _, err := New(Config{Candidates: []string{"m1"}}); err == nil {
		t.Error("expected error when DB is nil")
	}
	if _, err := New(Config{DB: db}); err == nil {
		t.Error("expected error when Candidates is empty")
	}
	r, err := New(Config{DB: db, Candidates: []string{"m1"}})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := r.SelectModels(context.Background(), "u", 0); err == nil {
		t.Error("expected error when count <= 0")
	}
}
