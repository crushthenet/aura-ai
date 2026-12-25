package sink

import (
	"context"
	"database/sql"
	"fmt"
	"sync"
	"time"

	auraai "github.com/crushthenet/aura-ai"
)

const sqliteSchema = `
CREATE TABLE IF NOT EXISTS ai_call_metrics (
	id TEXT PRIMARY KEY,
	generation_id TEXT NOT NULL DEFAULT '',
	app_name TEXT NOT NULL DEFAULT '',
	use_case TEXT NOT NULL,
	model_requested TEXT NOT NULL,
	model_served TEXT NOT NULL DEFAULT '',
	ttft_ms INTEGER NOT NULL DEFAULT 0,
	total_latency_ms INTEGER NOT NULL DEFAULT 0,
	tokens_per_sec REAL NOT NULL DEFAULT 0,
	prompt_tokens INTEGER NOT NULL DEFAULT 0,
	completion_tokens INTEGER NOT NULL DEFAULT 0,
	cached_tokens INTEGER NOT NULL DEFAULT 0,
	reasoning_tokens INTEGER NOT NULL DEFAULT 0,
	cost_usd REAL NOT NULL DEFAULT 0,
	status TEXT NOT NULL,
	http_status INTEGER NOT NULL DEFAULT 0,
	error_message TEXT NOT NULL DEFAULT '',
	attempt_count INTEGER NOT NULL DEFAULT 1,
	feedback_score REAL,
	feedback_note TEXT,
	created_at TIMESTAMP NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ai_call_metrics_use_case_model
	ON ai_call_metrics (use_case, model_requested);
CREATE INDEX IF NOT EXISTS idx_ai_call_metrics_created_at
	ON ai_call_metrics (created_at);
`

// SQLiteSink stores call metrics and feedback in SQLite using standard database/sql.
// Ideal for Wails desktop apps and local CLI tools.
type SQLiteSink struct {
	db      *sql.DB
	migOnce sync.Once
	migErr  error
}

// NewSQLiteSink creates a new SQLiteSink backed by the provided *sql.DB.
// The ai_call_metrics table is created automatically on first use (or explicitly via Migrate).
func NewSQLiteSink(db *sql.DB) *SQLiteSink {
	return &SQLiteSink{db: db}
}

// Migrate ensures the ai_call_metrics table and indexes exist.
func (s *SQLiteSink) Migrate(ctx context.Context) error {
	s.migOnce.Do(func() {
		_, s.migErr = s.db.ExecContext(ctx, sqliteSchema)
	})
	return s.migErr
}

// Record inserts a CallMetric row into ai_call_metrics.
func (s *SQLiteSink) Record(ctx context.Context, m auraai.CallMetric) error {
	if err := s.Migrate(ctx); err != nil {
		return fmt.Errorf("auraai/sink/sqlite: migrate: %w", err)
	}

	createdAt := m.CreatedAt
	if createdAt.IsZero() {
		createdAt = time.Now().UTC()
	}

	const q = `
INSERT INTO ai_call_metrics (
	id, generation_id, app_name, use_case, model_requested, model_served,
	ttft_ms, total_latency_ms, tokens_per_sec,
	prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens,
	cost_usd, status, http_status, error_message, attempt_count, created_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
`
	_, err := s.db.ExecContext(ctx, q,
		m.ID, m.GenerationID, m.AppName, m.UseCase, m.ModelRequested, m.ModelServed,
		m.TTFTMs, m.TotalLatencyMs, m.TokensPerSec,
		m.PromptTokens, m.CompletionTokens, m.CachedTokens, m.ReasoningTokens,
		m.CostUSD, m.Status, m.HTTPStatus, m.ErrorMessage, m.AttemptCount,
		createdAt.UTC().Format(time.RFC3339Nano),
	)
	if err != nil {
		return fmt.Errorf("auraai/sink/sqlite: insert metric: %w", err)
	}
	return nil
}

// RecordFeedback updates the feedback_score and feedback_note for a recorded CallID.
func (s *SQLiteSink) RecordFeedback(ctx context.Context, callID string, score float64, note string) error {
	if err := s.Migrate(ctx); err != nil {
		return fmt.Errorf("auraai/sink/sqlite: migrate: %w", err)
	}

	const q = `UPDATE ai_call_metrics SET feedback_score = ?, feedback_note = ? WHERE id = ?`
	_, err := s.db.ExecContext(ctx, q, score, note, callID)
	if err != nil {
		return fmt.Errorf("auraai/sink/sqlite: update feedback: %w", err)
	}
	return nil
}
