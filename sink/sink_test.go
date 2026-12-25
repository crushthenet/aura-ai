package sink

import (
	"bytes"
	"context"
	"database/sql"
	"database/sql/driver"
	"io"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	auraai "github.com/crushthenet/aura-ai"
	_ "modernc.org/sqlite"
)

func TestLogSink(t *testing.T) {
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, nil))
	s := NewLogSink(logger)

	err := s.Record(context.Background(), auraai.CallMetric{
		ID:             "call-1",
		UseCase:        "idea_to_prompts",
		ModelRequested: "google/gemini-2.5-flash",
		ModelServed:    "google/gemini-2.5-flash",
		Status:         auraai.StatusSuccess,
		TTFTMs:         120,
		TotalLatencyMs: 350,
		CostUSD:        0.0004,
		AttemptCount:   1,
	})
	if err != nil {
		t.Fatalf("LogSink.Record error: %v", err)
	}

	if err := s.RecordFeedback(context.Background(), "call-1", 5.0, "spot on"); err != nil {
		t.Fatalf("LogSink.RecordFeedback error: %v", err)
	}

	out := buf.String()
	for _, want := range []string{"aura-ai call", "call-1", "idea_to_prompts", "aura-ai feedback", "spot on"} {
		if !strings.Contains(out, want) {
			t.Errorf("expected log output to contain %q, got:\n%s", want, out)
		}
	}
}

func TestSQLiteSinkRoundTrip(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("sql.Open sqlite: %v", err)
	}
	defer db.Close()

	s := NewSQLiteSink(db)
	ctx := context.Background()

	metric := auraai.CallMetric{
		ID:               "call-sqlite-1",
		GenerationID:     "gen-99",
		AppName:          "prompt-lab",
		UseCase:          "idea_to_prompts",
		ModelRequested:   "google/gemini-2.5-flash",
		ModelServed:      "google/gemini-2.5-flash",
		TTFTMs:           110,
		TotalLatencyMs:   400,
		TokensPerSec:     50.0,
		PromptTokens:     30,
		CompletionTokens: 20,
		CachedTokens:     5,
		ReasoningTokens:  2,
		CostUSD:          0.00025,
		Status:           auraai.StatusSuccess,
		HTTPStatus:       200,
		AttemptCount:     1,
		CreatedAt:        time.Now().UTC(),
	}

	if err := s.Record(ctx, metric); err != nil {
		t.Fatalf("SQLiteSink.Record: %v", err)
	}
	if err := s.RecordFeedback(ctx, "call-sqlite-1", 4.5, "very good"); err != nil {
		t.Fatalf("SQLiteSink.RecordFeedback: %v", err)
	}

	var (
		gotModel string
		gotCost  float64
		gotScore sql.NullFloat64
		gotNote  sql.NullString
	)
	err = db.QueryRowContext(ctx,
		`SELECT model_requested, cost_usd, feedback_score, feedback_note FROM ai_call_metrics WHERE id = ?`,
		"call-sqlite-1",
	).Scan(&gotModel, &gotCost, &gotScore, &gotNote)
	if err != nil {
		t.Fatalf("query inserted metric: %v", err)
	}

	if gotModel != "google/gemini-2.5-flash" || gotCost != 0.00025 {
		t.Errorf("unexpected row values: model=%q cost=%v", gotModel, gotCost)
	}
	if !gotScore.Valid || gotScore.Float64 != 4.5 {
		t.Errorf("feedback_score = %+v, want 4.5", gotScore)
	}
	if !gotNote.Valid || gotNote.String != "very good" {
		t.Errorf("feedback_note = %+v, want 'very good'", gotNote)
	}
}

// Minimal stdlib-only sql/driver stub to verify PostgresSink DDL & parameterized queries.
type pgStubState struct {
	mu      sync.Mutex
	queries []string
	args    [][]driver.NamedValue
}

type pgStubDriver struct{ state *pgStubState }
type pgStubConn struct{ state *pgStubState }

func (d *pgStubDriver) Open(string) (driver.Conn, error) { return &pgStubConn{state: d.state}, nil }
func (c *pgStubConn) Prepare(string) (driver.Stmt, error) {
	return nil, driver.ErrSkip
}
func (c *pgStubConn) Close() error              { return nil }
func (c *pgStubConn) Begin() (driver.Tx, error) { return nil, driver.ErrSkip }
func (c *pgStubConn) ExecContext(_ context.Context, query string, args []driver.NamedValue) (driver.Result, error) {
	c.state.mu.Lock()
	defer c.state.mu.Unlock()
	c.state.queries = append(c.state.queries, query)
	c.state.args = append(c.state.args, args)
	return driver.RowsAffected(1), nil
}

// Compile-time check that pgStubConn satisfies ExecerContext and io.Closer isn't needed.
var _ driver.ExecerContext = (*pgStubConn)(nil)
var _ = io.EOF

func TestPostgresSinkSQL(t *testing.T) {
	state := &pgStubState{}
	driverName := "pgstub_auraai_test"
	sql.Register(driverName, &pgStubDriver{state: state})

	db, err := sql.Open(driverName, "")
	if err != nil {
		t.Fatalf("sql.Open pgstub: %v", err)
	}
	defer db.Close()

	s := NewPostgresSink(db)
	ctx := context.Background()

	if err := s.Record(ctx, auraai.CallMetric{
		ID:             "call-pg-1",
		UseCase:        "json_extract",
		ModelRequested: "openai/gpt-4o-mini",
		ModelServed:    "openai/gpt-4o-mini",
		Status:         auraai.StatusSuccess,
		AttemptCount:   1,
	}); err != nil {
		t.Fatalf("PostgresSink.Record: %v", err)
	}

	if err := s.RecordFeedback(ctx, "call-pg-1", 5.0, "perfect"); err != nil {
		t.Fatalf("PostgresSink.RecordFeedback: %v", err)
	}

	if len(state.queries) != 3 {
		t.Fatalf("expected 3 SQL statements (migrate, insert, update), got %d", len(state.queries))
	}
	if !strings.Contains(state.queries[0], "CREATE TABLE IF NOT EXISTS ai_call_metrics") {
		t.Errorf("query 0 should create ai_call_metrics table, got: %s", state.queries[0])
	}
	if !strings.Contains(state.queries[1], "$19") || len(state.args[1]) != 19 {
		t.Errorf("query 1 should use $1..$19 with 19 args, got %d args", len(state.args[1]))
	}
	if !strings.Contains(state.queries[2], "SET feedback_score = $1, feedback_note = $2 WHERE id = $3") || len(state.args[2]) != 3 {
		t.Errorf("query 2 unexpected: %s (args=%d)", state.queries[2], len(state.args[2]))
	}
}
