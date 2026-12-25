package sink

import (
	"context"
	"log/slog"

	auraai "github.com/crushthenet/aura-ai"
)

// LogSink writes concise 1-line slog summaries for each LLM call and feedback event.
// Ideal for local development, CLIs, and debugging.
type LogSink struct {
	logger *slog.Logger
}

// NewLogSink returns a LogSink using logger, or slog.Default() if logger is nil.
func NewLogSink(logger *slog.Logger) *LogSink {
	if logger == nil {
		logger = slog.Default()
	}
	return &LogSink{logger: logger}
}

// Record logs a 1-line summary of the call metric.
func (s *LogSink) Record(ctx context.Context, m auraai.CallMetric) error {
	attrs := []slog.Attr{
		slog.String("call_id", m.ID),
		slog.String("use_case", m.UseCase),
		slog.String("model", m.ModelRequested),
		slog.String("served", m.ModelServed),
		slog.String("status", m.Status),
		slog.Int64("ttft_ms", m.TTFTMs),
		slog.Int64("latency_ms", m.TotalLatencyMs),
		slog.Float64("tok_s", m.TokensPerSec),
		slog.Int("prompt_tok", m.PromptTokens),
		slog.Int("comp_tok", m.CompletionTokens),
		slog.Float64("cost_usd", m.CostUSD),
		slog.Int("attempts", m.AttemptCount),
	}
	if m.ErrorMessage != "" {
		attrs = append(attrs, slog.String("error", m.ErrorMessage))
	}

	level := slog.LevelInfo
	if m.Status != auraai.StatusSuccess {
		level = slog.LevelWarn
	}
	s.logger.LogAttrs(ctx, level, "aura-ai call", attrs...)
	return nil
}

// RecordFeedback logs a 1-line summary of the user feedback.
func (s *LogSink) RecordFeedback(ctx context.Context, callID string, score float64, note string) error {
	s.logger.LogAttrs(ctx, slog.LevelInfo, "aura-ai feedback",
		slog.String("call_id", callID),
		slog.Float64("score", score),
		slog.String("note", note),
	)
	return nil
}
