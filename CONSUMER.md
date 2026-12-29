# Aura AI — Consumer API Reference

Module: `github.com/crushthenet/aura-ai`

A zero-dependency `net/http` OpenRouter client with built-in async model observability, user feedback tracking, and leaderboard ranking for Go apps (Postgres/Dokku and SQLite/Wails).

## Packages

- `github.com/crushthenet/aura-ai` (`auraai`) — OpenRouter client (`Complete`, `Stream`, `CompleteJSON[T]`, `RecordFeedback`)
- `github.com/crushthenet/aura-ai/sink` — `LogSink`, `SQLiteSink`, `PostgresSink` (all accept stdlib `*sql.DB`; bring your own DB driver)
- `github.com/crushthenet/aura-ai/stats` — `GetModelStats`, `RankModels`, `Weights`
- `github.com/crushthenet/aura-ai/router` — `AdaptiveRouter` (`SelectModel`, `SelectModels`: cold-start + Top-N + epsilon-greedy)

## Quick Start

```go
package main

import (
    "context"
    "database/sql"
    "os"

    auraai "github.com/crushthenet/aura-ai"
    "github.com/crushthenet/aura-ai/sink"
    "github.com/crushthenet/aura-ai/stats"
)

func example(ctx context.Context, db *sql.DB) error {
    // 1. Initialize client with PostgresSink, SQLiteSink, or LogSink
    ai := auraai.New(auraai.Config{
        APIKey:  os.Getenv("OPENROUTER_API_KEY"),
        AppName: "my-aura-app",
        AppURL:  "https://myapp.example.com",
        Sink:    sink.NewPostgresSink(db), // or sink.NewSQLiteSink(db) / sink.NewLogSink(nil)
    })
    defer ai.Close() // flushes buffered async telemetry

    // 2. Call a model (UseCase is required; Fallbacks is nil by default)
    resp, err := ai.Complete(ctx, auraai.Request{
        UseCase:  "idea_to_prompts",
        Model:    "moonshotai/kimi-k3.2-flash",
        Messages: []auraai.Message{{Role: "user", Content: "Brainstorm 3 SaaS ideas"}},
    })
    if err != nil {
        return err
    }

    // 3. Record user feedback tied to resp.CallID
    _ = ai.RecordFeedback(ctx, resp.CallID, 5.0, "great variety")

    // 4. Rank candidate models for this use case
    ranked, err := stats.RankModels(ctx, db, stats.RankQuery{
        UseCase:    "idea_to_prompts",
        Candidates: []string{"moonshotai/kimi-k3.2-flash", "mistralai/mistral-5-flash", "tencent/hy4.1-flash", "meta/muse-ember-1.1", "~google/gemini-helium-latest"},
        Weights:    stats.DefaultWeights(),
        Limit:      2,
    })
    _ = ranked
    return err
}
```

## Core Methods

### `Complete`
```go
resp, err := ai.Complete(ctx, auraai.Request{
    UseCase:  "summarize",
    Model:    "openai/gpt-4o-mini",
    Messages: []auraai.Message{{Role: "user", Content: text}},
})
```
Returns `*auraai.Response` with `CallID`, `GenerationID`, `ModelRequested`, `ModelServed`, `Content`, `FinishReason`, `Usage` (`PromptTokens`, `CompletionTokens`, `CachedTokens`, `ReasoningTokens`, `CostUSD`), `TTFTMs`, `TotalLatencyMs`, `TokensPerSec`, and `AttemptCount`.

### `Stream`
```go
resp, err := ai.Stream(ctx, auraai.Request{
    UseCase:  "chat",
    Model:    "mistralai/mistral-5-flash",
    Messages: messages,
}, func(chunk string) error {
    fmt.Print(chunk)
    return nil
})
```
Streams SSE deltas, ignores OpenRouter keepalive comments, and records exact `TTFTMs` on the first non-empty content delta.

### `CompleteJSON[T]`
Because Go does not support generic methods, `CompleteJSON` is a package-level function:
```go
type Extracted struct {
    Title string   `json:"title"`
    Tags  []string `json:"tags"`
}

res, err := auraai.CompleteJSON[Extracted](ctx, ai, auraai.Request{
    UseCase:  "json_extract",
    Model:    "~google/gemini-helium-latest",
    Messages: []auraai.Message{{Role: "user", Content: prompt}},
})
// Access res.Data (Extracted) and res.CallID / res.Usage
```
Automatically sets `ResponseFormat: {Type: "json_object"}` if unset, strips optional markdown code fences, and logs `status = "parse_error"` if unmarshaling fails.

### `RecordFeedback`
```go
err := ai.RecordFeedback(ctx, resp.CallID, 5.0, "clear and concise")
```
FIFO-ordered behind prior metric writes so calling it immediately after `Complete`/`Stream` will not race against the telemetry `INSERT`.

## Native Tool Calling (`v0.3.0+`)

Both `Complete` and `Stream` support OpenRouter's native function calling (`Tools`, `ToolChoice`, `Message.ToolCalls`/`ToolCallID`, and `Response.ToolCalls`):

```go
resp, err := ai.Stream(ctx, auraai.Request{
    UseCase:    "agent_step",
    Model:      "google/gemini-2.5-flash",
    Messages:   messages,
    ToolChoice: "auto",
    Tools: []auraai.Tool{{
        Type: "function",
        Function: auraai.ToolFunction{
            Name:        "read_file",
            Description: "Read a file from disk",
            Parameters:  map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string"}}},
        },
    }},
}, onChunk)
// Inspect resp.ToolCalls, then append assistant message + role:"tool" results with ToolCallID
```

## Opt-In Fallbacks

Fallbacks are **disabled by default** so benchmark metrics stay pure. To opt in for production resilience, populate `Request.Fallbacks`:
```go
resp, err := ai.Complete(ctx, auraai.Request{
    UseCase:   "prod_chat",
    Model:     "anthropic/claude-3.5-sonnet",
    Fallbacks: []string{"openai/gpt-4o", "google/gemini-2.5-flash"},
    Messages:  messages,
})
```
Fallbacks are only triggered when the preceding model returns HTTP `429` or `5xx`.

## Sinks & Migrations

Both `sink.NewSQLiteSink(db)` and `sink.NewPostgresSink(db)` automatically run `CREATE TABLE IF NOT EXISTS ai_call_metrics` on first use. You can also call `s.Migrate(ctx)` explicitly at app startup.

## Leaderboard & Stats

- `stats.GetModelStats(ctx, db, useCase)` — returns `[]stats.ModelStats` (`CallCount`, `SuccessRate`, `AvgTTFTMs`, `MedianTTFTMs`, `AvgLatencyMs`, `AvgTokensPerSec`, `AvgCostUSD`, `TotalSpendUSD`, `FeedbackCount`, `AvgFeedback`).
- `stats.RankModels(ctx, db, stats.RankQuery{...})` — normalizes feedback (higher better), median TTFT (lower better), avg cost (lower better), and reliability (higher better) using `Weights` (`DefaultWeights()`: Feedback `0.45`, Speed `0.25`, Cost `0.20`, Reliability `0.10`).

## Adaptive Router (`router`)

Select models automatically using cold-start prioritization, Top-N exploitation, and epsilon-greedy exploration backed by `stats.RankModels`:

```go
r, err := router.New(router.Config{
    DB:               db,
    Candidates:       []string{"moonshotai/kimi-k3.2-flash", "mistralai/mistral-5-flash", "tencent/hy4.1-flash", "meta/muse-ember-1.1", "~google/gemini-helium-latest"},
    Weights:          stats.DefaultWeights(),
    TopN:             3,                // default: 3
    MinCallsPerModel: 3,                // default: 3 (cold-start threshold)
    Epsilon:          0.15,             // default: 0.15 (set DisableExplore: true for 0%)
    CacheTTL:         30 * time.Second, // optional ranking cache
})

// Single model pick
sel, err := r.SelectModel(ctx, "idea_to_prompts")
// sel.Model, sel.Reason ("cold_start" | "explore" | "exploit"), sel.Score, sel.Calls

// Multi-model pick (e.g. parallel fan-out)
sels, err := r.SelectModels(ctx, "idea_to_prompts", 3)
```
