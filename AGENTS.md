# AGENTS.md — Aura AI Internal Rules

Rules for AI agents and contributors working inside `github.com/crushthenet/aura-ai`.

## 1. Architectural Invariants

- **Zero-Dependency Library Packages:** The root package (`auraai`), `sink/`, `stats/`, and `router/` MUST only import the Go standard library (`net/http`, `database/sql`, `encoding/json`, `bufio`, `log/slog`, `math/rand/v2`, etc.). Do NOT add third-party AI SDKs, ORMs, or DB drivers to non-test library `.go` files. `modernc.org/sqlite` is permitted only in `*_test.go` and `cmd/playground/`.
- **Strictly Opt-In Fallbacks:** Fallbacks must **never** happen silently by default. Do not send OpenRouter's `route: "fallback"` or `models` array automatically. Only attempt `Request.Fallbacks` when the caller explicitly populates `req.Fallbacks` AND the previous attempt returns HTTP `429` or `5xx` (never on `4xx` client errors, and never mid-stream after chunks have been emitted).
- **Observability-First:**
  - `Request.UseCase` is mandatory on every call.
  - Always send `"usage": {"include": true}` so OpenRouter returns exact token and USD cost accounting.
  - Every invocation must emit **exactly one** `CallMetric` (including `CompleteJSON` parse failures, which must emit `StatusParseError` rather than both `StatusSuccess` and `StatusParseError`).
  - Telemetry recording must remain non-blocking via `asyncRecorder` so sink latency never slows down LLM responses.
  - `RecordFeedback` must remain FIFO-ordered behind prior metric enqueues so feedback recorded immediately after `Complete`/`Stream` never races ahead of the `INSERT`.
- **Dual-DB Compatibility:** Changes to `ai_call_metrics` schema must be applied identically to both `sink/sqlite.go` and `sink/postgres.go`, and `stats/leaderboard.go` must remain compatible with both SQLite (`?`) and PostgreSQL (`$1`) `*sql.DB` drivers.

## 2. Security & Hygiene

- **Never commit secrets or local artifacts:** Never commit `.env`, `OPENROUTER_API_KEY`, or `*.db` / `*.sqlite` files.
- **No live API calls in unit tests:** Unit tests in `client_test.go`, `sink/`, and `stats/` must run offline using `httptest.Server` and in-memory databases. Live OpenRouter calls belong exclusively in `cmd/playground/`.

## 3. Documentation & Verification

- Keep `CONSUMER.md` concise and strictly in sync whenever exported types, function signatures, or defaults change.
- Before finishing any change, run:
  ```bash
  go vet ./...
  go build ./...
  go test -count=1 -race ./...
  ```
