package auraai

import (
	"context"
	"fmt"
	"net/http"
	"time"
)

// CallStatus constants for CallMetric.Status.
const (
	StatusSuccess    = "success"
	StatusHTTPError  = "http_error"
	StatusTimeout    = "timeout"
	StatusParseError = "parse_error"
)

// DefaultBaseURL is the OpenRouter chat completions endpoint.
const DefaultBaseURL = "https://openrouter.ai/api/v1/chat/completions"

// TelemetrySink persists call metrics and user feedback.
type TelemetrySink interface {
	Record(ctx context.Context, metric CallMetric) error
	RecordFeedback(ctx context.Context, callID string, score float64, note string) error
}

// Config configures a Client instance.
type Config struct {
	APIKey              string
	BaseURL             string
	AppName             string
	AppURL              string
	HTTPClient          *http.Client
	Sink                TelemetrySink
	TelemetryBufferSize int
}

// Message represents a single chat message.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ResponseFormat controls structured output formatting on OpenRouter.
type ResponseFormat struct {
	Type       string `json:"type"`
	JSONSchema any    `json:"json_schema,omitempty"`
}

// Request represents a chat completion request.
type Request struct {
	// UseCase is a required task tag (e.g., "idea_to_prompts", "json_extract")
	// used to segment model telemetry and leaderboards.
	UseCase string

	// Model is the exact OpenRouter model slug (e.g., "google/gemini-2.5-flash").
	Model string

	// Messages is the conversation history sent to the model.
	Messages []Message

	// Fallbacks is strictly opt-in. When empty (the default), a failed call
	// fails honestly against Model without silently swapping models.
	// When non-empty, fallbacks are only attempted if the preceding model
	// returns HTTP 429 or 5xx.
	Fallbacks []string

	Temperature    *float64
	MaxTokens      *int
	TopP           *float64
	Stop           []string
	ResponseFormat *ResponseFormat

	// ExtraBody allows passing additional OpenRouter-specific top-level fields.
	ExtraBody map[string]any
}

// Usage contains exact token and cost accounting returned by OpenRouter.
type Usage struct {
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	TotalTokens      int     `json:"total_tokens"`
	CachedTokens     int     `json:"cached_tokens"`
	ReasoningTokens  int     `json:"reasoning_tokens"`
	CostUSD          float64 `json:"cost_usd"`
}

// Response is returned by Complete and Stream.
type Response struct {
	CallID         string
	GenerationID   string
	ModelRequested string
	ModelServed    string
	Content        string
	FinishReason   string
	Usage          Usage
	TTFTMs         int64
	TotalLatencyMs int64
	TokensPerSec   float64
	AttemptCount   int
}

// JSONResponse is returned by CompleteJSON with the decoded structured value.
type JSONResponse[T any] struct {
	*Response
	Data T
}

// CallMetric represents a single recorded LLM invocation for telemetry sinks.
type CallMetric struct {
	ID               string
	GenerationID     string
	AppName          string
	UseCase          string
	ModelRequested   string
	ModelServed      string
	TTFTMs           int64
	TotalLatencyMs   int64
	TokensPerSec     float64
	PromptTokens     int
	CompletionTokens int
	CachedTokens     int
	ReasoningTokens  int
	CostUSD          float64
	Status           string
	HTTPStatus       int
	ErrorMessage     string
	AttemptCount     int
	CreatedAt        time.Time
}

// Feedback associates a user or application score with a prior CallID.
type Feedback struct {
	CallID string
	Score  float64
	Note   string
}

// APIError is returned when OpenRouter responds with a non-2xx HTTP status.
type APIError struct {
	StatusCode int
	Model      string
	Message    string
	Body       string
}

func (e *APIError) Error() string {
	if e.Message != "" {
		return fmt.Sprintf("openrouter api error (status %d, model %s): %s", e.StatusCode, e.Model, e.Message)
	}
	return fmt.Sprintf("openrouter api error (status %d, model %s)", e.StatusCode, e.Model)
}
