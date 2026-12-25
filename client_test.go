package auraai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

type memorySink struct {
	mu        sync.Mutex
	metrics   []CallMetric
	feedbacks []Feedback
}

func (m *memorySink) Record(_ context.Context, metric CallMetric) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.metrics = append(m.metrics, metric)
	return nil
}

func (m *memorySink) RecordFeedback(_ context.Context, callID string, score float64, note string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.feedbacks = append(m.feedbacks, Feedback{CallID: callID, Score: score, Note: note})
	return nil
}

func (m *memorySink) allMetrics() []CallMetric {
	m.mu.Lock()
	defer m.mu.Unlock()
	cp := make([]CallMetric, len(m.metrics))
	copy(cp, m.metrics)
	return cp
}

func TestCompleteSuccessAndHeaders(t *testing.T) {
	var capturedAuth, capturedReferer, capturedTitle string
	var capturedBody map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedAuth = r.Header.Get("Authorization")
		capturedReferer = r.Header.Get("HTTP-Referer")
		capturedTitle = r.Header.Get("X-Title")
		if err := json.NewDecoder(r.Body).Decode(&capturedBody); err != nil {
			t.Errorf("decode request body: %v", err)
		}

		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{
			"id": "gen-123",
			"model": "google/gemini-2.5-flash",
			"choices": [{"message": {"role": "assistant", "content": "Hello world"}, "finish_reason": "stop"}],
			"usage": {
				"prompt_tokens": 25,
				"completion_tokens": 10,
				"total_tokens": 35,
				"cost": 0.00042,
				"prompt_tokens_details": {"cached_tokens": 5},
				"completion_tokens_details": {"reasoning_tokens": 3}
			}
		}`)
	}))
	defer srv.Close()

	sink := &memorySink{}
	client := New(Config{
		APIKey:  "sk-or-test",
		BaseURL: srv.URL,
		AppName: "prompt-lab",
		AppURL:  "https://promptlab.example.com",
		Sink:    sink,
	})

	resp, err := client.Complete(context.Background(), Request{
		UseCase:  "idea_to_prompts",
		Model:    "google/gemini-2.5-flash",
		Messages: []Message{{Role: "user", Content: "Say hi"}},
	})
	if err != nil {
		t.Fatalf("Complete returned error: %v", err)
	}
	client.Close()

	if capturedAuth != "Bearer sk-or-test" {
		t.Errorf("Authorization = %q, want %q", capturedAuth, "Bearer sk-or-test")
	}
	if capturedReferer != "https://promptlab.example.com" {
		t.Errorf("HTTP-Referer = %q, want %q", capturedReferer, "https://promptlab.example.com")
	}
	if capturedTitle != "prompt-lab" {
		t.Errorf("X-Title = %q, want %q", capturedTitle, "prompt-lab")
	}
	usageCfg, ok := capturedBody["usage"].(map[string]any)
	if !ok || usageCfg["include"] != true {
		t.Errorf("expected usage.include=true in request payload, got %#v", capturedBody["usage"])
	}

	if resp.CallID == "" {
		t.Error("expected non-empty CallID")
	}
	if resp.GenerationID != "gen-123" {
		t.Errorf("GenerationID = %q, want gen-123", resp.GenerationID)
	}
	if resp.Content != "Hello world" {
		t.Errorf("Content = %q, want Hello world", resp.Content)
	}
	if resp.Usage.PromptTokens != 25 || resp.Usage.CompletionTokens != 10 || resp.Usage.CachedTokens != 5 || resp.Usage.ReasoningTokens != 3 {
		t.Errorf("unexpected usage: %+v", resp.Usage)
	}
	if resp.Usage.CostUSD != 0.00042 {
		t.Errorf("CostUSD = %v, want 0.00042", resp.Usage.CostUSD)
	}
	if resp.TTFTMs != resp.TotalLatencyMs {
		t.Errorf("expected TTFTMs (%d) == TotalLatencyMs (%d) for non-streaming", resp.TTFTMs, resp.TotalLatencyMs)
	}

	metrics := sink.allMetrics()
	if len(metrics) != 1 {
		t.Fatalf("expected 1 recorded metric, got %d", len(metrics))
	}
	m := metrics[0]
	if m.ID != resp.CallID || m.Status != StatusSuccess || m.AppName != "prompt-lab" || m.UseCase != "idea_to_prompts" {
		t.Errorf("unexpected metric: %+v", m)
	}
}

func TestStreamMeasuresTTFTAndHandlesKeepalive(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		fmt.Fprint(w, ": OPENROUTER PROCESSING\n\n")
		flusher.Flush()
		time.Sleep(25 * time.Millisecond)

		fmt.Fprint(w, "data: {\"id\":\"gen-stream\",\"model\":\"openai/gpt-4o-mini\",\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n")
		flusher.Flush()
		time.Sleep(25 * time.Millisecond)

		fmt.Fprint(w, "data: {\"id\":\"gen-stream\",\"model\":\"openai/gpt-4o-mini\",\"choices\":[{\"delta\":{\"content\":\"stream\"},\"finish_reason\":\"stop\"}]}\n\n")
		flusher.Flush()

		fmt.Fprint(w, "data: {\"id\":\"gen-stream\",\"model\":\"openai/gpt-4o-mini\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":12,\"cost\":0.0001}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer srv.Close()

	sink := &memorySink{}
	client := New(Config{APIKey: "sk-or-test", BaseURL: srv.URL, Sink: sink})

	var chunks []string
	resp, err := client.Stream(context.Background(), Request{
		UseCase:  "streaming_chat",
		Model:    "openai/gpt-4o-mini",
		Messages: []Message{{Role: "user", Content: "Hi"}},
	}, func(delta string) error {
		chunks = append(chunks, delta)
		return nil
	})
	if err != nil {
		t.Fatalf("Stream returned error: %v", err)
	}
	client.Close()

	if strings.Join(chunks, "") != "Hello stream" || resp.Content != "Hello stream" {
		t.Errorf("unexpected streamed content: chunks=%v resp=%q", chunks, resp.Content)
	}
	if resp.TTFTMs < 20 {
		t.Errorf("expected TTFTMs >= 20ms, got %d", resp.TTFTMs)
	}
	if resp.TotalLatencyMs <= resp.TTFTMs {
		t.Errorf("expected TotalLatencyMs (%d) > TTFTMs (%d)", resp.TotalLatencyMs, resp.TTFTMs)
	}
	if resp.Usage.CostUSD != 0.0001 || resp.Usage.CompletionTokens != 2 {
		t.Errorf("unexpected stream usage: %+v", resp.Usage)
	}

	metrics := sink.allMetrics()
	if len(metrics) != 1 || metrics[0].Status != StatusSuccess {
		t.Fatalf("unexpected stream metrics: %+v", metrics)
	}
}

func TestCompleteJSONValidFencedAndParseError(t *testing.T) {
	type payload struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	t.Run("fenced valid JSON", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprint(w, `{
				"id": "gen-json-1",
				"model": "anthropic/claude-3.5-sonnet",
				"choices": [{"message": {"role": "assistant", "content": "`+"```json\\n{\\\"title\\\":\\\"Great\\\",\\\"score\\\":9}\\n```"+`"}, "finish_reason": "stop"}],
				"usage": {"prompt_tokens": 12, "completion_tokens": 8, "cost": 0.0005}
			}`)
		}))
		defer srv.Close()

		sink := &memorySink{}
		client := New(Config{APIKey: "k", BaseURL: srv.URL, Sink: sink})
		res, err := CompleteJSON[payload](context.Background(), client, Request{
			UseCase:  "json_extract",
			Model:    "anthropic/claude-3.5-sonnet",
			Messages: []Message{{Role: "user", Content: "Extract"}},
		})
		if err != nil {
			t.Fatalf("CompleteJSON returned error: %v", err)
		}
		client.Close()

		if res.Data.Title != "Great" || res.Data.Score != 9 {
			t.Errorf("unexpected parsed data: %+v", res.Data)
		}
		if len(sink.allMetrics()) != 1 || sink.allMetrics()[0].Status != StatusSuccess {
			t.Errorf("expected single success metric, got %+v", sink.allMetrics())
		}
	})

	t.Run("invalid JSON logs parse_error", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprint(w, `{
				"id": "gen-json-2",
				"model": "anthropic/claude-3.5-sonnet",
				"choices": [{"message": {"role": "assistant", "content": "not valid json"}, "finish_reason": "stop"}],
				"usage": {"prompt_tokens": 12, "completion_tokens": 4, "cost": 0.0002}
			}`)
		}))
		defer srv.Close()

		sink := &memorySink{}
		client := New(Config{APIKey: "k", BaseURL: srv.URL, Sink: sink})
		res, err := CompleteJSON[payload](context.Background(), client, Request{
			UseCase:  "json_extract",
			Model:    "anthropic/claude-3.5-sonnet",
			Messages: []Message{{Role: "user", Content: "Extract"}},
		})
		if err == nil {
			t.Fatal("expected parse error, got nil")
		}
		client.Close()

		if res == nil || res.CallID == "" {
			t.Fatal("expected partial JSONResponse with CallID on parse error")
		}
		metrics := sink.allMetrics()
		if len(metrics) != 1 {
			t.Fatalf("expected exactly 1 metric on parse error, got %d", len(metrics))
		}
		if metrics[0].Status != StatusParseError {
			t.Errorf("metric status = %q, want %q", metrics[0].Status, StatusParseError)
		}
	})
}

func TestFallbacksStrictlyOptIn(t *testing.T) {
	t.Run("no fallback by default on 429", func(t *testing.T) {
		var calls int
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls++
			w.WriteHeader(http.StatusTooManyRequests)
			fmt.Fprint(w, `{"error":{"code":429,"message":"rate limited"}}`)
		}))
		defer srv.Close()

		sink := &memorySink{}
		client := New(Config{APIKey: "k", BaseURL: srv.URL, Sink: sink})
		_, err := client.Complete(context.Background(), Request{
			UseCase:  "bench",
			Model:    "model-primary",
			Messages: []Message{{Role: "user", Content: "hi"}},
		})
		if err == nil {
			t.Fatal("expected 429 error")
		}
		client.Close()

		if calls != 1 {
			t.Errorf("expected 1 attempt without fallbacks, got %d", calls)
		}
		var apiErr *APIError
		if !errors.As(err, &apiErr) || apiErr.StatusCode != 429 {
			t.Errorf("expected APIError 429, got %v", err)
		}
		metrics := sink.allMetrics()
		if len(metrics) != 1 || metrics[0].ModelRequested != "model-primary" || metrics[0].Status != StatusHTTPError || metrics[0].AttemptCount != 1 {
			t.Errorf("unexpected metric: %+v", metrics)
		}
	})

	t.Run("opt-in fallback triggers on 429 and 5xx", func(t *testing.T) {
		var seenModels []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			seenModels = append(seenModels, body.Model)

			if body.Model == "model-primary" {
				w.WriteHeader(http.StatusServiceUnavailable)
				fmt.Fprint(w, `{"error":{"code":503,"message":"overloaded"}}`)
				return
			}
			fmt.Fprintf(w, `{"id":"gen-fb","model":"%s","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":0.0001}}`, body.Model)
		}))
		defer srv.Close()

		sink := &memorySink{}
		client := New(Config{APIKey: "k", BaseURL: srv.URL, Sink: sink})
		resp, err := client.Complete(context.Background(), Request{
			UseCase:   "prod_chat",
			Model:     "model-primary",
			Fallbacks: []string{"model-backup"},
			Messages:  []Message{{Role: "user", Content: "hi"}},
		})
		if err != nil {
			t.Fatalf("expected fallback to succeed, got %v", err)
		}
		client.Close()

		if len(seenModels) != 2 || seenModels[0] != "model-primary" || seenModels[1] != "model-backup" {
			t.Errorf("unexpected attempted models: %v", seenModels)
		}
		if resp.ModelRequested != "model-primary" || resp.ModelServed != "model-backup" || resp.AttemptCount != 2 {
			t.Errorf("unexpected response metadata: %+v", resp)
		}
	})

	t.Run("opt-in fallback does NOT trigger on 400", func(t *testing.T) {
		var calls int
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls++
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"code":400,"message":"bad request"}}`)
		}))
		defer srv.Close()

		client := New(Config{APIKey: "k", BaseURL: srv.URL})
		_, err := client.Complete(context.Background(), Request{
			UseCase:   "prod_chat",
			Model:     "model-primary",
			Fallbacks: []string{"model-backup"},
			Messages:  []Message{{Role: "user", Content: "hi"}},
		})
		if err == nil {
			t.Fatal("expected 400 error")
		}
		if calls != 1 {
			t.Errorf("expected 1 attempt on 400 (no fallback), got %d", calls)
		}
	})
}

func TestTimeoutClassification(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	sink := &memorySink{}
	client := New(Config{APIKey: "k", BaseURL: srv.URL, Sink: sink})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()

	_, err := client.Complete(ctx, Request{
		UseCase:  "timeout_test",
		Model:    "slow-model",
		Messages: []Message{{Role: "user", Content: "hi"}},
	})
	if err == nil {
		t.Fatal("expected timeout error")
	}
	client.Close()

	metrics := sink.allMetrics()
	if len(metrics) != 1 || metrics[0].Status != StatusTimeout {
		t.Errorf("expected StatusTimeout metric, got %+v", metrics)
	}
}

func TestValidationAndFeedback(t *testing.T) {
	sink := &memorySink{}
	client := New(Config{APIKey: "k", Sink: sink})
	defer client.Close()

	if _, err := client.Complete(context.Background(), Request{Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}}); err == nil {
		t.Error("expected error when UseCase is empty")
	}
	if _, err := client.Complete(context.Background(), Request{UseCase: "u", Messages: []Message{{Role: "user", Content: "hi"}}}); err == nil {
		t.Error("expected error when Model is empty")
	}
	if _, err := client.Complete(context.Background(), Request{UseCase: "u", Model: "m"}); err == nil {
		t.Error("expected error when Messages is empty")
	}

	if err := client.RecordFeedback(context.Background(), "call-1", 5.0, "great"); err != nil {
		t.Fatalf("RecordFeedback error: %v", err)
	}
	if len(sink.feedbacks) != 1 || sink.feedbacks[0].Score != 5.0 || sink.feedbacks[0].Note != "great" {
		t.Errorf("unexpected feedbacks: %+v", sink.feedbacks)
	}
}
