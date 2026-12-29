package auraai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestCompleteAndStreamWithNativeTools(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if _, ok := body["tools"]; !ok {
			http.Error(w, "missing tools in payload", http.StatusBadRequest)
			return
		}
		if stream, _ := body["stream"].(bool); stream {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			chunks := []string{
				`{"id":"gen-s1","model":"test/model","choices":[{"delta":{"content":"Checking "}}]}`,
				`{"id":"gen-s1","model":"test/model","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":"}}]}}]}`,
				`{"id":"gen-s1","model":"test/model","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"/etc/hosts\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":8,"total_tokens":18,"cost":0.001}}`,
			}
			for _, c := range chunks {
				fmt.Fprintf(w, "data: %s\n\n", c)
				if flusher != nil {
					flusher.Flush()
				}
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":    "gen-c1",
			"model": "test/model",
			"choices": []any{
				map[string]any{
					"finish_reason": "tool_calls",
					"message": map[string]any{
						"role":    "assistant",
						"content": "",
						"tool_calls": []any{
							map[string]any{
								"id":   "call_abc",
								"type": "function",
								"function": map[string]any{
									"name":      "list_apps",
									"arguments": `{"all":true}`,
								},
							},
						},
					},
				},
			},
			"usage": map[string]any{"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18, "cost": 0.0005},
		})
	}))
	defer ts.Close()

	cli := New(Config{BaseURL: ts.URL, APIKey: "test-key"})
	defer cli.Close()

	req := Request{
		UseCase: "tool_test",
		Model:   "test/model",
		Messages: []Message{
			{Role: "user", Content: "check"},
		},
		Tools: []Tool{
			{
				Type: "function",
				Function: ToolFunction{
					Name:        "read_file",
					Description: "Read a file",
					Parameters:  map[string]any{"type": "object"},
				},
			},
		},
		ToolChoice: "auto",
	}

	// 1. Complete
	resp, err := cli.Complete(context.Background(), req)
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if len(resp.ToolCalls) != 1 || resp.ToolCalls[0].ID != "call_abc" || resp.ToolCalls[0].Function.Name != "list_apps" {
		t.Fatalf("unexpected Complete tool calls: %+v", resp.ToolCalls)
	}

	// 2. Stream
	var streamed string
	sResp, err := cli.Stream(context.Background(), req, func(delta string) error {
		streamed += delta
		return nil
	})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if streamed != "Checking " || len(sResp.ToolCalls) != 1 {
		t.Fatalf("unexpected Stream result: content=%q toolCalls=%+v", streamed, sResp.ToolCalls)
	}
	tc := sResp.ToolCalls[0]
	if tc.ID != "call_1" || tc.Function.Name != "read_file" || tc.Function.Arguments != `{"path":"/etc/hosts"}` {
		t.Fatalf("unexpected assembled Stream ToolCall: %+v", tc)
	}
}
