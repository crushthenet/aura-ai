package auraai

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

const (
	defaultHTTPTimeout    = 120 * time.Second
	maxSSEScannerCapacity = 4 * 1024 * 1024 // 4 MiB max single SSE line
)

// Client is a zero-dependency net/http OpenRouter client with built-in telemetry.
type Client struct {
	apiKey     string
	baseURL    string
	appName    string
	appURL     string
	httpClient *http.Client
	recorder   *asyncRecorder
}

// New creates a new Aura AI OpenRouter client.
func New(cfg Config) *Client {
	baseURL := cfg.BaseURL
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: defaultHTTPTimeout}
	}

	var rec *asyncRecorder
	if cfg.Sink != nil {
		rec = newAsyncRecorder(cfg.Sink, cfg.TelemetryBufferSize)
	}

	return &Client{
		apiKey:     cfg.APIKey,
		baseURL:    baseURL,
		appName:    cfg.AppName,
		appURL:     cfg.AppURL,
		httpClient: httpClient,
		recorder:   rec,
	}
}

// Close flushes any pending asynchronous telemetry metrics and stops the background worker.
func (c *Client) Close() error {
	if c.recorder != nil {
		c.recorder.Close()
	}
	return nil
}

// RecordFeedback attaches a user or automated rating to a previous CallID.
func (c *Client) RecordFeedback(ctx context.Context, callID string, score float64, note string) error {
	if callID == "" {
		return errors.New("auraai: callID is required")
	}
	if c.recorder == nil {
		return nil
	}
	return c.recorder.RecordFeedback(ctx, callID, score, note)
}

// Complete sends a non-streaming chat completion request to OpenRouter.
func (c *Client) Complete(ctx context.Context, req Request) (*Response, error) {
	resp, metric, err := c.complete(ctx, req)
	if metric != nil {
		c.emitMetric(*metric)
	}
	return resp, err
}

// CompleteJSON sends a chat completion request and unmarshals the response content into T.
// If the model returns invalid JSON, a metric with status "parse_error" is recorded.
func CompleteJSON[T any](ctx context.Context, c *Client, req Request) (*JSONResponse[T], error) {
	if req.ResponseFormat == nil {
		req.ResponseFormat = &ResponseFormat{Type: "json_object"}
	}

	resp, metric, err := c.complete(ctx, req)
	if err != nil {
		if metric != nil {
			c.emitMetric(*metric)
		}
		return nil, err
	}

	cleaned := extractJSON(resp.Content)
	var data T
	if unmarshalErr := json.Unmarshal([]byte(cleaned), &data); unmarshalErr != nil {
		if metric != nil {
			metric.Status = StatusParseError
			metric.ErrorMessage = fmt.Sprintf("json unmarshal: %v", unmarshalErr)
			c.emitMetric(*metric)
		}
		return &JSONResponse[T]{Response: resp}, fmt.Errorf("auraai: failed to parse JSON response: %w", unmarshalErr)
	}

	if metric != nil {
		c.emitMetric(*metric)
	}
	return &JSONResponse[T]{
		Response: resp,
		Data:     data,
	}, nil
}

// Stream sends a streaming chat completion request using Server-Sent Events (SSE).
// It invokes onChunk for each non-empty content delta and accurately records TTFTMs
// on the first non-empty content delta.
func (c *Client) Stream(ctx context.Context, req Request, onChunk func(string) error) (*Response, error) {
	if err := validateRequest(req); err != nil {
		return nil, err
	}

	callID := newCallID()
	start := time.Now()
	models := candidateModels(req)

	var (
		httpResp     *http.Response
		attemptCount int
		lastHTTPCode int
		lastErr      error
		usedModel    string
	)

	for i, model := range models {
		attemptCount = i + 1
		usedModel = model

		resp, statusCode, err := c.doHTTP(ctx, req, model, true)
		if err == nil {
			httpResp = resp
			lastHTTPCode = statusCode
			break
		}

		lastHTTPCode = statusCode
		lastErr = err

		if shouldFallback(statusCode, i, len(models)) {
			continue
		}
		break
	}

	if httpResp == nil {
		totalMs := time.Since(start).Milliseconds()
		metric := c.buildFailureMetric(callID, req, usedModel, totalMs, lastHTTPCode, attemptCount, lastErr, start)
		c.emitMetric(metric)
		return nil, lastErr
	}
	defer httpResp.Body.Close()

	scanner := bufio.NewScanner(httpResp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), maxSSEScannerCapacity)

	var (
		contentBuilder strings.Builder
		toolCallAcc    = map[int]*ToolCall{}
		maxToolIdx     = -1
		genID          string
		modelServed    string
		finishReason   string
		usage          Usage
		ttftMs         int64
		gotFirstToken  bool
	)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, ":") {
			// Skip empty lines and SSE keepalive comments (e.g. ": OPENROUTER PROCESSING").
			continue
		}
		if !strings.HasPrefix(line, "data:") {
			continue
		}

		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			break
		}

		var chunk openRouterStreamChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			totalMs := time.Since(start).Milliseconds()
			parseErr := fmt.Errorf("auraai: decode stream chunk: %w", err)
			metric := c.buildMetric(callID, genID, req, coalesce(modelServed, usedModel), ttftMs, totalMs, usage, StatusParseError, lastHTTPCode, parseErr.Error(), attemptCount, start)
			c.emitMetric(metric)
			return nil, parseErr
		}

		if chunk.Error != nil && chunk.Error.Message != "" {
			totalMs := time.Since(start).Milliseconds()
			apiErr := &APIError{
				StatusCode: chunk.Error.Code,
				Model:      usedModel,
				Message:    chunk.Error.Message,
			}
			metric := c.buildMetric(callID, genID, req, coalesce(modelServed, usedModel), ttftMs, totalMs, usage, StatusHTTPError, chunk.Error.Code, apiErr.Error(), attemptCount, start)
			c.emitMetric(metric)
			return nil, apiErr
		}

		if chunk.ID != "" {
			genID = chunk.ID
		}
		if chunk.Model != "" {
			modelServed = chunk.Model
		}
		if chunk.Usage != nil {
			usage = chunk.Usage.toUsage()
		}

		if len(chunk.Choices) > 0 {
			choice := chunk.Choices[0]
			if choice.FinishReason != "" {
				finishReason = choice.FinishReason
			}
			if len(choice.Delta.ToolCalls) > 0 {
				if !gotFirstToken {
					ttftMs = time.Since(start).Milliseconds()
					gotFirstToken = true
				}
				for _, dtc := range choice.Delta.ToolCalls {
					idx := dtc.Index
					if idx > maxToolIdx {
						maxToolIdx = idx
					}
					acc, exists := toolCallAcc[idx]
					if !exists {
						acc = &ToolCall{Type: "function"}
						toolCallAcc[idx] = acc
					}
					if dtc.ID != "" {
						acc.ID += dtc.ID
					}
					if dtc.Type != "" {
						acc.Type = dtc.Type
					}
					if dtc.Function.Name != "" {
						acc.Function.Name += dtc.Function.Name
					}
					if dtc.Function.Arguments != "" {
						acc.Function.Arguments += dtc.Function.Arguments
					}
				}
			}
			if choice.Delta.Content != "" {
				if !gotFirstToken {
					ttftMs = time.Since(start).Milliseconds()
					gotFirstToken = true
				}
				contentBuilder.WriteString(choice.Delta.Content)
				if onChunk != nil {
					if err := onChunk(choice.Delta.Content); err != nil {
						totalMs := time.Since(start).Milliseconds()
						if !gotFirstToken {
							ttftMs = totalMs
						}
						metric := c.buildFailureMetric(callID, req, coalesce(modelServed, usedModel), totalMs, lastHTTPCode, attemptCount, err, start)
						metric.TTFTMs = ttftMs
						metric.GenerationID = genID
						c.emitMetric(metric)
						return nil, err
					}
				}
			}
		}
	}

	if err := scanner.Err(); err != nil {
		totalMs := time.Since(start).Milliseconds()
		metric := c.buildFailureMetric(callID, req, coalesce(modelServed, usedModel), totalMs, lastHTTPCode, attemptCount, err, start)
		metric.GenerationID = genID
		if gotFirstToken {
			metric.TTFTMs = ttftMs
		}
		c.emitMetric(metric)
		return nil, fmt.Errorf("auraai: read stream: %w", err)
	}

	totalMs := time.Since(start).Milliseconds()
	if !gotFirstToken {
		ttftMs = totalMs
	}
	served := coalesce(modelServed, usedModel)
	tps := calcTokensPerSec(usage.CompletionTokens, totalMs)

	metric := c.buildMetric(callID, genID, req, served, ttftMs, totalMs, usage, StatusSuccess, lastHTTPCode, "", attemptCount, start)
	c.emitMetric(metric)

	var toolCalls []ToolCall
	for i := 0; i <= maxToolIdx; i++ {
		if tc, ok := toolCallAcc[i]; ok {
			toolCalls = append(toolCalls, *tc)
		}
	}

	return &Response{
		CallID:         callID,
		GenerationID:   genID,
		ModelRequested: req.Model,
		ModelServed:    served,
		Content:        contentBuilder.String(),
		ToolCalls:      toolCalls,
		FinishReason:   finishReason,
		Usage:          usage,
		TTFTMs:         ttftMs,
		TotalLatencyMs: totalMs,
		TokensPerSec:   tps,
		AttemptCount:   attemptCount,
	}, nil
}

func (c *Client) complete(ctx context.Context, req Request) (*Response, *CallMetric, error) {
	if err := validateRequest(req); err != nil {
		return nil, nil, err
	}

	callID := newCallID()
	start := time.Now()
	models := candidateModels(req)

	var (
		httpResp     *http.Response
		attemptCount int
		lastHTTPCode int
		lastErr      error
		usedModel    string
	)

	for i, model := range models {
		attemptCount = i + 1
		usedModel = model

		resp, statusCode, err := c.doHTTP(ctx, req, model, false)
		if err == nil {
			httpResp = resp
			lastHTTPCode = statusCode
			break
		}

		lastHTTPCode = statusCode
		lastErr = err

		if shouldFallback(statusCode, i, len(models)) {
			continue
		}
		break
	}

	if httpResp == nil {
		totalMs := time.Since(start).Milliseconds()
		metric := c.buildFailureMetric(callID, req, usedModel, totalMs, lastHTTPCode, attemptCount, lastErr, start)
		return nil, &metric, lastErr
	}
	defer httpResp.Body.Close()

	bodyBytes, err := io.ReadAll(httpResp.Body)
	totalMs := time.Since(start).Milliseconds()
	if err != nil {
		metric := c.buildFailureMetric(callID, req, usedModel, totalMs, lastHTTPCode, attemptCount, err, start)
		return nil, &metric, fmt.Errorf("auraai: read response body: %w", err)
	}

	var orResp openRouterResponse
	if err := json.Unmarshal(bodyBytes, &orResp); err != nil {
		parseErr := fmt.Errorf("auraai: decode response json: %w", err)
		metric := c.buildMetric(callID, "", req, usedModel, totalMs, totalMs, Usage{}, StatusParseError, lastHTTPCode, parseErr.Error(), attemptCount, start)
		return nil, &metric, parseErr
	}

	if orResp.Error != nil && orResp.Error.Message != "" {
		code := orResp.Error.Code
		if code == 0 {
			code = lastHTTPCode
		}
		apiErr := &APIError{
			StatusCode: code,
			Model:      usedModel,
			Message:    orResp.Error.Message,
			Body:       string(bodyBytes),
		}
		metric := c.buildMetric(callID, orResp.ID, req, coalesce(orResp.Model, usedModel), totalMs, totalMs, Usage{}, StatusHTTPError, code, apiErr.Error(), attemptCount, start)
		return nil, &metric, apiErr
	}

	var content, finishReason string
	var toolCalls []ToolCall
	if len(orResp.Choices) > 0 {
		content = orResp.Choices[0].Message.Content
		toolCalls = orResp.Choices[0].Message.ToolCalls
		finishReason = orResp.Choices[0].FinishReason
	}

	var usage Usage
	if orResp.Usage != nil {
		usage = orResp.Usage.toUsage()
	}

	served := coalesce(orResp.Model, usedModel)
	tps := calcTokensPerSec(usage.CompletionTokens, totalMs)
	metric := c.buildMetric(callID, orResp.ID, req, served, totalMs, totalMs, usage, StatusSuccess, lastHTTPCode, "", attemptCount, start)

	return &Response{
		CallID:         callID,
		GenerationID:   orResp.ID,
		ModelRequested: req.Model,
		ModelServed:    served,
		Content:        content,
		ToolCalls:      toolCalls,
		FinishReason:   finishReason,
		Usage:          usage,
		TTFTMs:         totalMs,
		TotalLatencyMs: totalMs,
		TokensPerSec:   tps,
		AttemptCount:   attemptCount,
	}, &metric, nil
}

func (c *Client) doHTTP(ctx context.Context, req Request, model string, stream bool) (*http.Response, int, error) {
	payload := buildRequestPayload(req, model, stream)
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, 0, fmt.Errorf("auraai: marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, 0, fmt.Errorf("auraai: create http request: %w", err)
	}

	httpReq.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	if c.appURL != "" {
		httpReq.Header.Set("HTTP-Referer", c.appURL)
	}
	if c.appName != "" {
		httpReq.Header.Set("X-Title", c.appName)
	}
	if stream {
		httpReq.Header.Set("Accept", "text/event-stream")
	}

	httpResp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, 0, err
	}

	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(httpResp.Body, 64*1024))
		httpResp.Body.Close()

		msg := extractAPIErrorMessage(errBody)
		return nil, httpResp.StatusCode, &APIError{
			StatusCode: httpResp.StatusCode,
			Model:      model,
			Message:    msg,
			Body:       string(errBody),
		}
	}

	return httpResp, httpResp.StatusCode, nil
}

func (c *Client) emitMetric(metric CallMetric) {
	if c.recorder != nil {
		c.recorder.Enqueue(metric)
	}
}

func (c *Client) buildMetric(
	callID, genID string,
	req Request,
	modelServed string,
	ttftMs, totalMs int64,
	usage Usage,
	status string,
	httpStatus int,
	errMsg string,
	attemptCount int,
	createdAt time.Time,
) CallMetric {
	return CallMetric{
		ID:               callID,
		GenerationID:     genID,
		AppName:          c.appName,
		UseCase:          req.UseCase,
		ModelRequested:   req.Model,
		ModelServed:      modelServed,
		TTFTMs:           ttftMs,
		TotalLatencyMs:   totalMs,
		TokensPerSec:     calcTokensPerSec(usage.CompletionTokens, totalMs),
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		CachedTokens:     usage.CachedTokens,
		ReasoningTokens:  usage.ReasoningTokens,
		CostUSD:          usage.CostUSD,
		Status:           status,
		HTTPStatus:       httpStatus,
		ErrorMessage:     errMsg,
		AttemptCount:     attemptCount,
		CreatedAt:        createdAt.UTC(),
	}
}

func (c *Client) buildFailureMetric(
	callID string,
	req Request,
	modelServed string,
	totalMs int64,
	httpStatus int,
	attemptCount int,
	err error,
	createdAt time.Time,
) CallMetric {
	status := classifyErrorStatus(err, httpStatus)
	return c.buildMetric(callID, "", req, modelServed, totalMs, totalMs, Usage{}, status, httpStatus, err.Error(), attemptCount, createdAt)
}

func validateRequest(req Request) error {
	if strings.TrimSpace(req.UseCase) == "" {
		return errors.New("auraai: Request.UseCase is required")
	}
	if strings.TrimSpace(req.Model) == "" {
		return errors.New("auraai: Request.Model is required")
	}
	if len(req.Messages) == 0 {
		return errors.New("auraai: Request.Messages must not be empty")
	}
	return nil
}

func candidateModels(req Request) []string {
	models := make([]string, 0, 1+len(req.Fallbacks))
	models = append(models, req.Model)
	for _, fb := range req.Fallbacks {
		if strings.TrimSpace(fb) != "" {
			models = append(models, fb)
		}
	}
	return models
}

func shouldFallback(statusCode, index, total int) bool {
	if index >= total-1 {
		return false
	}
	return statusCode == http.StatusTooManyRequests || (statusCode >= 500 && statusCode <= 599)
}

func buildRequestPayload(req Request, model string, stream bool) map[string]any {
	payload := make(map[string]any, 10)
	for k, v := range req.ExtraBody {
		payload[k] = v
	}

	payload["model"] = model
	payload["messages"] = req.Messages
	payload["usage"] = map[string]any{"include": true}
	if stream {
		payload["stream"] = true
	}
	if req.Temperature != nil {
		payload["temperature"] = *req.Temperature
	}
	if req.MaxTokens != nil {
		payload["max_tokens"] = *req.MaxTokens
	}
	if req.TopP != nil {
		payload["top_p"] = *req.TopP
	}
	if len(req.Stop) > 0 {
		payload["stop"] = req.Stop
	}
	if req.ResponseFormat != nil {
		payload["response_format"] = req.ResponseFormat
	}
	if len(req.Tools) > 0 {
		payload["tools"] = req.Tools
	}
	if req.ToolChoice != nil {
		payload["tool_choice"] = req.ToolChoice
	}
	return payload
}

func classifyErrorStatus(err error, httpStatus int) string {
	if isTimeoutError(err) {
		return StatusTimeout
	}
	if httpStatus >= 400 {
		return StatusHTTPError
	}
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		return StatusHTTPError
	}
	return StatusHTTPError
}

func isTimeoutError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}
	return false
}

func calcTokensPerSec(completionTokens int, totalLatencyMs int64) float64 {
	if completionTokens <= 0 || totalLatencyMs <= 0 {
		return 0
	}
	return float64(completionTokens) / (float64(totalLatencyMs) / 1000.0)
}

func extractJSON(raw string) string {
	s := strings.TrimSpace(raw)
	if !strings.HasPrefix(s, "```") {
		return s
	}
	// Strip opening fence line (e.g. ```json or ```)
	if idx := strings.IndexByte(s, '\n'); idx != -1 {
		s = s[idx+1:]
	} else {
		return s
	}
	s = strings.TrimSpace(s)
	if strings.HasSuffix(s, "```") {
		s = strings.TrimSuffix(s, "```")
	}
	return strings.TrimSpace(s)
}

func extractAPIErrorMessage(body []byte) string {
	var envelope struct {
		Error *openRouterError `json:"error"`
	}
	if err := json.Unmarshal(body, &envelope); err == nil && envelope.Error != nil && envelope.Error.Message != "" {
		return envelope.Error.Message
	}
	return strings.TrimSpace(string(body))
}

func coalesce(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func newCallID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("call-%d", time.Now().UnixNano())
	}
	b[6] = (b[6] & 0x0f) | 0x40 // version 4
	b[8] = (b[8] & 0x3f) | 0x80 // variant 10
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

// OpenRouter wire types.

type openRouterError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type openRouterUsage struct {
	PromptTokens            int     `json:"prompt_tokens"`
	CompletionTokens        int     `json:"completion_tokens"`
	TotalTokens             int     `json:"total_tokens"`
	Cost                    float64 `json:"cost"`
	PromptTokensDetails     *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails *struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

func (u *openRouterUsage) toUsage() Usage {
	res := Usage{
		PromptTokens:     u.PromptTokens,
		CompletionTokens: u.CompletionTokens,
		TotalTokens:      u.TotalTokens,
		CostUSD:          u.Cost,
	}
	if u.PromptTokensDetails != nil {
		res.CachedTokens = u.PromptTokensDetails.CachedTokens
	}
	if u.CompletionTokensDetails != nil {
		res.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	}
	return res
}

type openRouterResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Message      Message `json:"message"`
		FinishReason string  `json:"finish_reason"`
	} `json:"choices"`
	Usage *openRouterUsage `json:"usage"`
	Error *openRouterError `json:"error"`
}

type openRouterStreamToolCallDelta struct {
	Index    int              `json:"index"`
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ToolCallFunction `json:"function"`
}

type openRouterStreamChunk struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Delta struct {
			Content   string                          `json:"content"`
			ToolCalls []openRouterStreamToolCallDelta `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *openRouterUsage `json:"usage"`
	Error *openRouterError `json:"error"`
}
