package auraai

import (
	"context"
	"sync"
	"time"
)

const (
	defaultTelemetryBufferSize = 256
	defaultRecordTimeout       = 5 * time.Second
)

type telemetryEvent struct {
	metric   *CallMetric
	feedback *feedbackEvent
}

type feedbackEvent struct {
	ctx    context.Context
	callID string
	score  float64
	note   string
	done   chan error
}

// asyncRecorder wraps a TelemetrySink with a non-blocking buffered channel
// so telemetry writes never add latency to LLM responses.
// Feedback events are routed through the same FIFO queue so a RecordFeedback
// call immediately after Complete/Stream always runs after the corresponding INSERT.
type asyncRecorder struct {
	sink      TelemetrySink
	ch        chan telemetryEvent
	wg        sync.WaitGroup
	closeOnce sync.Once
	mu        sync.RWMutex
	isClosed  bool
}

func newAsyncRecorder(sink TelemetrySink, bufferSize int) *asyncRecorder {
	if bufferSize <= 0 {
		bufferSize = defaultTelemetryBufferSize
	}
	r := &asyncRecorder{
		sink: sink,
		ch:   make(chan telemetryEvent, bufferSize),
	}
	r.wg.Add(1)
	go r.run()
	return r
}

func (r *asyncRecorder) run() {
	defer r.wg.Done()
	for ev := range r.ch {
		if ev.metric != nil {
			ctx, cancel := context.WithTimeout(context.Background(), defaultRecordTimeout)
			_ = r.sink.Record(ctx, *ev.metric)
			cancel()
			continue
		}
		if ev.feedback != nil {
			err := r.sink.RecordFeedback(ev.feedback.ctx, ev.feedback.callID, ev.feedback.score, ev.feedback.note)
			ev.feedback.done <- err
		}
	}
}

// Enqueue attempts to push a metric onto the buffer without blocking.
// If the buffer is full or the recorder is closed, the metric is dropped
// to protect application latency.
func (r *asyncRecorder) Enqueue(metric CallMetric) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.isClosed {
		return false
	}
	m := metric
	select {
	case r.ch <- telemetryEvent{metric: &m}:
		return true
	default:
		return false
	}
}

// RecordFeedback persists feedback after all previously enqueued metrics have been processed.
func (r *asyncRecorder) RecordFeedback(ctx context.Context, callID string, score float64, note string) error {
	r.mu.RLock()
	if r.isClosed {
		r.mu.RUnlock()
		return r.sink.RecordFeedback(ctx, callID, score, note)
	}

	ev := &feedbackEvent{
		ctx:    ctx,
		callID: callID,
		score:  score,
		note:   note,
		done:   make(chan error, 1),
	}

	select {
	case r.ch <- telemetryEvent{feedback: ev}:
		r.mu.RUnlock()
	case <-ctx.Done():
		r.mu.RUnlock()
		return ctx.Err()
	}

	select {
	case err := <-ev.done:
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Close closes the telemetry channel and waits for all buffered events to flush.
func (r *asyncRecorder) Close() {
	r.closeOnce.Do(func() {
		r.mu.Lock()
		r.isClosed = true
		close(r.ch)
		r.mu.Unlock()
		r.wg.Wait()
	})
}
