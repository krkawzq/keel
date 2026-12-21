package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"net"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
)

type sample struct {
	kind, outcome             string
	status, generated, prompt int
	first, elapsed, gap       time.Duration
}
type usage struct {
	Prompt     int `json:"prompt_tokens"`
	Completion int `json:"completion_tokens"`
	Total      int `json:"total_tokens"`
	Detail     struct {
		Cached int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}
type message struct {
	Content string
	Calls   []struct {
		Index    int
		ID       string
		Function struct{ Name, Arguments string }
	} `json:"tool_calls"`
}
type frame struct {
	ID      string
	Choices []struct {
		Index          int
		Delta, Message *message
		Finish         string `json:"finish_reason"`
	}
	Usage *usage
	Error json.RawMessage
}
type exchange struct {
	t                  task
	s                  sample
	start, last        time.Time
	id, finish, callID string
	text, args         strings.Builder
	visible            int
	done               bool
}

// Enforce the single-property schema even if a key is duplicated.
func color(text, expected string) bool {
	dec := json.NewDecoder(strings.NewReader(text))
	for _, want := range []any{json.Delim('{'), "color", expected, json.Delim('}')} {
		got, err := dec.Token()
		if err != nil || got != want {
			return false
		}
	}
	_, err := dec.Token()
	return err == io.EOF
}

func (x *exchange) accept(raw []byte) string {
	if x.done {
		return "after_done"
	}
	if bytes.Equal(raw, []byte("[DONE]")) && x.t.stream {
		x.done = true
		return ""
	}
	var f frame
	if !utf8.Valid(raw) || json.Unmarshal(raw, &f) != nil || f.Error != nil || f.ID == "" || len(f.Choices) > 1 {
		return "invalid_frame"
	}
	if x.id != "" && x.id != f.ID {
		return "changed_id"
	}
	x.id = f.ID
	if len(f.Choices) == 0 && f.Usage == nil {
		return "empty_frame"
	}
	for _, ch := range f.Choices {
		if ch.Index != 0 || x.finish != "" {
			return "duplicate_choice"
		}
		msg := ch.Delta
		if !x.t.stream {
			msg = ch.Message
		}
		if msg == nil {
			return "missing_message"
		}
		visible := msg.Content != ""
		x.text.WriteString(msg.Content)
		for _, call := range msg.Calls {
			if (x.t.kind != "tool" && x.t.kind != "tool_cold") || call.Index != 0 {
				return "unexpected_tool"
			}
			if call.ID != "" || call.Function.Name != "" {
				if x.callID != "" || call.ID == "" || call.Function.Name != "record_color" {
					return "tool_header"
				}
				x.callID = call.ID
			}
			if x.callID == "" {
				return "tool_order"
			}
			x.args.WriteString(call.Function.Arguments)
			visible = true
		}
		if visible {
			now := time.Now()
			x.visible++
			if x.visible == 1 {
				x.s.first = now.Sub(x.start)
			} else {
				x.s.gap = max(x.s.gap, now.Sub(x.last))
			}
			x.last = now
		}
		x.finish = ch.Finish
	}
	if u := f.Usage; u != nil {
		if x.finish == "" || x.s.prompt != 0 || u.Prompt <= 0 || u.Prompt > 1<<30 ||
			u.Completion <= 0 || u.Completion > x.t.limit || u.Total != u.Prompt+u.Completion ||
			u.Detail.Cached < 0 || u.Detail.Cached > u.Prompt {
			return "invalid_usage"
		}
		x.s.prompt, x.s.generated = u.Prompt, u.Completion
	}
	if x.t.dropAt > 0 && x.visible >= x.t.dropAt && x.finish == "" {
		return "disconnected"
	}
	return ""
}
func (x *exchange) validate() string {
	if x.t.stream && !x.done || x.finish == "" || x.s.prompt == 0 || x.visible == 0 {
		return "incomplete"
	}
	switch x.t.kind {
	case "tool", "tool_cold":
		if x.finish != "tool_calls" || x.callID == "" || !color(x.args.String(), x.t.expected) {
			return "tool_output"
		}
	case "hot", "cold", "object":
		if x.finish != "stop" || !color(x.text.String(), x.t.expected) {
			return "schema_output"
		}
	case "disconnect":
		return "missed_disconnect"
	default:
		if x.finish != "stop" && x.finish != "length" {
			return "finish"
		}
	}
	return "ok"
}

func issue(client *http.Client, cfg config, t task) sample {
	ctx, cancel := context.WithTimeout(context.Background(), cfg.timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "POST", cfg.endpoint, bytes.NewReader(t.body))
	if err != nil {
		return sample{kind: t.kind, outcome: "invalid_request"}
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.tier != "" {
		req.Header.Set("x-keel-tier", cfg.tier)
	}
	x := exchange{t: t, s: sample{kind: t.kind}, start: time.Now()}
	resp, err := client.Do(req)
	if err != nil {
		x.s.outcome = transport(err)
	} else {
		x.s.status = resp.StatusCode
		x.s.outcome = x.consume(ctx, resp, cfg)
		if x.s.outcome == "disconnected" {
			cancel()
		}
		resp.Body.Close()
	}
	x.s.elapsed = time.Since(x.start)
	return x.s
}

func transport(err error) string {
	var ne net.Error
	if errors.Is(err, context.DeadlineExceeded) || errors.As(err, &ne) && ne.Timeout() {
		return "timeout"
	}
	return "transport"
}

func (x *exchange) consume(ctx context.Context, r *http.Response, cfg config) string {
	reader := &io.LimitedReader{R: r.Body, N: int64(cfg.maxBytes) + 1}
	typ, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if r.StatusCode != 200 || !x.t.stream {
		raw, err := io.ReadAll(reader)
		if err != nil {
			return transport(err)
		}
		if reader.N == 0 {
			return "oversize"
		}
		if typ != "application/json" {
			return "content_type"
		}
		if r.StatusCode != 200 {
			var failure struct {
				Error struct{ Type, Code, Message string }
			}
			if json.Unmarshal(raw, &failure) != nil || failure.Error.Code == "" {
				return "invalid_error"
			}
			switch {
			case x.t.rejection != "" && r.StatusCode == 400 &&
				failure.Error.Type == "invalid_request_error" && strings.Contains(failure.Error.Message, x.t.rejection):
				return "rejected"
			case x.t.rejection != "" || x.t.dropAt > 0:
				return "unexpected_status"
			case r.StatusCode == 429 || r.StatusCode == 503 && failure.Error.Code == "constraint_pool_full":
				return "backpressure"
			default:
				return "unexpected_status"
			}
		}
		if code := x.accept(raw); code != "" {
			return code
		}
	} else {
		if typ != "text/event-stream" {
			return "content_type"
		}
		scan := bufio.NewScanner(reader)
		scan.Buffer(make([]byte, 4096), cfg.maxBytes+2)
		for scan.Scan() {
			line := scan.Bytes()
			if len(line) == 0 || line[0] == ':' {
				continue
			}
			data, ok := bytes.CutPrefix(line, []byte("data:"))
			if !ok {
				return "unexpected_sse"
			}
			if code := x.accept(bytes.TrimSpace(data)); code != "" {
				return code
			}
			if x.t.kind == "slow" && !x.done {
				select {
				case <-ctx.Done():
					return "timeout"
				case <-time.After(cfg.delay):
				}
			}
		}
		if scan.Err() != nil {
			return transport(scan.Err())
		}
		if reader.N == 0 {
			return "oversize"
		}
	}
	if x.t.rejection != "" {
		return "accepted_over_budget"
	}
	if x.t.kind == "long" && x.s.generated < cfg.minLong {
		return "short_generation"
	}
	return x.validate()
}
