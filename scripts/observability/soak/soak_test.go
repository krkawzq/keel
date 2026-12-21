package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const (
	fragment = "data: {\"id\":\"a\",\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n"
	finish   = "data: {\"id\":\"a\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	account  = "data: {\"id\":\"a\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":12}}\n\n"
	done     = "data: [DONE]\n\n"
)

func TestWire(t *testing.T) {
	ok := fragment + finish + account + done
	for _, test := range []struct{ raw, expected string }{
		{ok, "ok"},
		{fragment + finish + done, "incomplete"},
		{fragment + finish + account, "incomplete"},
		{fragment + account + finish + done, "invalid_usage"},
		{fragment + finish + account + account + done, "invalid_usage"},
		{fragment + finish + fragment + account + done, "duplicate_choice"},
		{fragment + finish + finish + account + done, "duplicate_choice"},
		{ok + done, "after_done"},
		{strings.Replace(ok, "\"a\"", "\"b\"", 1), "changed_id"},
		{strings.Replace(ok, "12", "13", 1), "invalid_usage"},
		{strings.Replace(ok, "12", "12,\"prompt_tokens_details\":{\"cached_tokens\":11}", 1), "invalid_usage"},
		{"data: {\"id\":\"a\",\"error\":{}}\n\n", "invalid_frame"},
		{"data: 1\n\n", "invalid_frame"},
		{strings.Repeat(":", 3000), "oversize"},
	} {
		resp := http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(test.raw))}
		x := exchange{t: task{kind: "plain", stream: true, limit: 32}, start: time.Now()}
		if got := x.consume(context.Background(), &resp, config{maxBytes: 2048}); got != test.expected {
			t.Errorf("wanted %s got %s", test.expected, got)
		}
	}
}

func TestToolSplitAcrossMigration(t *testing.T) {
	for _, args := range []string{`{"color":"green"}`, `{"color":"red"}`, `{"color":"green","color":"green"}`, `{"color":"green"}{}`} {
		for split := 0; split <= len(args); split++ {
			x := exchange{t: task{kind: "tool", stream: true, limit: 20, expected: "green"}, start: time.Now()}
			first := fmt.Sprintf(`{"id":"a","choices":[{"delta":{"tool_calls":[{"id":"foo","function":{"name":"record_color","arguments":%q}}]}}]}`, args[:split])
			second := fmt.Sprintf(`{"id":"a","choices":[{"delta":{"tool_calls":[{"function":{"arguments":%q}}]},"finish_reason":"tool_calls"}]}`, args[split:])
			for _, data := range []string{first, second, strings.TrimSpace(account[6:]), "[DONE]"} {
				if got := x.accept([]byte(data)); got != "" {
					t.Fatal(got)
				}
			}
			if (x.validate() == "ok") != (args == `{"color":"green"}`) {
				t.Fatal("bad tool validation")
			}
		}
	}
}

func TestPhaseGenerator(t *testing.T) {
	for name := range phases {
		for i := range 32 {
			a, b := makeTask(config{seed: 1}, name, i, 2), makeTask(config{seed: 1}, name, i, 2)
			if string(a.body) != string(b.body) || !json.Valid(a.body) {
				t.Fatal(name)
			}
			if a.kind == "disconnect" && (a.dropAt < 1 || a.dropAt > 4) {
				t.Fatal("bad disconnect point")
			}
		}
	}
	seen := map[string]bool{}
	for i := range 2048 {
		key := makeTask(config{}, "cold", i, 0).expected
		if seen[key] {
			t.Fatal("duplicate cold key")
		}
		seen[key] = true
		if makeTask(config{}, "hot", i, 0).expected != "green" {
			t.Fatal("inconsistent hot key")
		}
	}
}

func TestBurstAndRecovery(t *testing.T) {
	var shed, requests atomic.Int32
	shed.Store(3)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if shed.Add(-1) >= 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(503)
			fmt.Fprint(w, `{"error":{"code":"constraint_pool_full"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, fragment+finish+account+done)
	}))
	defer server.Close()
	cfg := config{endpoint: server.URL, concurrency: 8, count: 64, tokens: 32, timeout: 3 * time.Second, recovery: 2 * time.Second, maxBytes: 2048, burst: 8, burstPause: time.Millisecond}
	client := server.Client()
	row, ok := run(cfg, client, "long", 1)
	if ok || row["peak"].(int32) > 8 || row["total"].(metrics).Outcomes["ok"] != 61 {
		t.Fatal(row)
	}
	shed.Store(2)
	cfg.allowed = 2
	if _, ok := run(cfg, client, "long", 2); !ok {
		t.Fatal("bounded shedding")
	}
	shed.Store(1)
	recovery, ok := probe(cfg, client, 1, "plain")
	if !ok || recovery["attempts"] != 2 || requests.Load() != 130 {
		t.Fatal(recovery)
	}
}

func TestFailureIsolation(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(400)
		fmt.Fprint(w, `{"error":{"code":"bad_request","type":"invalid_request_error","message":"tool count exceeds 512"}}`)
	}))
	defer server.Close()
	cfg := config{endpoint: server.URL, maxBytes: 1024, timeout: time.Second}
	for phase, want := range map[string]string{"invalid": "rejected", "hot": "unexpected_status"} {
		if s := issue(server.Client(), cfg, makeTask(cfg, phase, 0, 0)); s.outcome != want {
			t.Fatal(s)
		}
	}
}

func TestStalledResponseAndCancellation(t *testing.T) {
	cancelled := make(chan struct{}, 2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, strings.Repeat(fragment, 5))
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
			cancelled <- struct{}{}
		case <-time.After(3 * time.Second):
		}
	}))
	defer server.Close()
	cfg := config{endpoint: server.URL, maxBytes: 2048, timeout: 250 * time.Millisecond}
	for phase, want := range map[string]string{"disconnect": "disconnected", "long": "timeout"} {
		if s := issue(server.Client(), cfg, makeTask(cfg, phase, 0, 0)); s.outcome != want {
			t.Fatal(s)
		}
		select {
		case <-cancelled:
		case <-time.After(2 * time.Second):
			t.Fatal("cancellation was not propagated")
		}
	}
}

func TestLimitsRejectOnlyForTheExpectedReason(t *testing.T) {
	for i := range phases["limits"] {
		task := makeTask(config{}, "limits", i, 0)
		if task.rejection == "" {
			t.Fatal("budget missing")
		}
		for _, reason := range []string{"incorrect model", task.rejection} {
			raw := fmt.Sprintf(`{"error":{"type":"invalid_request_error","code":"invalid_request","message":%q}}`, reason)
			resp := http.Response{StatusCode: 400, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(raw))}
			x := exchange{t: task}
			if accepted := x.consume(context.Background(), &resp, config{maxBytes: 1024}) == "rejected"; accepted != (reason == task.rejection) {
				t.Fatal("rejection mismatch", task.kind)
			}
		}
	}
}

func TestBufferedConstraintAndLateFrame(t *testing.T) {
	one := `{"id":"id","choices":[{"message":{"content":"{\"color\":\"green\"}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":11,"total_tokens":20}}`
	for _, input := range []struct{ body, want string }{
		{one, "ok"},
		{one + one, "invalid_frame"},
		{strings.Replace(one, "green", "wrong", 1), "schema_output"},
		{strings.Replace(one, "stop", "length", 1), "schema_output"},
		{strings.Replace(one, "20", "19", 1), "invalid_usage"},
	} {
		resp := http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(input.body))}
		x := exchange{t: makeTask(config{}, "hot", 1, 1), start: time.Now()}
		if got := x.consume(context.Background(), &resp, config{maxBytes: 1024}); got != input.want {
			t.Fatalf("got %s expected %s", got, input.want)
		}
	}
}
