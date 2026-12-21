package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type config struct {
	endpoint, model, tier                              string
	seed, concurrency, count, prefix, tokens, maxBytes int
	timeout, delay, recovery                           time.Duration
	allowed                                            int
	checkCold                                          bool
	burstPause                                         time.Duration
	burst                                              int
	ttftBudget, gapBudget                              time.Duration
	minLong                                            int
}

type metrics struct {
	Attempts, PromptTokens, CompletionTokens int
	Outcomes                                 map[string]int
	HTTP                                     map[int]int
	TTFTms, TotalMs, MaxGapMs                map[int]float64
	first, total, gaps                       []time.Duration
}

func (m *metrics) add(s sample) {
	if m.Outcomes == nil {
		m.Outcomes = map[string]int{}
		m.HTTP = map[int]int{}
	}
	m.Attempts++
	m.HTTP[s.status]++
	m.Outcomes[s.outcome]++
	if s.outcome == "ok" {
		m.PromptTokens += s.prompt
		m.CompletionTokens += s.generated
		m.total = append(m.total, s.elapsed)
		if s.first > 0 {
			m.first = append(m.first, s.first)
		}
		if s.gap > 0 {
			m.gaps = append(m.gaps, s.gap)
		}
	}
}

func quantiles(v []time.Duration) map[int]float64 {
	if len(v) == 0 {
		return nil
	}
	slices.Sort(v)
	q := map[int]float64{}
	for _, p := range []int{50, 95, 99, 100} {
		q[p] = float64(v[(p*len(v)+99)/100-1]) / 1e6
	}
	return q
}
func (m *metrics) finish() {
	m.TTFTms = quantiles(m.first)
	m.TotalMs = quantiles(m.total)
	m.MaxGapMs = quantiles(m.gaps)
}

func run(cfg config, client *http.Client, phase string, round int) (object, bool) {
	var active, peak atomic.Int32
	var wg sync.WaitGroup
	samples := make(chan sample, cfg.concurrency)
	ready := make(chan struct{})
	var next atomic.Int32
	var start time.Time
	for range cfg.concurrency {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-ready
			for {
				i := int(next.Add(1)) - 1
				if i >= cfg.count {
					return
				}
				if cfg.burst > 0 {
					time.Sleep(time.Until(start.Add(time.Duration(i/cfg.burst) * cfg.burstPause)))
				}
				t := makeTask(cfg, phase, i, round)
				n := active.Add(1)
				for h := peak.Load(); h < n; h = peak.Load() {
					if peak.CompareAndSwap(h, n) {
						break
					}
				}
				s := issue(client, cfg, t)
				active.Add(-1)
				if !t.stream {
					s.first = 0
				}
				samples <- s
			}
		}()
	}
	go func() { wg.Wait(); close(samples) }()
	start = time.Now()
	close(ready)
	var total metrics
	by := map[string]*metrics{}
	for s := range samples {
		total.add(s)
		if by[s.kind] == nil {
			by[s.kind] = new(metrics)
		}
		by[s.kind].add(s)
	}
	elapsed := time.Since(start)
	total.finish()
	for _, m := range by {
		m.finish()
	}
	expected := total.Outcomes["disconnected"] + total.Outcomes["rejected"]
	ok := total.Outcomes["ok"]
	shed := total.Outcomes["backpressure"]
	passed := ok+expected+shed == cfg.count && shed <= cfg.allowed && shed < cfg.count
	if cfg.gapBudget > 0 && total.MaxGapMs[99] > float64(cfg.gapBudget)/1e6 {
		passed = false
	}
	if cfg.ttftBudget > 0 && total.TTFTms[99] > float64(cfg.ttftBudget)/1e6 {
		passed = false
	}
	eligible := cfg.count - expected
	var success any
	if eligible > 0 {
		success = float64(ok) / float64(eligible)
	}
	row := object{"round": round, "phase": phase, "start_unix_ms": start.UnixMilli(), "seconds": elapsed.Seconds(),
		"ok_qps": float64(ok) / elapsed.Seconds(), "success_fraction": success, "peak": peak.Load(), "by_kind": by, "total": total}
	return row, passed
}

// Bound time spent waiting for the ordinary path to resume after load.
func probe(cfg config, client *http.Client, round int, kind string) (object, bool) {
	start := time.Now()
	end := start.Add(cfg.recovery)
	attempts := 0
	for time.Now().Before(end) {
		attempts++
		c := cfg
		c.timeout = min(time.Until(end), cfg.timeout)
		s := issue(client, c, makeTask(cfg, kind, cfg.count, round))
		if s.outcome == "ok" {
			return object{"attempts": attempts, "ms": time.Since(start).Milliseconds()}, true
		}
		time.Sleep(min(200*time.Millisecond, time.Until(end)))
	}
	return object{"attempts": attempts, "timeout": true}, false
}

func main() {
	var c config
	var port, rounds int
	var schedule string
	flag.IntVar(&port, "port", 0, "isolated IPv4 loopback HTTP port (required)")
	flag.StringVar(&c.model, "model", "custom-text", "test model")
	flag.StringVar(&c.tier, "tier", "", "optional Keel service tier")
	flag.StringVar(&schedule, "phases", "plain", "comma-separated scenario names")
	flag.IntVar(&c.count, "n", 16, "requests per phase")
	flag.IntVar(&rounds, "rounds", 1, "repetitions of the full schedule")
	flag.IntVar(&c.seed, "seed", 1, "synthetic key namespace and cancellation seed")
	flag.IntVar(&c.concurrency, "concurrency", 4, "maximum active clients")
	flag.IntVar(&c.prefix, "prefix", 384, "repetitions of a synthetic input word")
	flag.IntVar(&c.tokens, "tokens", 512, "output budget for long, slow and cancelled streams")
	flag.IntVar(&c.maxBytes, "response-bytes", 1<<20, "maximum response bytes")
	flag.DurationVar(&c.timeout, "timeout", 60*time.Second, "deadline per request")
	flag.DurationVar(&c.recovery, "recovery", 10*time.Second, "probe window after a phase")
	flag.DurationVar(&c.delay, "read-delay", 10*time.Millisecond, "pause per slow consumer event")
	flag.IntVar(&c.allowed, "allow-shed", 0, "maximum backpressured submissions per phase")
	flag.BoolVar(&c.checkCold, "probe-cold", false, "also require recovery of an unseen schema")
	flag.DurationVar(&c.ttftBudget, "ttft-p99", 0, "maximum successful streaming TTFT p99 (0 disables)")
	flag.IntVar(&c.burst, "burst", 0, "requests in a paced burst (0 selects closed loop)")
	flag.DurationVar(&c.burstPause, "interval", time.Second, "minimum interval between scheduled burst releases")
	flag.DurationVar(&c.gapBudget, "gap-p99", 0, "maximum p99 of per-stream visible gaps (0 disables)")
	flag.IntVar(&c.minLong, "min-long", 0, "minimum generated tokens for a long request")
	flag.Parse()
	names := strings.Split(schedule, ",")
	if c.gapBudget < 0 || c.minLong < 0 || c.minLong > c.tokens || c.burst < 0 || c.burst > c.count || c.burstPause <= 0 || c.burstPause > time.Minute || c.ttftBudget < 0 ||
		flag.NArg() != 0 || port < 1 || port > 65535 || c.concurrency < 1 || c.concurrency > 256 || c.count < c.concurrency || c.count > 100000 ||
		rounds < 1 || rounds > 1000 || len(names) > 32 || c.maxBytes < 1024 || c.maxBytes > 16<<20 || c.concurrency*c.maxBytes > 256<<20 ||
		c.timeout <= 0 || c.timeout > 30*time.Minute || c.recovery <= 0 || c.recovery > 5*time.Minute || c.delay < 0 || c.delay > time.Second ||
		c.tokens < 8 || c.tokens > 32768 || c.prefix < 1 || c.prefix > 65536 || c.allowed < 0 || c.allowed >= c.count || c.seed < 0 || c.seed > 1<<30 ||
		c.model == "" || len(c.model) > 256 || len(c.tier) > 128 {
		fmt.Fprintln(os.Stderr, "invalid load settings, see -help")
		os.Exit(2)
	}
	for _, name := range names {
		if phases[name] == nil {
			fmt.Fprintln(os.Stderr, "unknown phase")
			os.Exit(2)
		}
	}
	c.endpoint = "http://127.0.0.1:" + strconv.Itoa(port) + "/v1/chat/completions"
	client := &http.Client{Transport: &http.Transport{DisableCompression: true, MaxResponseHeaderBytes: 32768,
		MaxConnsPerHost: c.concurrency, MaxIdleConnsPerHost: c.concurrency},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	out := json.NewEncoder(os.Stdout)
	passed := true
	for i := range rounds * len(names) {
		phase := names[i%len(names)]
		fmt.Fprintf(os.Stderr, "starting %d %s at %d\n", i, phase, time.Now().UnixMilli())
		row, ok := run(c, client, phase, i)
		recovery, healthy := probe(c, client, i, "plain")
		if healthy && c.checkCold {
			var cold object
			cold, healthy = probe(c, client, i, "cold")
			row["compiler_recovery"] = cold
		}
		row["recovery"] = recovery
		row["passed"] = ok && healthy
		if out.Encode(row) != nil {
			os.Exit(2)
		}
		passed = passed && ok && healthy
		if !healthy {
			break
		}
	}
	client.CloseIdleConnections()
	if !passed {
		os.Exit(1)
	}
}
