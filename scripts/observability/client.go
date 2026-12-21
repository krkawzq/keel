// Closed-loop Chat SSE load generator for the custom_text CPU mock.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"time"
)

type delta struct {
	Choices []struct {
		Delta  struct{ Content string }
		Finish string `json:"finish_reason"`
	}
	Usage struct {
		Generated int `json:"completion_tokens"`
		Prompt    int `json:"prompt_tokens"`
	}
	Error json.RawMessage
}

type sample struct {
	first, elapsed time.Duration
	prompt         int
}

func request(ctx context.Context, client *http.Client, url string, body []byte, tokens int) (sample, error) {
	var s sample
	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		return s, err
	}
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return s, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return s, fmt.Errorf("unexpected response %s %s", resp.Status, resp.Header.Get("Content-Type"))
	}
	var done, finished bool
	var generated int
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		if done || !bytes.HasPrefix(line, []byte("data: ")) {
			return s, fmt.Errorf("invalid SSE sequence")
		}
		if bytes.Equal(line[6:], []byte("[DONE]")) {
			done = true
			continue
		}
		received := time.Since(start)
		var d delta
		if err := json.Unmarshal(line[6:], &d); err != nil {
			return s, err
		}
		if d.Error != nil {
			return s, fmt.Errorf("SSE error")
		}
		for _, choice := range d.Choices {
			if s.first == 0 && choice.Delta.Content != "" {
				s.first = received
			}
			if choice.Finish != "" {
				finished = choice.Finish == "length"
			}
		}
		if d.Usage.Prompt > 0 {
			generated, s.prompt = d.Usage.Generated, d.Usage.Prompt
		}
	}
	s.elapsed = time.Since(start)
	if err := scanner.Err(); err != nil {
		return s, err
	}
	if !done || !finished || s.first == 0 || generated != tokens {
		return s, fmt.Errorf("incomplete stream done=%v finished=%v first=%v tokens=%d/%d", done, finished, s.first, generated, tokens)
	}
	return s, nil
}

func run(client *http.Client, url string, body []byte, n, concurrency, tokens int) ([]sample, time.Duration, error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	samples := make([]sample, n)
	ready := make(chan struct{})
	firstError := make(chan error, 1)
	var wg sync.WaitGroup
	for worker := range concurrency {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-ready
			for i := worker; i < n; i += concurrency {
				s, err := request(ctx, client, url, body, tokens)
				if err != nil {
					select {
					case firstError <- err:
						cancel()
					default:
					}
					return
				}
				samples[i] = s
			}
		}()
	}
	start := time.Now()
	close(ready)
	wg.Wait()
	elapsed := time.Since(start)
	select {
	case err := <-firstError:
		return nil, elapsed, err
	default:
		return samples, elapsed, nil
	}
}

func main() {
	url := flag.String("url", "", "HTTP endpoint")
	tokens := flag.Int("tokens", 8, "completion tokens")
	size := flag.Int("size", 64, "user message bytes")
	concurrency := flag.Int("concurrency", 8, "closed-loop clients")
	n := flag.Int("n", 1000, "measured requests")
	warm := flag.Int("warm", 128, "warmup requests")
	flag.Parse()
	if *concurrency < 1 || *n < *concurrency || *warm < *concurrency || *size < 1 || *tokens < 1 {
		log.Fatal("invalid load parameters")
	}
	body := fmt.Appendf(nil, `{"model":"custom-text","stream":true,"stream_options":{"include_usage":true},"max_tokens":%d,"messages":[{"role":"user","content":"%s"}]}`, *tokens, strings.Repeat("a", *size))
	client := &http.Client{
		Transport: &http.Transport{MaxIdleConnsPerHost: *concurrency},
		Timeout:   20 * time.Second,
	}
	if _, _, err := run(client, *url, body, *warm, *concurrency, *tokens); err != nil {
		log.Fatal("warmup: ", err)
	}
	rows, elapsed, err := run(client, *url, body, *n, *concurrency, *tokens)
	if err != nil {
		log.Fatal("measurement: ", err)
	}
	result := map[string]any{
		"qps": float64(*n) / elapsed.Seconds(), "duration_s": elapsed.Seconds(),
		"prompt_tokens": rows[0].prompt, "completion_tokens": *tokens, "n": *n,
		"warmup": *warm, "concurrency": *concurrency,
	}
	first, total := make([]time.Duration, *n), make([]time.Duration, *n)
	for i, s := range rows {
		if s.prompt != rows[0].prompt {
			log.Fatal("unexpected change in prompt length")
		}
		first[i], total[i] = s.first, s.elapsed
	}
	for name, values := range map[string][]time.Duration{"ttft": first, "total": total} {
		slices.Sort(values)
		for _, p := range []int{50, 95, 99, 100} {
			rank := int(math.Ceil(float64(p) * float64(*n) / 100))
			result[fmt.Sprintf("%s_p%d_us", name, p)] = float64(values[rank-1]) / 1e3
		}
	}
	if err := json.NewEncoder(os.Stdout).Encode(result); err != nil {
		log.Fatal(err)
	}
}
