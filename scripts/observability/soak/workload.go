// Synthetic Chat workloads for an isolated Keel gateway.
package main

import (
	"encoding/json"
	"fmt"
	"strings"
)

type object = map[string]any
type task struct {
	kind                string
	stream              bool
	expected, rejection string
	limit, dropAt       int
	body                []byte
}

var phases = map[string][]string{
	"plain":      {"plain"},
	"hot":        {"hot"},
	"cold":       {"cold"},
	"tool":       {"tool"},
	"tool_cold":  {"tool_cold"},
	"object":     {"object"},
	"churn":      {"hot", "cold", "hot", "tool_cold", "tool", "plain", "object", "cold"},
	"fanout":     {"fanout"},
	"invalid":    {"invalid"},
	"limits":     {"invalid", "enum", "cyclic", "expansion", "bytes", "depth"},
	"isolation":  {"plain", "enum", "hot", "cyclic", "tool", "expansion", "plain", "invalid"},
	"disconnect": {"disconnect"},
	"long":       {"long"},
	"prefill":    {"prefill"},
	"slow":       {"slow"},
	"mixed":      {"plain", "hot", "cold", "tool", "disconnect", "invalid", "plain", "hot"},
	"switch":     {"long", "prefill", "hot", "tool", "plain", "disconnect", "slow", "cold"},
}

// Exercise independent validation budgets with small deterministic fixtures.
func overBudget(kind string) object {
	switch kind {
	case "enum":
		return object{"enum": make([]int, 1025)}
	case "cyclic":
		return object{"anyOf": []object{{"type": "null"}, {"$ref": "#"}}}
	case "expansion":
		defs := object{"0": object{"type": "string"}}
		for i := 1; i <= 20; i++ {
			branch := object{"$ref": fmt.Sprintf("#/$defs/%d", i-1)}
			defs[fmt.Sprint(i)] = object{"anyOf": []object{branch, branch}}
		}
		return object{"$ref": "#/$defs/20", "$defs": defs}
	case "depth":
		nested := object{"type": "string"}
		for range 65 {
			nested = object{"items": nested, "type": "array"}
		}
		return nested
	case "bytes":
		return object{"description": strings.Repeat("a", 512*1024)}
	}
	panic("unknown budget")
}

func makeTask(cfg config, phase string, i, round int) task {
	cycle := phases[phase]
	t := task{kind: cycle[i%len(cycle)], stream: (i/len(cycle))%2 == 0, limit: 96, expected: "green"}
	id := fmt.Sprintf("%d_%d_%d", cfg.seed, round, i)
	if t.kind == "cold" || t.kind == "tool_cold" {
		t.expected = "k" + id
	}
	prompt := "Return the single word green."
	schema := object{
		"type":       "object",
		"properties": object{"color": object{"type": "string", "enum": []string{t.expected}}},
		"required":   []string{"color"}, "additionalProperties": false,
	}
	b := object{"model": cfg.model, "temperature": 0, "thinking": object{"type": "disabled"}}
	switch t.kind {
	case "hot", "cold":
		prompt = fmt.Sprintf("Return exactly the JSON object {\"color\":%q}.", t.expected)
		b["response_format"] = object{"type": "json_schema", "json_schema": object{"name": "color", "strict": true, "schema": schema}}
	case "object":
		prompt = "Return exactly the JSON object {\"color\":\"green\"}."
		b["response_format"] = object{"type": "json_object"}
	case "tool", "tool_cold":
		prompt = "Call record_color once with color " + t.expected + "."
		b["tools"] = []object{{"type": "function", "function": object{
			"name": "record_color", "strict": true,
			"description": "Record a color", "parameters": schema,
		}}}
		b["tool_choice"] = object{"type": "function", "function": object{"name": "record_color"}}
	case "enum", "cyclic", "expansion", "depth", "bytes":
		t.rejection = t.kind
		b["response_format"] = object{"type": "json_schema", "json_schema": object{"name": "limits", "schema": overBudget(t.kind)}}
	case "invalid":
		t.rejection = "tool count"
		tools := make([]object, 1025)
		for j := range tools {
			tools[j] = object{"type": "function", "function": object{"name": fmt.Sprintf("search_%d", j)}}
		}
		b["tools"] = tools
	case "fanout":
		prompt = "Common synthetic prefix:" + strings.Repeat(" garden", cfg.prefix) + "\nTask " + id + ". " + prompt
	case "prefill":
		prompt = strings.Repeat(" garden", cfg.prefix) + "\n" + prompt
	case "long", "disconnect", "slow":
		prompt = "Count from 1 to 100000 in order, one number per line, without skipping any."
		t.stream = true
		t.limit = cfg.tokens
		if t.kind == "disconnect" {
			// Deterministic per-request jitter, independent of worker scheduling.
			t.dropAt = 1 + int((uint64(cfg.seed+1)*0xd6e8feb86659fd93^uint64(i+1)*0x9e3779b97f4a7c15)>>62)
		}
	}
	if t.stream {
		b["stream_options"] = object{"include_usage": true}
	}
	b["stream"] = t.stream
	b["max_tokens"] = t.limit
	if t.kind != "fanout" {
		prompt = "Task " + id + ". " + prompt
	}
	b["messages"] = []object{{"role": "user", "content": prompt}}
	t.body, _ = json.Marshal(b)
	return t
}
