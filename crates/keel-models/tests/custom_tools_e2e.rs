//! The example is compiled against the public API, including in custom-only builds.
#[path = "../examples/custom_tools/deployment.rs"]
mod deployment;
#[path = "support/http.rs"]
mod http;
#[path = "../examples/custom_tools/model.rs"]
mod model;
#[path = "../examples/custom_tools/output.rs"]
mod output;

use http::{ChildGuard, HttpResponse, http_request, reserve_free_port, wait_http_status};
use keel_models::custom::serving::{Deployment, run_with_args};
use serde_json::{Value, json};
use std::{
    env, fs,
    net::SocketAddr,
    process::Command,
    thread,
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(15);
const ARGS: &str = "KEEL_CUSTOM_TOOLS_TEST_ARGS";

// Cargo supplies no executable path for examples. Run each service in a fresh
// copy of this test process so signal handlers and runtime ownership stay local.
fn service(name: &'static str, args: &[&str]) -> ChildGuard {
    let mut command = Command::new(env::current_exe().unwrap());
    command
        .args(["--exact", "chat_and_live_configuration", "--nocapture"])
        .env(ARGS, serde_json::to_string(args).unwrap());
    ChildGuard::start(name, &mut command)
}

fn address() -> SocketAddr {
    ([127, 0, 0, 1], reserve_free_port()).into()
}

fn chat(addr: SocketAddr, mut body: Value) -> HttpResponse {
    body["model"] = json!("custom-tools");
    body["messages"] = json!([{"role":"user","content":"Hello <end>"}]);
    http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(body.to_string().as_bytes()),
    )
}

fn ok(reply: HttpResponse) -> Value {
    assert_eq!(reply.status, 200, "{}", reply.body_text());
    serde_json::from_slice(&reply.body).unwrap()
}

fn standalone(reply: &str, test: impl FnOnce(SocketAddr)) {
    let addr = address();
    let mut server = service(
        "standalone",
        &[
            "all-in-one",
            "--mock",
            "--bind",
            &addr.to_string(),
            "--reply",
            reply,
        ],
    );
    wait_http_status(addr, "/ready", 200, TIMEOUT, &mut [&mut server]);
    test(addr);
    assert!(server.terminate_and_wait(TIMEOUT).success());
}

fn function() -> Value {
    json!({"type":"function","function":{
        "name":"echo","strict":true,"parameters":{
            "type":"object","required":["text"],"additionalProperties":false,
            "properties":{"text":{"type":"string"}}
        }
    }})
}

fn check_tool_stream(addr: SocketAddr) {
    let mut body = json!({"stream":true,"tools":[function()],"tool_choice":"required"});
    let reply = chat(addr, body.clone());
    assert_eq!(reply.status, 200, "{}", reply.body_text());
    assert!(
        reply
            .header("Content-Type")
            .unwrap()
            .contains("text/event-stream")
    );
    let text = reply.body_text();
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
    let mut reasoning = String::new();
    let mut name = String::new();
    let mut arguments = String::new();
    let mut finished = false;
    for event in text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .take_while(|s| *s != "[DONE]")
    {
        let frame: Value = serde_json::from_str(event).unwrap();
        let choice = &frame["choices"][0];
        let delta = &choice["delta"];
        reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        let function = &delta["tool_calls"][0]["function"];
        name.push_str(function["name"].as_str().unwrap_or_default());
        arguments.push_str(function["arguments"].as_str().unwrap_or_default());
        finished |= choice["finish_reason"] == "tool_calls";
    }
    assert!(finished, "{text}");
    assert_eq!(reasoning, "Use echo.");
    assert_eq!(name, "echo");
    assert_eq!(
        serde_json::from_str::<Value>(&arguments).unwrap(),
        json!({"text":"hello"})
    );
    body["stream"] = json!(false);
    body["tool_choice"] = json!({"type":"function","function":{"name":"echo"}});
    let value = ok(chat(addr, body.clone()));
    assert_eq!(
        value["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "echo"
    );

    body["tools"][0]["function"]["parameters"] = json!({"$ref":"https://example.invalid/schema"});
    assert_eq!(chat(addr, body.clone()).status, 400);
    body["tools"][0]["function"]["parameters"] = json!({"type":"object","required":["missing"]});
    let rejected = chat(addr, body);
    assert_eq!(rejected.status, 500, "{}", rejected.body_text());
    let error: Value = serde_json::from_slice(&rejected.body).unwrap();
    assert_eq!(error["error"]["code"], "tool_schema_violation");

    let unknown = json!({"tools":[function()], "tool_choice":{
        "type":"function", "function":{"name":"unknown"}
    }});
    assert_eq!(chat(addr, unknown).status, 400);
    let unavailable = json!({"tools":[function()], "tool_choice":{
        "type":"allowed_tools", "allowed_tools":{"mode":"required",
        "tools":[{"type":"function","function":{"name":"unknown"}}]}
    }});
    let reply = chat(addr, unavailable);
    assert_eq!(reply.status, 400, "{}", reply.body_text());
}

fn managed() {
    let admin = address();
    let gateway = address();
    let link = address();
    let path = env::temp_dir().join(format!("custom-tools-{}.toml", std::process::id()));
    let endpoint = env::var("KEEL_TEST_CLICKHOUSE").ok();
    let history = endpoint
        .as_ref()
        .map(|url| {
            format!(
                "[observability.clickhouse]\nendpoint = {}\ntable = \"keel_e2e_{:032x}\"\n",
                toml::Value::String(url.clone()),
                keel_observability::new_id()
            )
        })
        .unwrap_or_default();
    fs::write(
        &path,
        format!(
            r#"
[observability]
sample_ratio = 1.0
{history}
[cluster]
link_listen = "tcp:{link}"
admin_bind = "{admin}"
[gateway]
bind = "{gateway}"
with_preprocess = false
[model]
mock = true
reply = "text"
[roles.hybrid]
with_preprocess = true
chunk_cache_bytes = "8MiB"
"#
        ),
    )
    .unwrap();
    let mut master = service("master", &["master", "--config", path.to_str().unwrap()]);
    wait_http_status(admin, "/health", 200, TIMEOUT, &mut [&mut master]);
    fs::remove_file(path).unwrap();
    let mut node = service(
        "node",
        &[
            "node",
            "--name",
            "example",
            "--master",
            &format!("master@tcp:{link}"),
            "--role-hint",
            "hybrid",
        ],
    );
    wait_http_status(
        gateway,
        "/ready",
        200,
        TIMEOUT,
        &mut [&mut master, &mut node],
    );

    let runtime = "/admin/v1/runtime";
    let call = |method: &str, suffix: &str, body: Value| {
        let data = (!body.is_null()).then(|| body.to_string());
        http_request(
            admin,
            method,
            &format!("{runtime}{suffix}"),
            &[],
            data.as_deref().map(str::as_bytes),
        )
    };
    let content = || ok(chat(gateway, json!({})))["choices"][0]["message"]["content"].clone();
    let reply = chat(gateway, json!({}));
    let request_id = reply.header("X-Request-Id").unwrap().to_string();
    assert_eq!(
        ok(reply)["choices"][0]["message"]["content"],
        "Hello from Keel."
    );
    for source in ["memory", "history"] {
        if source == "history" && endpoint.is_none() {
            continue;
        }
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let path = format!("/admin/v1/requests/{request_id}?source={source}");
            let detail = ok(http_request(admin, "GET", &path, &[], None));
            let rows = detail["records"].as_array().unwrap();
            assert!(rows.iter().all(|r| r["request_id"] == request_id));
            if rows
                .iter()
                .any(|r| r["component"] == "preprocess" && r["source"] == "example")
                && rows.iter().any(|r| r["component"] == "router")
                && rows.iter().any(|r| r["event"] == "request.completed")
            {
                assert_eq!(
                    rows.iter()
                        .filter(|r| r["event"] == "request.completed")
                        .count(),
                    1
                );
                assert!(!detail.to_string().contains("Hello from Keel."));
                break;
            }
            assert!(Instant::now() < deadline, "{detail}");
            thread::sleep(Duration::from_millis(25));
        }
    }
    let health = ok(http_request(
        admin,
        "GET",
        "/admin/v1/observability",
        &[],
        None,
    ));
    assert_eq!(health["history_enabled"], endpoint.is_some());
    assert_eq!(health["sample_ratio"], 1.0);
    assert_eq!(chat(gateway, json!({"max_tokens":4096})).status, 200);
    let current = ok(call("GET", "", Value::Null));
    assert_eq!(current["config"]["model"]["reply"], "text");
    assert!(current["config"].get("affinity").is_none());
    for changes in [
        json!({"model":{"mock":false}}),
        json!({"affinity":{"node_cpus":1}}),
        json!({"generation":{"default_tokens":0}}),
    ] {
        let response = call(
            "PATCH",
            "",
            json!({"expected_revision":0,"changes":changes}),
        );
        assert_eq!(response.status, 400, "{}", response.body_text());
    }
    let update = json!({"expected_revision":0,"changes":{
        "model":{"reply":"json"},"generation":{"default_tokens":5}
    }});
    ok(call("POST", "/validate", update.clone()));
    assert_eq!(content(), "Hello from Keel.");
    assert_eq!(ok(call("PATCH", "", update))["revision"], 1);
    let deadline = Instant::now() + TIMEOUT;
    let id = loop {
        let nodes = ok(call("GET", "/nodes", Value::Null));
        let row = &nodes["nodes"][0];
        if row["status"] == "applied" && row["target"]["revision"] == 1 {
            break row["target"]["node_id"].clone();
        }
        assert!(Instant::now() < deadline, "{nodes}");
        thread::sleep(Duration::from_millis(25));
    };
    let plan = ok(call(
        "POST",
        "/plan",
        json!({"expected_revision":1,"node_id":id}),
    ));
    let config: Value =
        serde_json::from_str(plan["assignment"]["model_config_json"].as_str().unwrap()).unwrap();
    assert_eq!(config["reply"], "json");
    // Only the generation change reaches the current assignment.
    assert_eq!(content(), "Hello");
    assert!(node.terminate_and_wait(TIMEOUT).success());
    assert!(master.terminate_and_wait(TIMEOUT).success());
}

#[test]
fn chat_and_live_configuration() {
    if let Ok(args) = env::var(ARGS) {
        run_with_args::<deployment::Chat>(serde_json::from_str(&args).unwrap());
        return;
    }
    assert!(deployment::Chat::extra_usage().contains("--reply"));
    standalone("reasoning", |addr| {
        let value = ok(chat(addr, json!({})));
        let message = &value["choices"][0]["message"];
        assert_eq!(message["content"], "42");
        assert_eq!(message["reasoning_content"], "Compute 6 times 7.");
    });
    standalone("tool", check_tool_stream);
    standalone("json", |addr| {
        let bounded = ok(chat(
            addr,
            json!({
                "max_tokens":13, "response_format":{"type":"json_object"}
            }),
        ));
        assert_eq!(bounded["choices"][0]["finish_reason"], "length");
        assert_eq!(
            bounded["choices"][0]["message"]["content"],
            r#"{"answer":42}"#
        );
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":{
                "type":"object","required":["answer"],"properties":{"answer":{"type":"integer"}}
            }}}),
        ] {
            let response = ok(chat(addr, json!({"response_format":format})));
            assert_eq!(
                response["choices"][0]["message"]["content"],
                r#"{"answer":42}"#
            );
        }
    });
    managed();
}
