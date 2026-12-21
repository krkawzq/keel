use super::*;

#[test]
fn gateway_checks_declarations_without_any_prefill_or_decode_replicas() {
    let dir = write_synthetic_deepseek_v41_checkpoint();
    let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
    let pool = Pool::new(PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("preprocess")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("preprocess").unwrap();
    let link = Link::new_runtime(LinkConfig {
        name: "schema-check".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let endpoint = |name| link.endpoint(name, EndpointOpts::default()).unwrap();
    let router_ep = endpoint("router");
    let (mux, mux_source) = ResponseStreamMux::new(link.clone(), endpoint("gateway"));
    let handler = DeepSeekV41GatewayHandler::from_router(
        DeepSeekV41GatewayConfig::new(vec![Policy::default().id], TierId::new("fast")),
        Arc::new(ReqIdGenerator::new(1)),
        RouterBridge::new(mux, router_ep.addr(), Duration::from_secs(5)),
    )
    .with_fixed_worker(keel_gateway::WorkerTarget {
        proc_name: link.name().to_owned(),
        ep_name: "preprocess".into(),
    });
    let router = RouterEndpoint::new(
        Router::new(QosPolicy::default(), RouterConfig::default()),
        link.clone(),
        router_ep,
    );
    let preprocess = DeepSeekV41PreprocessHandler::new(
        model,
        Domain::of(&MockConfig::default().capabilities()),
        link.name().to_owned(),
        pool.clone(),
        lane.clone(),
    );
    let worker = PreprocessWorker::new(
        link.name().to_owned(),
        endpoint("preprocess"),
        pool,
        lane,
        Arc::new(preprocess),
        Arc::new(MediaStash::new(1 << 20)),
    );
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..HttpConfig::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("schema-check"))
        .build()
        .unwrap();
    let event_loop = rt.loops().next().unwrap().clone();
    let _link = event_loop.attach(link.runtime_source(|_, _| Flow::Idle).unwrap());
    let _router = event_loop.attach(RouterSource::new(router, Duration::from_millis(5)));
    let _worker = event_loop.attach(PreprocessWorkerSource::new(
        worker,
        Duration::from_secs(60),
        Duration::ZERO,
    ));
    let _mux = event_loop.attach(mux_source);
    let (stop, shutdown) = oneshot::channel::<()>();
    let _server = event_loop.spawn_local(move || async move {
        server
            .serve(
                Arc::new(handler),
                Box::pin(async move {
                    let _ = shutdown.await;
                }),
            )
            .await
            .unwrap();
    });

    let post = |path: &str, mut body: Value| {
        body["model"] = json!(Policy::default().id);
        if path == "/v1/responses" {
            body["input"] = json!("hello");
        } else {
            body["messages"] = json!([{"role":"user","content":"hello"}]);
        }
        http_request(
            addr,
            "POST",
            path,
            &[("anthropic-version", "2023-06-01")],
            Some(&serde_json::to_vec(&body).unwrap()),
        )
    };
    let count_path = "/v1/messages/count_tokens";
    let reject = |path, mut body: Value, reason: &str| {
        if path != count_path {
            body["stream"] = json!(true);
        }
        let reply = post(path, body);
        assert_eq!(reply.status, 400, "{}", reply.body_text());
        let wire: Value = serde_json::from_slice(&reply.body).unwrap();
        assert_eq!(wire["error"]["type"], "invalid_request_error", "{wire}");
        assert!(
            wire["error"]["message"].as_str().unwrap().contains(reason),
            "{wire}"
        );
    };
    let chat = "/v1/chat/completions";
    let tools = (0..513)
        .map(|i| json!({"type":"function","function":{"name":format!("search_{i}")}}))
        .collect::<Vec<_>>();
    reject(chat, json!({"tools":tools}), "tool count");
    let deep = (0..64).fold(json!(true), |child, _| json!({"items":child}));
    let shared = |levels| {
        let mut defs = json!({"0":{"type":"integer"}});
        for i in 1..=levels {
            let branch = json!({"$ref":format!("#/$defs/{}", i-1)});
            defs[i.to_string()] = json!({"anyOf":[branch,branch]});
        }
        json!({"$ref":format!("#/$defs/{levels}"),"$defs":defs})
    };
    let choices = (0..4)
        .map(|i| json!({"enum":(i*1024..(i+1)*1024).collect::<Vec<_>>()}))
        .collect::<Vec<_>>();
    // Structural limits apply to both non-strict and strict tool declarations.
    for (schema, reason) in [
        (deep.clone(), "depth"),
        (json!({"enum":vec![0;1025]}), "enum"),
        (json!({"description":"x".repeat(2 * 1024 * 1024)}), "bytes"),
    ] {
        reject(
            chat,
            json!({"tools":[{"type":"function","function":{"name":"lookup","parameters":schema}}]}),
            reason,
        );
    }
    // Constrained schema limits (expansion, cycle, regex, 512 KiB) apply to
    // strict tools and response schemas.
    for (schema, reason) in [
        (deep, "depth"),
        (json!({"enum":vec![0;1025]}), "enum"),
        (json!({"oneOf":choices}), "expansion"),
        (shared(20), "expansion"),
        (json!({"anyOf":[{"type":"null"},{"$ref":"#"}]}), "cyclic"),
        (json!({"pattern":"(a+)+$"}), "pattern"),
        (json!({"pattern":"x{10000}"}), "repetition"),
        (json!({"description":"x".repeat(524288)}), "bytes"),
    ] {
        reject(
            chat,
            json!({"tools":[{"type":"function","function":{"name":"lookup","strict":true,"parameters":schema}}]}),
            reason,
        );
        reject(
            chat,
            json!({"response_format":{"type":"json_schema","json_schema":{"schema":schema}}}),
            reason,
        );
    }
    let schema = json!({"pattern":"(.+)+"});
    // Non-strict tool schemas do not enter local validator or compiler regex engines.
    let reply = post(
        count_path,
        json!({"tools":[{"name":"lookup","input_schema":schema}]}),
    );
    assert_eq!(reply.status, 200, "{}", reply.body_text());
    reject(
        "/v1/messages",
        json!({"tools":[{"name":"lookup","strict":true,"input_schema":schema}]}),
        "pattern",
    );
    reject(
        "/v1/messages",
        json!({"output_config":{"format":{"type":"json_schema","schema":schema}}}),
        "pattern",
    );
    reject(
        "/v1/responses",
        json!({"tools":[{"type":"function","name":"lookup","strict":true,"parameters":schema}]}),
        "pattern",
    );
    reject(
        "/v1/responses",
        json!({"text":{"format":{"type":"json_schema","schema":schema}}}),
        "pattern",
    );

    // Each strict tool fits independently through both admission and DSML projection.
    // Combining their shared subtrees exceeds the 65,536-unit expansion budget
    // even though the input contains few literal values.
    let shared_object = |levels| {
        let mut defs = json!({"0":{"type":"integer"}});
        for i in 1..=levels {
            let branch = json!({"$ref":format!("#/$defs/{}", i-1)});
            defs[i.to_string()] = json!({"anyOf":[branch,branch]});
        }
        json!({"type":"object","properties":{"x":{"$ref":format!("#/$defs/{levels}")}},"$defs":defs})
    };
    let declarations = (0..17)
        .map(|i| {
            json!({
                "name": format!("lookup_{i}"),
                "strict": true,
                "input_schema": shared_object(11)
            })
        })
        .collect::<Vec<_>>();
    reject("/v1/messages", json!({"tools":declarations}), "expansion");
    reject(count_path, json!({"tools":declarations}), "expansion");
    let reply = post(count_path, json!({"tools":&declarations[..1]}));
    assert_eq!(reply.status, 200, "{}", reply.body_text());

    // Large non-strict catalogs (e.g., 320 tools exceeding 512 KiB) pass default admission.
    let long_desc = "x".repeat(1800);
    let large_non_strict = (0..320)
        .map(|i| {
            json!({
                "name": format!("mcp__rea__tool_{i:03}"),
                "description": long_desc,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "pattern": "^[^\\x00]*$"},
                        "mode": {"enum": ["summary", "complete"]}
                    }
                }
            })
        })
        .collect::<Vec<_>>();
    let reply = post(count_path, json!({"tools": large_non_strict}));
    assert_eq!(reply.status, 200, "{}", reply.body_text());

    let tools = (0..100)
        .map(|i| {
            json!({
                "name":format!("search_{i}"),"input_schema":{"type":"object",
                "$defs":{"tag":{"enum":(0..64).collect::<Vec<_>>()}},
                "properties":{"tags":{"type":"array","items":{"$ref":"#/$defs/tag"}},
                    "query":{"type":"string","pattern":"^[a-z]+(?: [a-z]+)*$"}}}
            })
        })
        .collect::<Vec<_>>();
    let reply = post(count_path, json!({"tools":tools}));
    assert_eq!(reply.status, 200, "{}", reply.body_text());
    let tree = json!({"type":"object","properties":{
        "children":{"type":"array","items":{"$ref":"#"}}
    }});
    let reply = post(
        count_path,
        json!({"tools":[{
            "name":"visit_tree","input_schema":tree,"strict":true
        }]}),
    );
    assert_eq!(reply.status, 200, "{}", reply.body_text());
    let _ = stop.send(());
    rt.shutdown();
    remove_dir_quiet(&dir);
}
