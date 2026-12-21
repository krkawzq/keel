use super::*;
use keel_router::{
    AssignedReplicaSpec, ClusterState, IncarnationId, NodeAssignment, NodeState, ReplicaRole,
    RouterConfig, TierId, defaults,
    membership::{DefaultLifecycle, RecoveryConfig},
    wire::NodeHelloReq,
};
use serde_json::json;

fn config() -> HookConfig {
    toml::from_str(
        r#"
        name = "observe"
        event = "cluster.node_joined"
        type = "embedded"
        labels = ["rack"]
    "#,
    )
    .unwrap()
}

fn hello(i: u64) -> NodeHelloReq {
    NodeHelloReq {
        await_controller: false,
        node_name: format!("worker-{i}"),
        proc_name: format!("worker-{i}"),
        control_ep: "control".into(),
        link_addr: None,
        transport_peer_addr: "local".into(),
        incarnation: IncarnationId(i),
        labels: [
            ("rack".into(), "A".into()),
            ("secret".into(), "omitted".into()),
        ]
        .into(),
        role_hint: None,
        inventory: Default::default(),
    }
}

fn wait(f: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !f() {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn validate_subscriptions_before_starting() {
    let c = config();
    assert!(validate(&[c.clone(), c.clone()]).is_err());
    for invalid in [
        HookConfig {
            kind: HookType::Exec,
            ..c.clone()
        },
        HookConfig {
            command: vec!["script".into()],
            ..c.clone()
        },
        HookConfig {
            event: "cluster.typo".into(),
            ..c.clone()
        },
        HookConfig {
            timeout_secs: 0,
            ..c.clone()
        },
        HookConfig {
            queue_capacity: 0,
            ..c.clone()
        },
        HookConfig {
            max_retries: u32::MAX,
            ..c.clone()
        },
    ] {
        assert!(validate(&[invalid]).is_err());
    }
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    assert!(HookManager::attach(&mut router, &[c], |_| Err("unknown handler".into())).is_err());
}

#[test]
fn capacity_event_captures_assignment_before_retirement_and_retries_same_delivery() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default())
        .with_node_assigner(|_: &NodeState, _: &ClusterState| {
            Some(NodeAssignment {
                replicas: vec![AssignedReplicaSpec {
                    role: ReplicaRole::Decode,
                    tier: Some(TierId::new("general")),
                    execution: keel_router::MemberAssignment::local(4, vec![]),
                    ep_name: "replica".into(),
                    extra_config_json: "omitted".into(),
                }],
                model_config_json: "omitted".into(),
                ..Default::default()
            })
        })
        .with_lifecycle_policy(DefaultLifecycle::new(
            Duration::ZERO,
            RecoveryConfig {
                request_replacement: true,
                ..Default::default()
            },
            true,
        ));
    let cfg = HookConfig {
        event: "cluster.capacity_requested".into(),
        max_retries: 1,
        ..config()
    };
    let (out, input) = mpsc::channel();
    let manager = HookManager::attach(&mut router, &[cfg], |_| {
        let out = out.clone();
        Ok(Box::new(move |r: &HookRequest, _: &HookContext| {
            out.send(json!(r)).unwrap();
            if r.attempt == 1 {
                HookOutcome::Retry
            } else {
                HookOutcome::Success
            }
        }))
    })
    .unwrap();
    let joined = router.on_node_hello(hello(1), None, None).unwrap();
    router.on_node_down(joined.node_id);
    let first = input.recv_timeout(Duration::from_secs(3)).unwrap();
    let next = input.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(first["record"]["detail"], "PeerDisconnected");
    assert_eq!(first["node"]["name"], "worker-1");
    assert_eq!(first["node"]["labels"], json!({"rack":"A"}));
    assert_eq!(first["node"]["assignment"][0]["tier"], "general");
    assert_eq!(first["node"]["assignment"][0]["tp"], 4);
    assert!(!first.to_string().contains("omitted"));
    assert_eq!(first["delivery_id"], next["delivery_id"]);
    assert_eq!(next["attempt"], 2);
    wait(|| manager.status()["hooks"][0]["state"]["succeeded"] == 1);
    assert_eq!(manager.status()["hooks"][0]["state"]["retries"], 1);
}

#[test]
fn blocked_handler_does_not_block_router_or_other_subscribers() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let slow = HookConfig {
        queue_capacity: 1,
        ..config()
    };
    let fast = HookConfig {
        name: "fast".into(),
        ..config()
    };
    let manager = HookManager::attach(&mut router, &[slow, fast], |name| {
        let slow = name == "observe";
        Ok(Box::new(move |r: &HookRequest, ctx: &HookContext| {
            if slow {
                while !ctx.cancelled() {
                    thread::sleep(Duration::from_millis(5));
                }
            } else if r.record.incarnation.0 == 1 {
                panic!("test handler fault");
            }
            HookOutcome::Success
        }))
    })
    .unwrap();
    router.on_node_hello(hello(1), None, None).unwrap();
    wait(|| !manager.status()["hooks"][0]["state"]["active"].is_null());
    for i in 2..=4 {
        router.on_node_hello(hello(i), None, None).unwrap();
    }
    wait(|| manager.status()["hooks"][1]["state"]["succeeded"] == 3);
    let status = manager.status();
    assert_eq!(status["hooks"][0]["dropped"], 2);
    assert_eq!(status["hooks"][0]["pending"], 2);
    assert_eq!(status["hooks"][1]["pending"], 0);
    assert_eq!(status["hooks"][1]["state"]["recent"][0]["result"], "panic");
    manager.cancel();
    wait(|| manager.workers.iter().all(|w| w.thread.is_finished()));
}

fn invoke(code: &str, detail: &str, timeout: Duration) -> ResultCode {
    let cfg = HookConfig {
        command: vec!["/bin/sh".into(), "-c".into(), code.into()],
        kind: HookType::Exec,
        pass_env: vec!["HOME".into()],
        ..config()
    };
    let event = ClusterEvent {
        epoch: "1".into(),
        sequence: 2,
        timestamp_ms: 3,
        node_id: keel_router::NodeId(4),
        incarnation: IncarnationId(5),
        generation: 6,
        operation: None,
        kind: ClusterEventKind::NodeJoined,
        detail: detail.into(),
    };
    let request = HookRequest {
        hook: &cfg.name,
        event: &cfg.event,
        delivery_id: "observe:1:2",
        attempt: 1,
        timeout_secs: 1,
        record: &event,
        node: None,
    };
    exec::invoke(
        &cfg,
        &request,
        &HookContext {
            deadline: Instant::now() + timeout,
            stop: &AtomicBool::new(false),
        },
    )
}

#[test]
fn exec_streams_json_restricts_environment_and_validates_responses() {
    let run = |code| invoke(code, "", Duration::from_secs(3));
    assert_eq!(
        run(
            r#"read -r line && test -n "$HOME" && test -z "$CARGO_TARGET_DIR" &&
        echo "$line" | /bin/grep -q 'observe:1:2' && echo '{"status":"retry"}'"#
        ),
        ResultCode::Retry
    );
    assert_eq!(
        run(r#"read line; echo '{"status":"reject"}'"#),
        ResultCode::Reject
    );
    assert_eq!(run("read line; echo bad"), ResultCode::InvalidResponse);
    assert_eq!(run("read line; exit 3"), ResultCode::ExitFailure);
    assert_eq!(
        run("read line; /usr/bin/head -c 17000 /dev/zero"),
        ResultCode::OutputLimit
    );
    assert_eq!(
        invoke(
            "/bin/cat >/dev/null",
            &"a".repeat(250000),
            Duration::from_secs(3)
        ),
        ResultCode::Success
    );
}

#[test]
fn expired_exec_budget_is_a_timeout_before_spawn() {
    assert_eq!(invoke("exit 0", "", Duration::ZERO), ResultCode::Timeout);
}

#[test]
fn timeout_covers_blocked_stdin_and_kills_descendants() {
    let file = std::env::temp_dir().join(format!("hook-orphan-{}", std::process::id()));
    let code = format!("(sleep 1; touch '{}') & wait", file.display());
    assert_eq!(
        invoke(&code, &"a".repeat(250000), Duration::from_millis(200)),
        ResultCode::Timeout
    );
    thread::sleep(Duration::from_secs(1));
    assert!(!file.exists());
}

#[test]
fn exec_retries_only_transient_failures_and_cancels_on_shutdown() {
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let script = r#"read -r message
        case "$message" in
            *'"attempt":1'*) echo '{"status":"retry"}' ;;
            *) echo '{"status":"reject"}' ;;
        esac"#;
    let test = HookConfig {
        name: "outcomes".into(),
        kind: HookType::Exec,
        max_retries: 3,
        command: vec!["/bin/sh".into(), "-c".into(), script.into()],
        ..config()
    };
    let slow = HookConfig {
        name: "slow".into(),
        kind: HookType::Exec,
        command: vec!["/bin/sleep".into(), "30".into()],
        ..config()
    };
    let manager = HookManager::attach(&mut router, &[test, slow], |_| unreachable!()).unwrap();
    router.on_node_hello(hello(1), None, None).unwrap();
    wait(|| manager.status()["hooks"][0]["state"]["failed"] == 1);
    let status = manager.status();
    let recent = &status["hooks"][0]["state"]["recent"];
    assert_eq!(recent[0]["result"], "retry");
    assert_eq!(recent[1]["result"], "reject");
    assert_eq!(recent[0]["delivery_id"], recent[1]["delivery_id"]);
    assert!(!status.to_string().contains("message"));
    assert!(!status["hooks"][1]["state"]["active"].is_null());
    manager.cancel();
    wait(|| manager.workers.iter().all(|w| w.thread.is_finished()));
    assert_eq!(
        manager.status()["hooks"][1]["state"]["recent"][0]["result"],
        "cancelled"
    );
}

fn local(name: &str, event: LifecycleEvent, mode: HookMode) -> HookConfig {
    HookConfig {
        name: name.into(),
        event: event.name().into(),
        mode,
        labels: Vec::new(),
        ..config()
    }
}

#[test]
fn role_and_mode_contracts_are_checked_before_launch() {
    use LifecycleEvent::*;
    for (event, mode, role, valid) in [
        (ServiceStarting, HookMode::Gate, ServiceRole::Gateway, true),
        (ServiceStopped, HookMode::Gate, ServiceRole::Node, false),
        (Drained, HookMode::Wait, ServiceRole::Node, false),
        (StorageReleased, HookMode::Wait, ServiceRole::Node, true),
        (Ready, HookMode::Async, ServiceRole::Master, false),
        (WorkloadStarting, HookMode::Gate, ServiceRole::Node, true),
    ] {
        assert_eq!(
            validate_role(&[local("check", event, mode)], role).is_ok(),
            valid
        );
    }
    assert!(validate_role(&[config()], ServiceRole::Node).is_err());
}

#[test]
fn gates_reject_before_publication_and_wait_handlers_continue_after_failure() {
    use LifecycleEvent::*;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let hooks = LocalHooks::new(
        ServiceRole::Node,
        &[
            local("first", WorkloadStarting, HookMode::Wait),
            local("reject", WorkloadStarting, HookMode::Gate),
            local("unreachable", WorkloadStarting, HookMode::Gate),
            local("finish", ServiceStopped, HookMode::Wait),
        ],
        Duration::from_secs(1),
        Duration::ZERO,
        Arc::default(),
        |_| {
            let calls = calls.clone();
            Ok(Box::new(
                move |req: &LifecycleRequest<'_>, _: &HookContext<'_>| {
                    calls.lock().push(req.hook.to_owned());
                    if req.hook == "finish" {
                        HookOutcome::Success
                    } else {
                        HookOutcome::Reject
                    }
                },
            ))
        },
    )
    .unwrap();
    assert!(hooks.emit(WorkloadStarting).is_err());
    hooks.finish(Reason::RuntimeFailure, true);
    assert_eq!(*calls.lock(), ["first", "reject", "finish"]);
    assert_eq!(hooks.status()[0]["state"]["failed"], 1);
    assert_eq!(hooks.status()[3]["state"]["succeeded"], 1);
}

#[test]
fn shutdown_filters_require_complete_evidence_and_quarantine_suppresses_release() {
    use LifecycleEvent::*;
    use keel_node::{AgentEvent as E, AgentObserver};
    let mut filtered = local("clean", ServiceStopped, HookMode::Wait);
    filtered.filter = HookFilter {
        role: vec![ServiceRole::Node],
        reason: vec![Reason::Sigterm, Reason::AdminShutdown],
        outcome: vec![Outcome::Graceful],
    };
    for (end, forced, expected) in [
        (E::Expired, false, Outcome::Timeout),
        (E::Shutdown { timed_out: false }, true, Outcome::Forced),
    ] {
        let hooks = LocalHooks::new(
            ServiceRole::Node,
            &[
                filtered.clone(),
                local("released", StorageReleased, HookMode::Wait),
            ],
            Duration::from_secs(1),
            Duration::ZERO,
            Arc::default(),
            |_| {
                Ok(Box::new(|_: &LifecycleRequest<'_>, _: &HookContext<'_>| {
                    HookOutcome::Success
                }))
            },
        )
        .unwrap();
        hooks.starting(4, &AtomicBool::new(false)).unwrap();
        hooks.begin_stop(Reason::Sigterm);
        hooks.event(E::Drained);
        hooks.event(E::Stopping {
            forced,
            quarantined: false,
        });
        hooks.track_storage(
            StorageData {
                path: "/test".into(),
                priority: 0,
                scope: "local",
                file_lifetime: Default::default(),
                owned: false,
                released: false,
            },
            Some(Box::new(|| false)),
        );
        hooks.event(E::Stopped);
        hooks.event(end);
        hooks.finish(Reason::Sigterm, false);
        assert_eq!(hooks.data.lock().outcome, Some(expected));
        assert!(hooks.data.lock().quarantined);
        assert!(hooks.status().iter().all(|v| v["accepted"] == 0));
    }
}

#[test]
fn ordered_exit_shares_a_single_deadline_and_does_not_retry_past_it() {
    let mut slow = local("slow", LifecycleEvent::ServiceStopped, HookMode::Wait);
    slow.kind = HookType::Exec;
    slow.command = vec!["/bin/sleep".into(), "30".into()];
    slow.max_retries = 3;
    let mut later = slow.clone();
    later.name = "later".into();
    let hooks = LocalHooks::new(
        ServiceRole::Router,
        &[slow, later],
        Duration::from_millis(120),
        Duration::ZERO,
        Arc::default(),
        |_| unreachable!(),
    )
    .unwrap();
    let start = Instant::now();
    hooks.finish(Reason::HostShutdown, false);
    assert!(start.elapsed() < Duration::from_secs(2));
    let status = hooks.status();
    assert_eq!(status[0]["state"]["timeouts"], 1);
    assert_eq!(status[0]["state"]["retries"], 0);
    assert_eq!(status[1]["state"]["skipped"], 1);
}

#[test]
fn stale_drain_or_lost_controller_cannot_confirm_a_graceful_exit() {
    use keel_node::{AgentEvent as E, AgentObserver};
    for transition in [E::Disconnected, E::Fenced, E::Resumed] {
        let cfg = local("final", LifecycleEvent::ServiceStopped, HookMode::Wait);
        let hooks = LocalHooks::new(
            ServiceRole::Node,
            &[cfg],
            Duration::from_secs(2),
            Duration::ZERO,
            Arc::default(),
            |_| {
                Ok(Box::new(|_: &LifecycleRequest<'_>, _: &HookContext<'_>| {
                    HookOutcome::Success
                }))
            },
        )
        .unwrap();
        hooks.starting(1, &AtomicBool::new(false)).unwrap();
        hooks.event(E::Drained);
        hooks.event(transition);
        hooks.event(E::Stopped);
        if matches!(transition, E::Resumed) {
            hooks.event(E::Shutdown { timed_out: false })
        }
        hooks.finish(Reason::HostShutdown, false);
        assert_eq!(hooks.data.lock().outcome, Some(Outcome::Interrupted));
    }
}

#[test]
fn node_configuration_rejects_invalid_time_and_storage_ownership() {
    use crate::config::NodeConfig;
    #[derive(Clone, Debug, Default)]
    struct Model;
    impl crate::config::Profile for Model {
        const MODEL_ID: &'static str = "fixture";
        type ModelOptions = crate::config::Empty;
        type ReplicaOptions = crate::config::Empty;
        type Hardware = crate::config::Empty;
    }
    let volume =
        "[[hardware.storage]]\npath='/tmp/data'\nmax_bytes='512MiB'\nfile_lifetime='ephemeral'";
    assert!(NodeConfig::<Model>::from_toml_str(volume).is_ok());
    assert!(NodeConfig::<Model>::from_toml_str(&format!("{volume}\nscope='shared'")).is_err());
    assert!(
        NodeConfig::<Model>::from_toml_str(
            "[node.lifecycle]\nshutdown_timeout_secs=4\nshutdown_hook_reserve_secs=4"
        )
        .is_err()
    );
}

#[test]
fn racing_stop_sources_wait_for_the_same_ordered_callback() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let hooks = LocalHooks::new(
        ServiceRole::Node,
        &[local(
            "stop",
            LifecycleEvent::ServiceStopping,
            HookMode::Wait,
        )],
        Duration::from_secs(1),
        Duration::ZERO,
        Arc::default(),
        |_| {
            let calls = calls.clone();
            let done = done.clone();
            Ok(Box::new(
                move |_: &LifecycleRequest<'_>, _: &HookContext<'_>| {
                    calls.fetch_add(1, Ordering::AcqRel);
                    thread::sleep(Duration::from_millis(30));
                    done.store(true, Ordering::Release);
                    HookOutcome::Success
                },
            ))
        },
    )
    .unwrap();
    thread::scope(|scope| {
        scope.spawn(|| hooks.begin_stop(Reason::Sigterm));
        wait(|| calls.load(Ordering::Acquire) == 1);
        hooks.begin_stop(Reason::AdminShutdown);
        assert!(done.load(Ordering::Acquire));
    });
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(hooks.data.lock().reason, Some(Reason::Sigterm));
}

#[test]
fn interrupted_assignment_cancels_a_running_gate() {
    use keel_node::AgentObserver;
    let mut cfg = local("gate", LifecycleEvent::WorkloadStarting, HookMode::Gate);
    cfg.kind = HookType::Exec;
    cfg.command = vec!["/bin/sleep".into(), "30".into()];
    let hooks = LocalHooks::new(
        ServiceRole::Node,
        &[cfg],
        Duration::from_secs(1),
        Duration::ZERO,
        Arc::default(),
        |_| unreachable!(),
    )
    .unwrap();
    let cancel = AtomicBool::new(false);
    thread::scope(|scope| {
        let gate = scope.spawn(|| hooks.starting(3, &cancel));
        wait(|| !hooks.status()[0]["state"]["active"].is_null());
        cancel.store(true, Ordering::Release);
        assert!(gate.join().unwrap().is_err());
    });
    assert_eq!(
        hooks.status()[0]["state"]["recent"][0]["result"],
        "cancelled"
    );
}
