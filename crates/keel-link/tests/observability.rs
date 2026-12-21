mod common;

use common::*;
use keel_observability as obs;

#[test]
fn two_sessions_report_one_rpc_and_disconnect_without_recounting() {
    let service = obs::start(
        obs::Config {
            stderr: false,
            ..Default::default()
        },
        "host",
        None,
    )
    .unwrap();
    let mut pair = Pair::new(Mode::Unix);
    let links = [&pair.a, &pair.b];
    let call = pair
        .caller
        .call(pair.to_b, &RPC, 15, call_opts(None))
        .unwrap();
    let (value, response) = request(&links, &mut pair.server).take(&RPC).unwrap();
    response.reply(value).unwrap();
    assert_eq!(
        reply(&links, &mut pair.caller, call)
            .unwrap()
            .take(&RPC)
            .unwrap(),
        15
    );
    obs::sources::collect();
    obs::sources::collect();
    let metric = |name: &str, expected: u64| {
        let all = obs::metrics();
        let line = format!("keel_{name}{{source=\"host\"}} {expected}");
        assert!(all.lines().any(|s| s == line), "missing {line} in {all}");
    };
    metric("link_sessions", 2);
    metric("link_session_connects_total", 2);
    metric("link_round_trips_total", 1);
    pair.a.close_session(pair.to_b.peer);
    obs::sources::collect();
    metric("link_sessions", 1);
    metric("link_session_disconnects_total", 1);
    service.flush();
    let page = obs::query(obs::Query {
        event: "link.session.disconnected".into(),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(page.records.len(), 1);
    let fields = &page.records[0].fields;
    assert_eq!(fields["reason"], "local");
    assert_eq!(fields["rx_pending_bytes"], 0);
    assert_eq!(fields["normal_queued"], 0);
    assert_eq!(fields["urgent_queued"], 0);
    assert_eq!(fields["delivery_paused"], false);
    assert_eq!(fields["assembly_waiting"], false);
    drop(pair);
    obs::sources::collect();
    metric("link_sessions", 0);
    metric("link_round_trips_total", 1);

    let mut pair = Pair::with_config(Mode::Unix, |_, b| b.limits.urgent_limit = 64);
    let links = [&pair.a, &pair.b];
    let _call = pair
        .caller
        .call(pair.to_b, &RPC, 1, call_opts(None))
        .unwrap();
    let (_, responder) = request(&links, &mut pair.server).take(&RPC).unwrap();
    pair.server
        .send(
            pair.to_a,
            &BLOB,
            vec![0; 2 << 20],
            keel_link::SendOpts {
                prio: keel_link::Prio::Urgent,
                ..send_opts()
            },
        )
        .unwrap();
    assert!(matches!(responder.reply(2), Err(keel_link::Error::Full)));
    // A direct receive probe may precede the dirty writer scan.
    drive_until(&[&pair.b], "rejected reply disconnect", || {
        pair.b.session(pair.to_a.peer).is_none().then_some(())
    });
    service.flush();
    let page = obs::query(obs::Query {
        event: "link.session.disconnected".into(),
        ..Default::default()
    })
    .unwrap();
    let failed = page
        .records
        .iter()
        .find(|record| record.fields["reason"] == "io")
        .unwrap();
    assert_eq!(failed.fields["errno"], libc::ENOBUFS);
    assert_eq!(failed.fields["rejected_frame_kind"], 3);
    assert!(failed.fields["urgent_queued"].as_u64().unwrap() > 64);
}
