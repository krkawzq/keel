mod common;

use common::*;
use keel_observability as obs;
use keel_transport::*;

#[test]
fn copy_failure_publishes_ticket_and_class_without_an_error_payload() {
    let service = obs::start(
        obs::Config {
            stderr: false,
            ..Default::default()
        },
        "host",
        None,
    )
    .unwrap();
    let fabric = fabric("observe");
    let src = fabric.alloc_host(4096, HostOpts::default()).unwrap();
    let dst = fabric.alloc_host(4096, HostOpts::default()).unwrap();
    let batch = single(Loc::span(&src, 0, 8), Loc::span(&dst, 4096, 8));
    let result = fabric.submit(batch, SubmitOpts::default()).wait();
    assert_eq!(result.status, Status::Failed);
    service.flush();
    let page = obs::query(obs::Query {
        view: obs::View::Incidents,
        event: "transport.batch_failed".into(),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(page.records.len(), 1);
    let fields = &page.records[0].fields;
    assert_eq!(fields["error_code"], "invalid");
    assert_eq!(fields["ticket"], result.id);
    assert_eq!(fields["failures"], 1);
    assert!(!fields.contains_key("message"));
    obs::sources::collect();
    let metrics = obs::metrics();
    assert!(
        metrics
            .lines()
            .any(|v| v == "keel_transport_batches_failed_total{source=\"host\"} 1"),
        "{metrics}"
    );
}
