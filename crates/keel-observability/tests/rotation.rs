use keel_observability::{self as obs, Config, Event, Record};
use std::fs;
use std::os::unix::fs::PermissionsExt;

#[test]
fn rotation_keeps_complete_private_json_records() {
    let dir = std::env::temp_dir().join(format!("keel-log-{:032x}", obs::new_id()));
    let guard = obs::start(
        Config {
            stderr: false,
            directory: Some(dir.clone()),
            file_size_mb: 1,
            max_files: 2,
            ..Config::default()
        },
        "test",
        None,
    )
    .unwrap();
    let text = "主".repeat(50);
    for i in 0..2800 {
        Event::new("test", "storage.test")
            .num("number", i)
            .text("a", &text)
            .text("b", &text)
            .text("c", &text)
            .text("d", &text)
            .text("e", &text)
            .text("f", &text)
            .emit();
        if i % 100 == 0 {
            guard.flush()
        }
    }
    drop(guard);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
    for n in 0..=1 {
        let p = dir.join(format!("keel-test.{n}.log"));
        let metadata = fs::metadata(&p).unwrap();
        assert!(metadata.len() <= 1024 * 1024);
        assert_eq!(metadata.permissions().mode() & 0o077, 0);
        for line in fs::read_to_string(&p).unwrap().lines() {
            let r: Record = serde_json::from_str(line).unwrap();
            if r.event == "storage.test" {
                assert_eq!(r.fields["a"].as_str().unwrap().len(), 126);
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
