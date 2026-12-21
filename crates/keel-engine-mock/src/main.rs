use std::path::PathBuf;
use std::process::ExitCode;

use keel_engine_mock::{
    DistributedConfig, MockConfig, run_distributed_slave, run_member, run_slave_conn,
    run_slave_listener,
};
use keel_engine_protocol::{KvLayout, SlaveConn};

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut uds_path: Option<PathBuf> = None;
    let mut cfg = MockConfig::default();
    let mut member: Option<DistributedConfig> = None;
    let mut layer_major = false;
    let mut available_kv_bytes: Option<u64> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--member-json" => {
                let Some(value) = args.next() else {
                    eprintln!("missing distributed member configuration");
                    return ExitCode::FAILURE;
                };
                match serde_json::from_str(&value) {
                    Ok(parsed) if member.is_none() => member = Some(parsed),
                    _ => {
                        eprintln!("invalid or repeated --member-json");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--uds" => {
                let Some(p) = args.next() else {
                    eprintln!("missing path after --uds");
                    return ExitCode::FAILURE;
                };
                uds_path = Some(PathBuf::from(p));
            }
            "--config-json" => {
                let Some(j) = args.next() else {
                    eprintln!("missing json after --config-json");
                    return ExitCode::FAILURE;
                };
                match serde_json::from_str(&j) {
                    Ok(parsed) => cfg = parsed,
                    Err(e) => {
                        eprintln!("invalid --config-json: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--layer-major" => {
                layer_major = true;
            }
            "--available-kv-bytes" => {
                let Some(raw) = args.next() else {
                    eprintln!("missing bytes after --available-kv-bytes");
                    return ExitCode::FAILURE;
                };
                match raw.parse::<u64>() {
                    Ok(bytes) => available_kv_bytes = Some(bytes),
                    Err(e) => {
                        eprintln!("invalid --available-kv-bytes: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    if layer_major {
        cfg.layout = KvLayout::LayerMajor;
        if cfg.available_kv_bytes.is_none() && available_kv_bytes.is_none() {
            cfg.available_kv_bytes = Some(cfg.slot_bytes.saturating_mul(64));
        }
    }
    if let Some(bytes) = available_kv_bytes {
        cfg.available_kv_bytes = Some(bytes);
    }

    let result = if let Some(group) = member {
        if uds_path.is_some() {
            eprintln!("--member-json and --uds cannot be combined");
            return ExitCode::FAILURE;
        }
        if group.member == 0 {
            SlaveConn::from_env().and_then(|conn| run_distributed_slave(cfg, conn, group))
        } else {
            run_member(group)
        }
    } else if let Some(path) = uds_path {
        run_slave_listener(cfg, path)
    } else {
        SlaveConn::from_env().and_then(|conn| run_slave_conn(cfg, conn))
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("keel-engine-mock error: {e}");
            ExitCode::FAILURE
        }
    }
}
