//! Transport bindings for node services and the Router control link.
use keel_link::{Addr, DialSpec, EpId, Link, LinkAddr, Retry};
use keel_transport::{ControlConfig, Fabric, FabricConfig, FabricLimits, RdmaConfig};
use std::{net::SocketAddr, path::PathBuf, str::FromStr, sync::Arc, time::Duration};

/// Background cache write-back may hold this share of the node fabric's
/// in-flight budget. The rest is kept for prefix loads, handoffs and peers'
/// demand copies, which fail immediately when admission is exhausted.
const NODE_BACKGROUND_PERCENT: u8 = 75;

pub fn dial_router(link: &Link, router_peer: &str, router_ep: &str) -> Result<Addr, String> {
    let (peer_name, addr_str) = match router_peer.split_once('@') {
        Some((name, addr)) if !name.is_empty() => (name.to_owned(), addr),
        _ => ("router".to_owned(), router_peer),
    };
    let addr = LinkAddr::from_str(addr_str)
        .map_err(|e| format!("invalid --router-peer '{router_peer}': {e}"))?;
    let peer = link
        .dial(DialSpec {
            name: peer_name,
            addr,
            retry: Retry::Backoff {
                initial: Duration::from_millis(50),
                max: Duration::from_secs(2),
                attempts: None,
            },
        })
        .map_err(|e| format!("failed to dial router '{router_peer}': {e}"))?;
    Ok(Addr {
        peer,
        ep: EpId::of(router_ep),
    })
}

pub fn build_fabric(
    cpus: Option<Vec<usize>>,
    default_name: &str,
    transport_addr: Option<&str>,
    enable_rdma: bool,
    rdma_nics: &[String],
    gpu_direct_rdma: bool,
) -> Result<(Arc<Fabric>, String), String> {
    let mut advertised = transport_addr
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("loopback:{default_name}"));
    let mut fcfg = FabricConfig::default();
    fcfg.threads.cpus = cpus;
    let mut is_tcp_transport = false;
    if let Some(name) = advertised.strip_prefix("loopback:") {
        fcfg.name = name.to_owned();
    } else if let Some(tcp) = advertised.strip_prefix("tcp:") {
        let sock = tcp
            .parse::<SocketAddr>()
            .map_err(|e| format!("invalid tcp --transport-addr '{advertised}': {e}"))?;
        fcfg.name = default_name.to_owned();
        fcfg.control = Some(ControlConfig {
            listen: Some(sock),
            unix: None,
            timeout: Duration::from_secs(10),
        });
        is_tcp_transport = true;
    } else if let Some(path) = advertised.strip_prefix("unix:") {
        fcfg.name = default_name.to_owned();
        fcfg.control = Some(ControlConfig {
            listen: None,
            unix: Some(PathBuf::from(path)),
            timeout: Duration::from_secs(10),
        });
    } else if let Ok(sock) = advertised.parse::<SocketAddr>() {
        fcfg.name = default_name.to_owned();
        fcfg.control = Some(ControlConfig {
            listen: Some(sock),
            unix: None,
            timeout: Duration::from_secs(10),
        });
        is_tcp_transport = true;
    } else {
        fcfg.name = default_name.to_owned();
    }

    let wants_rdma = enable_rdma || !rdma_nics.is_empty();
    if gpu_direct_rdma && !wants_rdma {
        return Err("gpu_direct_rdma requires enable_rdma or rdma_nics".into());
    }
    if wants_rdma {
        if fcfg.control.is_none() {
            return Err(format!(
                "RDMA requires a TCP or Unix transport_addr, got '{advertised}'"
            ));
        }
        fcfg.rdma = Some(RdmaConfig {
            nics: rdma_nics.to_vec(),
            gpudirect: gpu_direct_rdma,
            ..RdmaConfig::default()
        });
    }

    let limits = FabricLimits {
        background_percent: NODE_BACKGROUND_PERCENT,
        ..FabricLimits::default()
    };
    let fabric =
        Fabric::with_limits(fcfg, limits).map_err(|e| format!("failed to create Fabric: {e}"))?;
    let caps = fabric.capabilities();
    if is_tcp_transport && let Some(bound_ctrl) = caps.control {
        // PeerAddr::FromStr expects bare `<ip>:<port>` for TCP control peers.
        advertised = bound_ctrl.to_string();
    }
    if wants_rdma {
        let rdma = caps.rdma.as_ref().ok_or_else(|| {
            format!(
                "Fabric '{}' requires RDMA: {}",
                fabric.name(),
                caps.unavailable.join("; ")
            )
        })?;
        if gpu_direct_rdma && !rdma.gpudirect_rdma {
            return Err(format!(
                "Fabric '{}' requires GPUDirect RDMA (visible GPUs={}, mechanism={:?}, unavailable={:?})",
                fabric.name(),
                caps.cuda.as_ref().map_or(0, |c| c.gpus.len()),
                rdma.gpudirect,
                caps.unavailable
            ));
        }
        let rails: Vec<_> = rdma.nics.iter().map(|nic| nic.name.as_str()).collect();
        eprintln!(
            "keel-node: Fabric '{}' loaded RDMA ({}, rails={}, gpudirect_rdma={}, nics={rails:?})",
            fabric.name(),
            rdma.provider,
            rails.len(),
            rdma.gpudirect_rdma
        );
    }
    Ok((fabric, advertised))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpudirect_requires_rdma() {
        let err = build_fabric(None, "missing-rdma", Some("127.0.0.1:0"), false, &[], true)
            .err()
            .unwrap();
        assert!(err.contains("requires enable_rdma"));
    }

    #[test]
    fn rdma_requires_a_control_endpoint() {
        for (enabled, nics) in [(true, vec![]), (false, vec!["auto".to_owned()])] {
            let err = build_fabric(None, "local", None, enabled, &nics, false)
                .err()
                .unwrap();
            assert!(err.contains("transport_addr"));
        }
    }

    #[test]
    fn requesting_rdma_without_a_usable_rail_fails_startup() {
        // A port suffix without a device name expands to an empty rail list.
        let err = build_fabric(
            None,
            "empty-rail",
            Some("127.0.0.1:0"),
            false,
            &[":1".into()],
            false,
        )
        .err()
        .unwrap();
        assert!(err.contains("requires RDMA"), "{err}");
    }
}
