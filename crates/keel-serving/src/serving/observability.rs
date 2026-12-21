//! Process wiring. Only the master creates storage and collector clients.
use super::*;
use crate::config::MasterObservability;
use keel_history::History;
use keel_observability as obs;

fn effective(mut cfg: obs::Config) -> Result<obs::Config, String> {
    if let Ok(mode) = env::var("KEEL_OBSERVABILITY") {
        match mode.as_str() {
            "off" => cfg.enabled = false,
            "trace" => {
                cfg.enabled = true;
                cfg.sample_ratio = 1.;
                cfg.level = "trace".into();
            }
            "on" => cfg.enabled = true,
            _ => return Err("KEEL_OBSERVABILITY must be on, off or trace".into()),
        }
    }
    cfg.validate()?;
    Ok(cfg)
}

pub(super) struct Master {
    pub history: Option<Arc<History>>,
    // Stop the receiver before draining the recorder.
    _listener: Option<keel_telemetry::Guard>,
    _guard: obs::Guard,
}
pub(super) fn master<D: Deployment>(link: &Link, cfg: &MasterConfig<D>) -> Result<Master, String> {
    let MasterObservability {
        recording,
        history,
        otlp_endpoint,
        ..
    } = &cfg.observability;
    let config = effective(recording.clone())?;
    let backend = if config.enabled {
        D::history_backend(cfg)?
    } else {
        None
    };
    let history = backend
        .map(|b| History::start(b, history.clone()).map(Arc::new))
        .transpose()?;
    let otlp = otlp_endpoint
        .as_ref()
        .filter(|_| config.enabled)
        .map(|url| keel_telemetry::otlp::Exporter::new(url))
        .transpose()?;
    let db = history.clone();
    let exporter = (db.is_some() || otlp.is_some()).then(|| {
        Box::new(move |batch: &[obs::Record]| {
            if let Some(db) = &db {
                db.submit(batch)
            }
            if let Some(otlp) = &otlp {
                otlp.submit(batch)
            }
        }) as obs::Export
    });
    let listener = config
        .enabled
        .then(|| keel_telemetry::master(link))
        .transpose()?;
    let guard = obs::start(config, link.name(), exporter)?;
    obs::Event::new("admin", "deployment.started")
        .audit()
        .text("model", &cfg.model.model_id)
        .text(
            "build_revision",
            option_env!("KEEL_BUILD_REVISION").unwrap_or("unversioned"),
        )
        .emit();
    Ok(Master {
        history,
        _listener: listener,
        _guard: guard,
    })
}

pub(super) fn remote(link: &Link, router: Addr, cfg: obs::Config) -> Result<obs::Guard, String> {
    remote_routed(link, router.into(), cfg)
}

pub(super) fn remote_routed(
    link: &Link,
    route: keel_telemetry::CollectorRoute,
    cfg: obs::Config,
) -> Result<obs::Guard, String> {
    let config = effective(cfg)?;
    if !config.enabled {
        return obs::start(config, link.name(), None);
    }
    let transport = route.forward(link)?;
    obs::forward(
        config,
        link.name(),
        Box::new(move |batch| transport.submit(batch)),
    )
}
pub(super) fn local(name: &str) -> Result<obs::Guard, String> {
    obs::start(effective(Default::default())?, name, None)
}

pub(super) fn console(name: &str) -> Result<obs::Guard, String> {
    obs::console(effective(Default::default())?, name)
}
