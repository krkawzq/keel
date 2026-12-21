//! Build an immutable renderer from a deployment's live generation settings.
use keel_media::MediaItem;
use keel_preprocess::PrepareRequest;
use keel_protocol::Request;
use keel_render::{Prepared, RenderError};
use std::sync::Arc;

/// Validation also runs on a master without a local model. Checkpoint-specific
/// values are bound only when constructing a renderer on a worker.
pub fn prepare<M, P>(
    model: Option<Arc<M>>,
    settings: serde_json::Value,
    validate: impl FnOnce(&P) -> Result<(), String>,
    render: impl Fn(&M, &P, &Request, &[MediaItem]) -> Result<Prepared, RenderError>
    + Send
    + Sync
    + 'static,
) -> Result<Option<Arc<PrepareRequest>>, String>
where
    M: Send + Sync + 'static,
    P: serde::de::DeserializeOwned + Send + Sync + 'static,
{
    prepare_with(model, settings, validate, |_, policy| Ok(policy), render)
}

/// Bind immutable checkpoint data once per worker revision, after validation.
/// The compiled policy need not be serializable or have the input schema.
pub fn prepare_with<M, P, Bound>(
    model: Option<Arc<M>>,
    settings: serde_json::Value,
    validate: impl FnOnce(&P) -> Result<(), String>,
    bind: impl FnOnce(&M, P) -> Result<Bound, String>,
    render: impl Fn(&M, &Bound, &Request, &[MediaItem]) -> Result<Prepared, RenderError>
    + Send
    + Sync
    + 'static,
) -> Result<Option<Arc<PrepareRequest>>, String>
where
    M: Send + Sync + 'static,
    P: serde::de::DeserializeOwned,
    Bound: Send + Sync + 'static,
{
    let policy: P = serde_json::from_value(settings).map_err(|e| e.to_string())?;
    validate(&policy)?;
    let Some(model) = model else { return Ok(None) };
    let policy = bind(&model, policy)?;
    Ok(Some(Arc::new(move |request, media| {
        render(&model, &policy, request, media)
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_render::{OutputSpec, generation::Sampling};

    #[test]
    fn validation_is_shared_and_worker_binding_preserves_local_limits() {
        let build = |model: Option<Arc<u32>>, limit: u32| {
            prepare_with(
                model,
                serde_json::json!(limit),
                |limit: &u32| {
                    if *limit == 0 {
                        Err("zero limit".into())
                    } else {
                        Ok(())
                    }
                },
                |model, limit| {
                    Ok(Sampling {
                        max_tokens: limit.min(*model),
                        ..Default::default()
                    })
                },
                |_, policy, req, _| {
                    Ok(Prepared {
                        prompt: Default::default(),
                        output: OutputSpec::default(),
                        generation: policy.clone().resolve(req)?,
                    })
                },
            )
        };
        assert!(build(None, 0).is_err());
        assert!(build(None, 12).unwrap().is_none());
        let prepare = build(Some(Arc::new(5)), 12).unwrap().unwrap();
        assert_eq!(
            prepare(&Request::default(), &[])
                .unwrap()
                .generation
                .max_tokens,
            5
        );
    }
}
