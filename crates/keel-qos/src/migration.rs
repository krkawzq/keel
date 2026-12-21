//! Component payloads in the scheduling section. The host owns the common
//! reference, transaction boundaries, frame budgets and model binding.

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::time::{Duration, Instant};

pub(crate) fn check_plugins(
    planning: &crate::PlanningPolicy,
    cost: &Option<crate::cost::SharedCostModel>,
) -> Result<(), String> {
    if planning.capacity.is_some() || planning.rebalance.is_some() || cost.is_some() {
        return Err("custom QoS planning or cost model lacks a migration adapter".into());
    }
    Ok(())
}

// Configurations have optional named fields. Compare a complete local encoding
// before decoding state. Never deserialize or override the target configuration.
pub(crate) fn encode(
    kind: &str,
    config: impl Serialize,
    state: impl Serialize,
) -> Result<Vec<u8>, String> {
    let binding = serde_json::to_vec(&config).map_err(|e| e.to_string())?;
    postcard::to_stdvec(&(kind, binding, state)).map_err(|e| e.to_string())
}

pub(crate) fn decode<T: DeserializeOwned + Serialize>(
    kind: &str,
    config: impl Serialize,
    data: &[u8],
) -> Result<T, String> {
    let expected = serde_json::to_vec(&config).map_err(|e| e.to_string())?;
    let ((schema, binding), bytes) =
        postcard::take_from_bytes::<(&str, &[u8])>(data).map_err(|e| e.to_string())?;
    if schema != kind || binding != expected {
        return Err("QoS policy schema or configuration mismatch".into());
    }
    let (state, rest) = postcard::take_from_bytes::<T>(bytes).map_err(|e| e.to_string())?;
    // Reject non-canonical lengths, duplicate map keys and reordered maps.
    if !rest.is_empty()
        || postcard::to_stdvec(&(kind, expected, &state)).map_err(|e| e.to_string())? != data
    {
        return Err("non-canonical QoS state".into());
    }
    Ok(state)
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Offset(i128);

impl Offset {
    pub(crate) fn at(t: Instant, reference: Instant) -> Self {
        if t >= reference {
            Self(t.duration_since(reference).as_nanos() as i128)
        } else {
            Self(-(reference.duration_since(t).as_nanos() as i128))
        }
    }

    pub(crate) fn resolve(self, reference: Instant) -> Result<Instant, String> {
        let ns = self.0.unsigned_abs();
        let delta = Duration::new(
            (ns / 1_000_000_000)
                .try_into()
                .map_err(|_| "invalid QoS duration")?,
            (ns % 1_000_000_000) as u32,
        );
        if self.0 < 0 {
            reference.checked_sub(delta)
        } else {
            reference.checked_add(delta)
        }
        .ok_or_else(|| "QoS clock out of range".into())
    }
}
