//! Resolve request budgets and encode portable jobs after prompt tokenization.
use crate::{JobParameters, generation_to_sampling};
pub use keel_constraints::wire::{SerializedConstraint, control_gate, encode_options};
use keel_engine_protocol::{
    ConstraintActivation, StdControlGate, StdMinP, StdTokenFilter, ext::StdConstraintRef,
    generation::GenerationOptions,
};
use keel_protocol::{ApiError, Request};
#[cfg(test)]
use keel_render::{Constraint, ControlGate};
use keel_render::{Generation, Prepared, codec::OutputInit};

fn encode_generation(
    options: &GenerationOptions,
    generation: &Generation,
    activation: ConstraintActivation,
) -> Result<Vec<u8>, String> {
    keel_constraints::wire::encode_declaration(options, generation.constraint.as_ref(), activation)
}

/// The adapter selects the activation for constraints without trigger tokens.
pub fn options(generation: &Generation, activation: ConstraintActivation) -> GenerationOptions {
    standard_options(
        generation.min_p,
        generation.banned_tokens.to_vec(),
        generation
            .constraint
            .as_ref()
            .map(SerializedConstraint::from),
        activation,
        generation.control_gate.as_ref().map(control_gate),
    )
}

/// Move already serialized controls into a portable job without cloning their buffers.
pub fn standard_options(
    min_p: Option<f32>,
    banned_tokens: Vec<u32>,
    constraint: Option<SerializedConstraint>,
    activation: ConstraintActivation,
    control_gate: Option<StdControlGate>,
) -> GenerationOptions {
    GenerationOptions {
        min_p: min_p.map(|min_p| StdMinP { min_p }),
        filter: (!banned_tokens.is_empty()).then(|| StdTokenFilter {
            banned_ids: banned_tokens,
            logit_biases: vec![],
        }),
        constraint: constraint.map(|c| c.into_standard(activation)),
        control_gate,
        compiled: None,
        vendor: vec![],
    }
}

/// Clamp the resolved generation budget to the remaining context window.
/// Rejects only when the prompt itself fills or exceeds `max_context`.
pub fn output_budget(
    requested_max: u32,
    input_tokens: u32,
    max_context: u32,
) -> Result<u32, ApiError> {
    let max_new_tokens = if max_context > 0 {
        if input_tokens >= max_context {
            return Err(ApiError::context_length_exceeded(format!(
                "prompt length ({input_tokens} tokens) exceeds maximum context length ({max_context} tokens)"
            )));
        }
        requested_max.min(max_context - input_tokens)
    } else {
        requested_max
    };

    Ok(max_new_tokens)
}

/// Build a portable job. Apply model-specific constraints and final budget
/// changes before encoding backend fields, which may depend on either one.
pub fn job(
    request: &Request,
    prepared: &Prepared,
    max_new_tokens: u32,
    eos: u32,
    extra_stop_ids: &[u32],
) -> Result<JobParameters, ApiError> {
    job_with_generation(
        request,
        prepared,
        max_new_tokens,
        eos,
        extra_stop_ids,
        ConstraintActivation::Immediate,
        |_| Ok(()),
    )
}

/// Borrow the prepared constraint while allowing the adapter to add vendor controls.
pub fn job_with_generation(
    request: &Request,
    prepared: &Prepared,
    max_new_tokens: u32,
    eos: u32,
    extra_stop_ids: &[u32],
    activation: ConstraintActivation,
    configure: impl FnOnce(&mut GenerationOptions) -> Result<(), String>,
) -> Result<JobParameters, ApiError> {
    let generation = &prepared.generation;
    let mut options = standard_options(
        generation.min_p,
        generation.banned_tokens.to_vec(),
        None,
        activation,
        generation.control_gate.as_ref().map(control_gate),
    );
    let encoded = configure(&mut options).and_then(|()| {
        if options.constraint.is_some() {
            return Err("adapter cannot override the prepared constraint".into());
        }
        encode_generation(&options, generation, activation)
    });
    job_bytes(
        request,
        prepared,
        max_new_tokens,
        eos,
        extra_stop_ids,
        encoded,
    )
}

/// Choose exactly which extensions to submit, including vendor records or
/// an empty set when validation belongs entirely to the output parser.
pub fn job_with_options(
    request: &Request,
    prepared: &Prepared,
    max_new_tokens: u32,
    eos: u32,
    extra_stop_ids: &[u32],
    options: &GenerationOptions,
) -> Result<JobParameters, ApiError> {
    let encoded = encode_options(
        options,
        options.constraint.as_ref().map(StdConstraintRef::from),
    );
    job_bytes(
        request,
        prepared,
        max_new_tokens,
        eos,
        extra_stop_ids,
        encoded,
    )
}

fn job_bytes(
    request: &Request,
    prepared: &Prepared,
    max_new_tokens: u32,
    eos: u32,
    extra_stop_ids: &[u32],
    encoded: Result<Vec<u8>, String>,
) -> Result<JobParameters, ApiError> {
    let output_init = OutputInit::from_prepared(request, &prepared.output)
        .to_bytes()
        .map_err(|e| ApiError::internal("output_init_encode", e))?;
    let sampling = generation_to_sampling(&prepared.generation, eos, extra_stop_ids);
    Ok(JobParameters {
        max_new_tokens,
        sampling,
        output_init,
        engine_extra: encoded.map_err(|e| ApiError::internal("engine_extra_encode", e))?,
        policy_meta: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_render::{OutputSpec, generation::Sampling};

    #[test]
    fn context_budget_clamps_to_remaining_window_and_rejects_full_prompts() {
        let limit = 1 << 20;
        assert_eq!(output_budget(u32::MAX, limit - 1, limit).unwrap(), 1);
        assert_eq!(
            output_budget(1, limit, limit).unwrap_err().http_status(),
            400
        );
        assert_eq!(
            output_budget(1, limit + 10, limit)
                .unwrap_err()
                .http_status(),
            400
        );
        assert_eq!(output_budget(256, limit - 256, limit).unwrap(), 256);
        assert_eq!(output_budget(384_000, 665_799, limit).unwrap(), 382_777);
        assert_eq!(output_budget(384_000, 100_000, limit).unwrap(), 384_000);
        assert_eq!(output_budget(384_000, 665_799, 0).unwrap(), 384_000);
    }

    #[test]
    fn serialized_constraints_keep_payload_trigger_and_fallback() {
        for value in [
            Constraint::JsonObject,
            Constraint::JsonSchema(serde_json::from_str(r#"{"type":"object"}"#).unwrap()),
            Constraint::Regex("[a-z]+".into()),
            Constraint::Custom {
                format_id: 12,
                schema_digest: [1; 32],
                max_bytes: 256,
                payload: "example".into(),
                fallback_grammar: Some("root ::= [a-z]".into()),
                trigger_token_ids: vec![8, 3],
                bound_token_id: Some(9),
                digest: [7; 16],
            },
            Constraint::Grammar {
                grammar: "root ::= \"ok\"".into(),
                trigger_token_ids: vec![8, 3],
                bound_token_id: Some(9),
                fallback_grammar: Some("root ::= [a-z]+".into()),
                digest: [7; 16],
            },
            Constraint::StructuralTag {
                schema_json: "{}".into(),
                trigger_token_ids: vec![],
                bound_token_id: None,
                fallback_grammar: Some("root ::= [0-9]+".into()),
                digest: [2; 16],
            },
        ] {
            let serialized = SerializedConstraint::from(&value);
            let bytes = serde_json::to_vec(&serialized).unwrap();
            let restored: SerializedConstraint = serde_json::from_slice(&bytes).unwrap();
            let standard = restored.into_standard(ConstraintActivation::AfterReasoning);
            if matches!(
                value,
                Constraint::Grammar { .. } | Constraint::Custom { .. }
            ) {
                assert_eq!(standard.activation, ConstraintActivation::Triggered);
                assert_eq!(standard.digest, [7; 16]);
            } else {
                assert_eq!(standard.activation, ConstraintActivation::AfterReasoning);
            }
            let mut generation = Sampling::default().resolve(&Request::default()).unwrap();
            generation.constraint = Some(value.clone());
            let options = GenerationOptions::default();
            let activation = ConstraintActivation::AfterReasoning;
            let bytes = encode_generation(&options, &generation, activation).unwrap();
            assert_eq!(
                bytes,
                encode_options(&options, Some(serialized.as_standard_ref(activation))).unwrap()
            );
            assert_eq!(
                bytes,
                GenerationOptions {
                    constraint: Some(standard.clone()),
                    ..options
                }
                .encode()
                .unwrap()
            );
            let decoded = SerializedConstraint::try_from(standard).unwrap();
            assert_eq!(Constraint::try_from(&decoded).unwrap(), value);
        }
    }

    #[test]
    fn digest_frames_trigger_and_fallback_and_preserves_supplied_keys() {
        let build = |trigger, fallback: &str| {
            SerializedConstraint::Grammar {
                grammar: "root ::= \"ok\"".into(),
                trigger_token_ids: vec![trigger],
                bound_token_id: Some(7),
                fallback_grammar: Some(fallback.into()),
                digest: [0; 16],
            }
            .into_standard(ConstraintActivation::Immediate)
        };
        let c = build(1, "a");
        assert_ne!(c.digest, [0; 16]);
        assert_eq!(c.digest, build(1, "a").digest);
        assert_ne!(c.digest, build(2, "a").digest);
        assert_ne!(c.digest, build(1, "b").digest);
    }

    #[test]
    fn standard_controls_and_adapter_extensions_round_trip_independently() {
        let request = Request::default();
        let mut generation = Sampling::default().resolve(&request).unwrap();
        generation.min_p = Some(0.1);
        generation.banned_tokens = vec![3, 7].into();
        generation.constraint = Some(Constraint::JsonObject);
        generation.control_gate = Some(ControlGate {
            initial_state: 0,
            token_ids: vec![13, 14],
            state_ban_masks: vec![1, 2],
            transitions: vec![(0, 1, 1)],
        });
        let prepared = Prepared {
            generation,
            output: OutputSpec::default(),
            prompt: Default::default(),
        };
        let base = job(&request, &prepared, 16, 2, &[]).unwrap();
        let controls = GenerationOptions::decode(&base.engine_extra).unwrap();
        assert_eq!(controls.min_p.unwrap().min_p, 0.1);
        assert_eq!(controls.filter.unwrap().banned_ids, [3, 7]);
        let gate = controls.control_gate.unwrap();
        assert_eq!(gate.token_ids, [13, 14]);
        assert_eq!(gate.state_ban_masks, [1, 2]);
        assert_eq!(
            gate.transitions,
            [keel_engine_protocol::ControlGateEdge {
                from_state: 0,
                token_idx: 1,
                to_state: 1
            }]
        );
        assert_eq!(
            controls.constraint.unwrap().activation,
            ConstraintActivation::Immediate
        );
        assert!(controls.vendor.is_empty());
        let mut extra = options(&prepared.generation, ConstraintActivation::AfterReasoning);
        extra
            .vendor
            .push(("example".into(), "hint".into(), "schema".into(), vec![5]));
        let extended = job_with_options(&request, &prepared, 16, 2, &[], &extra).unwrap();
        assert_eq!(
            GenerationOptions::decode(&extended.engine_extra).unwrap(),
            extra
        );
        assert_eq!(extended.output_init, base.output_init);
    }
}
