use keel_engine_protocol::{
    ConstraintActivation as Activation, ConstraintFallback, ConstraintFormat as Format,
    ControlGateEdge, ExtWriter, ExtensionDirection, ExtensionRegistry, ExtensionScope,
    GenerationCapabilities, StdConstraint, StdControlGate, generation::GenerationOptions,
    std_extension_descriptors,
};

fn constraint() -> StdConstraint {
    StdConstraint {
        format: Format::StructuralTag,
        activation: Activation::Triggered,
        trigger_token_ids: vec![0x102, 7],
        bound_token_id: Some(9),
        payload: "{}".into(),
        fallback: Some(Box::new(ConstraintFallback {
            format: Format::Grammar,
            payload: "λ".into(),
        })),
        digest: [0xab; 16],
    }
}

fn gate() -> StdControlGate {
    StdControlGate {
        initial_state: 1,
        token_ids: vec![0x102, 7],
        state_ban_masks: vec![2, 1, 0],
        transitions: vec![ControlGateEdge {
            from_state: 1,
            token_idx: 1,
            to_state: 2,
        }],
    }
}

#[test]
fn triggered_constraint_wire_and_invalid_records() {
    let c = constraint();
    let mut bytes = vec![5, 2, 4, 2, 9, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0];
    bytes.extend([0xab; 16]);
    bytes.extend([2, 1, 0, 0, 7, 0, 0, 0]);
    bytes.extend_from_slice("{}λ".as_bytes());
    assert_eq!(c.encode().unwrap(), bytes);
    assert_eq!(StdConstraint::decode(&bytes).unwrap(), c);
    for end in 0..bytes.len() {
        assert!(StdConstraint::decode(&bytes[..end]).is_err());
    }
    for (index, value) in [
        (0, 7),
        (0, 6),
        (1, 3),
        (1, 0),
        (2, 0),
        (2, 1),
        (2, 7),
        (2, 6),
        (3, 0),
        (8, 255),
        (12, 255),
        (40, 255),
        (43, 255),
    ] {
        let mut bad = bytes.clone();
        bad[index] = value;
        assert!(
            StdConstraint::decode(&bad).is_err(),
            "byte {index} = {value}"
        );
    }
    bytes.push(0);
    assert!(StdConstraint::decode(&bytes).is_err());
}

#[test]
fn custom_format_admission_checks_descriptor() {
    let mut c = constraint();
    c.format = Format::Custom {
        format_id: 17,
        schema_digest: [3; 32],
        max_bytes: 16,
    };
    c.payload = "opaque".into();
    c.fallback = None;
    let bytes = c.encode().unwrap();
    assert_eq!(&bytes[..4], &[6, 2, 0, 2]);
    assert_eq!(StdConstraint::decode(&bytes).unwrap(), c);
    let options = GenerationOptions {
        constraint: Some(c.clone()),
        ..Default::default()
    };
    let mut caps = GenerationCapabilities {
        supports_penalties: false,
        supports_min_p: false,
        supports_token_filter: false,
        supports_control_gate: true,
        supports_constraints: vec!["grammar".into(), "json_schema".into()],
        max_top_logprobs: 0,
        exact_resume: false,
        rng_algo: String::new(),
    };
    assert!(options.check_capabilities(&caps, 259).is_err());
    caps.supports_constraints = vec![c.format.capability().into_owned()];
    options.check_capabilities(&caps, 259).unwrap();
    assert!(options.check_capabilities(&caps, 258).is_err());
    c.trigger_token_ids.clear();
    c.bound_token_id = None;
    c.activation = Activation::AfterReasoning;
    c.payload = "x".repeat(17);
    assert!(c.encode().is_err());
}

#[test]
fn constraint_limits_and_empty_payloads() {
    let mut c = constraint();
    c.bound_token_id = Some(u32::MAX);
    assert!(c.encode().is_err());
    c.bound_token_id = None;
    c.trigger_token_ids = (0..17).collect();
    assert!(c.encode().is_err());
    c.trigger_token_ids.pop();
    assert_eq!(StdConstraint::decode(&c.encode().unwrap()).unwrap(), c);
    let mut oversized = c.encode().unwrap();
    oversized[3] = 17;
    oversized.splice(32..32, 17u32.to_le_bytes());
    assert!(StdConstraint::decode(&oversized).is_err());
    c.trigger_token_ids.clear();
    assert!(c.encode().is_err());
    c.activation = Activation::Immediate;
    c.bound_token_id = Some(0);
    assert!(c.encode().is_err());
    c.bound_token_id = None;
    c.payload.clear();
    assert!(c.encode().is_err());
    c.format = Format::JsonObject;
    c.fallback.as_mut().unwrap().payload.clear();
    assert!(c.encode().is_err());
    c.fallback.as_mut().unwrap().format = Format::JsonObject;
    let bytes = c.encode().unwrap();
    assert_eq!(&bytes[..8], &[1, 0, 1, 0, 255, 255, 255, 255]);
    assert_eq!(bytes.len(), 32);
    assert_eq!(StdConstraint::decode(&bytes).unwrap(), c);
    c.fallback = None;
    c.format = Format::Regex;
    c.payload = "x".repeat(524288 - 32);
    assert_eq!(c.encode().unwrap().len(), 524288);
    c.payload.push('x');
    assert!(c.encode().is_err());
    let mut raw = vec![0; 32];
    raw[0] = 3;
    raw[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    raw[8..12].copy_from_slice(&(c.payload.len() as u32).to_le_bytes());
    raw.extend_from_slice(c.payload.as_bytes());
    assert!(StdConstraint::decode(&raw).is_err());
}

#[test]
fn payload_syntax_is_owned_by_the_compiler_and_lengths_by_the_wire() {
    for format in [Format::JsonSchema, Format::StructuralTag] {
        let mut c = constraint();
        c.format = format;
        c.payload = "{".into();
        assert_eq!(StdConstraint::decode(&c.encode().unwrap()).unwrap(), c);
        c.fallback = Some(Box::new(ConstraintFallback {
            format,
            payload: String::new(),
        }));
        assert!(c.encode().is_err());
    }
    let mut c = constraint();
    c.format = Format::JsonObject;
    assert!(c.encode().is_err());
    c.payload.clear();
    c.activation = Activation::AfterReasoning;
    c.bound_token_id = None;
    assert!(c.encode().is_err());
    c.trigger_token_ids.clear();
    let mut raw = c.encode().unwrap();
    raw[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert!(StdConstraint::decode(&raw).is_err());
    raw[1] = 2;
    assert!(StdConstraint::decode(&raw).is_err());
}

#[test]
fn gate_wire_and_invalid_records() {
    let g = gate();
    let bytes = [
        1, 3, 2, 1, 0, 0, 0, 0, 2, 1, 0, 0, 7, 0, 0, 0, 2, 1, 0, 0, 1, 1, 2, 0,
    ];
    assert_eq!(g.encode().unwrap(), bytes);
    assert_eq!(StdControlGate::decode(&bytes).unwrap(), g);
    for end in 0..bytes.len() {
        assert!(StdControlGate::decode(&bytes[..end]).is_err());
    }
    for (index, value) in [
        (0, 3),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 1),
        (16, 4),
        (19, 1),
        (20, 3),
        (21, 2),
        (22, 3),
        (23, 1),
    ] {
        let mut bad = bytes;
        bad[index] = value;
        assert!(
            StdControlGate::decode(&bad).is_err(),
            "byte {index} = {value}"
        );
    }
    let mut bad = g.clone();
    bad.token_ids[1] = bad.token_ids[0];
    assert!(bad.encode().is_err());
    bad = g.clone();
    bad.transitions.extend(g.transitions);
    assert!(bad.encode().is_err());
    let mut duplicate = bytes.to_vec();
    duplicate[3] = 2;
    duplicate.extend([1, 1, 0, 0]);
    assert!(StdControlGate::decode(&duplicate).is_err());
    let mut duplicate = bytes;
    duplicate[12..16].copy_from_slice(&0x102u32.to_le_bytes());
    assert!(StdControlGate::decode(&duplicate).is_err());
}

#[test]
fn gate_limits_and_mask_alignment() {
    let mut g = gate();
    g.initial_state = 0;
    g.transitions.clear();
    g.token_ids = (0..8).collect();
    for states in 1..=16 {
        g.state_ban_masks = vec![255; states];
        let bytes = g.encode().unwrap();
        assert_eq!(bytes.len(), 40 + states.next_multiple_of(4));
        assert_eq!(StdControlGate::decode(&bytes).unwrap(), g);
        for pad in 40 + states..bytes.len() {
            let mut bad = bytes.clone();
            bad[pad] = 1;
            assert!(StdControlGate::decode(&bad).is_err());
        }
    }
    g.transitions = (0..64)
        .map(|n| ControlGateEdge {
            from_state: n / 8,
            token_idx: n % 8,
            to_state: 15,
        })
        .collect();
    assert_eq!(StdControlGate::decode(&g.encode().unwrap()).unwrap(), g);
    g.transitions.push(ControlGateEdge {
        from_state: 8,
        token_idx: 0,
        to_state: 0,
    });
    assert!(g.encode().is_err());
    g.transitions.clear();
    g.state_ban_masks.push(0);
    assert!(g.encode().is_err());
    g.state_ban_masks.pop();
    g.token_ids.push(8);
    assert!(g.encode().is_err());
}

#[test]
fn admission_checks_every_format_in_both_positions_and_rechecks_on_replacement() {
    let mut caps = GenerationCapabilities {
        supports_penalties: false,
        supports_min_p: false,
        supports_token_filter: false,
        supports_control_gate: true,
        supports_constraints: vec![],
        max_top_logprobs: 0,
        exact_resume: false,
        rng_algo: String::new(),
    };
    let formats = [
        (Format::JsonObject, "json_object", ""),
        (Format::JsonSchema, "json_schema", "{}"),
        (Format::Regex, "regex", "."),
        (Format::Grammar, "grammar", "root ::= [a-z]"),
        (Format::StructuralTag, "structural_tag", "{}"),
    ];
    for (format, name, payload) in formats {
        for (other, fallback_name, fallback) in formats {
            let mut c = constraint();
            c.format = format;
            c.payload = payload.into();
            c.fallback = Some(Box::new(ConstraintFallback {
                format: other,
                payload: fallback.into(),
            }));
            let options = GenerationOptions {
                constraint: Some(c),
                control_gate: Some(gate()),
                ..Default::default()
            };
            let job = options.encode().unwrap();
            let decoded = GenerationOptions::decode(&job).unwrap();
            caps.supports_constraints = vec![name.into(), fallback_name.into()];
            decoded.check_capabilities(&caps, 259).unwrap();
            caps.supports_control_gate = false;
            assert!(decoded.check_capabilities(&caps, 259).is_err());
            caps.supports_control_gate = true;
            caps.supports_constraints.pop();
            assert_eq!(
                decoded.check_capabilities(&caps, 259).is_ok(),
                format == other
            );
            caps.supports_constraints.clear();
            assert!(decoded.check_capabilities(&caps, 259).is_err());
        }
    }
}

#[test]
fn portable_options_bind_required_records_for_the_selected_session() {
    let opts = GenerationOptions {
        constraint: Some(constraint()),
        control_gate: Some(gate()),
        ..Default::default()
    };
    let decoded = GenerationOptions::decode(&opts.encode().unwrap()).unwrap();
    assert_eq!(decoded, opts);
    let mut descriptors = std_extension_descriptors();
    descriptors.reverse();
    let bindings = ExtensionRegistry::assign(&descriptors).unwrap();
    let registry = ExtensionRegistry::from_bindings(&bindings).unwrap();
    let mut writer = ExtWriter::new(1024);
    decoded
        .write_constraints(&mut writer, &registry, 512)
        .unwrap();
    let scope = ExtensionScope::Generation;
    let direction = ExtensionDirection::NodeToEngine;
    let records = registry
        .validate_container(writer.as_bytes(), scope, direction)
        .unwrap();
    assert_eq!(records.len(), 2);
    for (record, name) in records.iter().zip(["constraint", "control_gate"]) {
        assert!(record.required);
        assert_eq!(
            Some(record.schema_id),
            registry.lookup("std", name, scope, direction)
        );
    }
    assert_eq!(
        StdConstraint::decode(records[0].payload).unwrap(),
        constraint()
    );
    assert_eq!(StdControlGate::decode(records[1].payload).unwrap(), gate());
    let mut bounded = decoded.clone();
    bounded.constraint.as_mut().unwrap().bound_token_id = Some(512);
    assert!(
        bounded
            .write_constraints(&mut ExtWriter::new(1024), &registry, 512)
            .is_err()
    );
    bounded.constraint.as_mut().unwrap().bound_token_id = Some(511);
    bounded
        .write_constraints(&mut ExtWriter::new(1024), &registry, 512)
        .unwrap();
    bounded.constraint.as_mut().unwrap().bound_token_id = None;
    bounded.control_gate = None;
    assert!(
        bounded
            .write_constraints(&mut ExtWriter::new(1024), &registry, 0x102)
            .is_err()
    );
    let mut gate_only = decoded;
    gate_only.constraint = None;
    assert!(
        gate_only
            .write_constraints(&mut ExtWriter::new(1024), &registry, 0x102)
            .is_err()
    );
}

#[test]
fn compiled_constraint_requires_both_capabilities_and_exact_envelope() {
    use keel_engine_protocol::generation::{COMPILED_CONSTRAINT, MAX_PROGRAM_REFERENCE};
    let mut opts = GenerationOptions {
        constraint: Some(constraint()),
        compiled: Some(vec![0x17; MAX_PROGRAM_REFERENCE]),
        ..Default::default()
    };
    let mut caps = GenerationCapabilities {
        supports_penalties: false,
        supports_min_p: false,
        supports_token_filter: false,
        supports_control_gate: false,
        supports_constraints: vec!["structural_tag".into(), "grammar".into()],
        max_top_logprobs: 0,
        exact_resume: false,
        rng_algo: String::new(),
    };
    let encoded = opts.encode().unwrap();
    let job = GenerationOptions::decode(&encoded).unwrap();
    assert_eq!(job, opts);
    assert!(job.check_capabilities(&caps, 259).is_err());
    caps.supports_constraints.push(COMPILED_CONSTRAINT.into());
    job.check_capabilities(&caps, 259).unwrap();
    caps.supports_constraints.remove(1);
    assert!(job.check_capabilities(&caps, 259).is_err());
    for size in [1, 4, 5, 6, 7, MAX_PROGRAM_REFERENCE, encoded.len() - 1] {
        assert!(GenerationOptions::decode(&encoded[..size]).is_err());
    }
    opts.compiled = Some(vec![0; MAX_PROGRAM_REFERENCE + 1]);
    assert!(opts.encode().is_err());
    opts.compiled = Some(Vec::new());
    assert!(opts.encode().is_err());
    opts.compiled = Some(vec![1]);
    opts.constraint = None;
    assert!(opts.encode().is_err());
}
