use keel_protocol::{Request, SaltConfig, SaltIds, SaltSource};
use twox_hash::XxHash3_128;

#[test]
fn default_uses_cache_salt_only_for_physical_partitioning() {
    let mut request = Request {
        user: Some("user1".into()),
        ..Request::default()
    };
    let config = SaltConfig::default();
    assert_eq!(config.derive(&request, &[]), SaltIds::default());

    request.cache_salt = Some("tenant".into());
    let bytes = b"keel:request-salt:physical:v1\0\x00\x01\x06\0\0\0\0\0\0\0tenant";
    assert_eq!(
        config.derive(&request, &[]),
        SaltIds {
            physical: Some(XxHash3_128::oneshot(bytes).to_le_bytes()),
            billing: None,
        }
    );
}

#[test]
fn encodes_all_sources_and_separates_physical_and_billing_domains() {
    let request: Request = serde_json::from_str(
        r#"{
            "cache_salt": "cache", "user": "user1", "safety_identifier": "safe",
            "prompt_cache_key": "prompt",
            "metadata": {"team": "R&D 🔬", "shape": {"z": 1.00e+1, "a": null}, "none": null}
        }"#,
    )
    .unwrap();
    let sources = vec![
        SaltSource::CacheSalt,
        SaltSource::User,
        SaltSource::SafetyIdentifier,
        SaltSource::PromptCacheKey,
        SaltSource::Metadata("team".into()),
        SaltSource::Metadata("shape".into()),
        SaltSource::Metadata("none".into()),
        SaltSource::Extra("team".into()),
    ];
    let config = SaltConfig {
        physical: sources.clone(),
        billing: sources,
    };
    let extra: &[(&str, &[u8])] = &[("team", b"\xff\0"), ("team", b"ignored")];
    let encoded_sources = [
        b"\x00\x01\x05\0\0\0\0\0\0\0cache".as_slice(),
        b"\x01\x01\x05\0\0\0\0\0\0\0user1",
        b"\x02\x01\x04\0\0\0\0\0\0\0safe",
        b"\x03\x01\x06\0\0\0\0\0\0\0prompt",
        b"\x04\x04\0\0\0\0\0\0\0team\x01\x08\0\0\0\0\0\0\0",
        "R&D 🔬".as_bytes(),
        b"\x04\x05\0\0\0\0\0\0\0shape\x01\x16\0\0\0\0\0\0\0",
        br#"{"z":1.00e+1,"a":null}"#,
        b"\x04\x04\0\0\0\0\0\0\0none\x01\x04\0\0\0\0\0\0\0null",
        b"\x05\x04\0\0\0\0\0\0\0team\x01\x02\0\0\0\0\0\0\0\xff\0",
    ]
    .concat();
    let hash = |domain: &[u8]| XxHash3_128::oneshot(&[domain, &encoded_sources].concat());
    let physical = hash(b"keel:request-salt:physical:v1\0");
    let billing = hash(b"keel:request-salt:billing:v1\0");
    assert_eq!(
        config.derive(&request, extra),
        SaltIds {
            physical: Some(physical.to_le_bytes()),
            billing: Some(billing),
        }
    );
    assert_ne!(physical, billing);
}

#[test]
fn retains_missing_source_positions_and_distinguishes_empty_values() {
    let mut config = SaltConfig {
        physical: vec![SaltSource::User],
        billing: vec![SaltSource::User, SaltSource::Extra("account".into())],
    };
    let mut request = Request::default();
    assert_eq!(config.derive(&request, &[]), SaltIds::default());

    request.user = Some("user1".into());
    let missing = config.derive(&request, &[]);
    assert!(missing.physical.is_some());
    let bytes = b"keel:request-salt:billing:v1\0\x01\x01\x05\0\0\0\0\0\0\0user1\x05\x07\0\0\0\0\0\0\0account\x00\0\0\0\0\0\0\0\0";
    assert_eq!(missing.billing, Some(XxHash3_128::oneshot(bytes)));

    let empty = config.derive(&request, &[("account", b"")]);
    assert!(empty.billing.is_some());
    assert_ne!(missing.billing, empty.billing);

    config.billing.reverse();
    assert_ne!(config.derive(&request, &[]).billing, missing.billing);
    config.billing.clear();
    assert_eq!(config.derive(&request, &[("account", b"")]).billing, None);
}
