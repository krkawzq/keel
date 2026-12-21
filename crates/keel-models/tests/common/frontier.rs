use keel_engine_protocol::{
    ExtensionCardinality, ExtensionDescriptor, ExtensionDirection, ExtensionScope, sha256_hex,
};
use keel_models::deepseek_v41::wire::deepseek_v41_frontier_restore_descriptor;

pub fn descriptors(with_frontier_restore: bool) -> Vec<ExtensionDescriptor> {
    let mut descs = vec![
        ExtensionDescriptor {
            namespace: "vendor.deepseek_v41".into(),
            name: "prefill".into(),
            schema_digest: sha256_hex(
                b"vendor.deepseek_v41.prefill:member:<IIQQ:presence,reserved,late_from,seed_from",
            ),
            scope: ExtensionScope::Member,
            direction: ExtensionDirection::NodeToEngine,
            cardinality: ExtensionCardinality::Singleton,
            required: true,
            max_bytes: 24,
            control_mutating: false,
            control_fd_arity: (0, 0),
        },
        ExtensionDescriptor {
            namespace: "vendor.deepseek_v41".into(),
            name: "engram_lookback".into(),
            schema_digest: sha256_hex(
                b"vendor.deepseek_v41.engram_lookback:restore:<QI3I:end,count,ids",
            ),
            scope: ExtensionScope::Restore,
            direction: ExtensionDirection::NodeToEngine,
            cardinality: ExtensionCardinality::Singleton,
            required: true,
            max_bytes: 24,
            control_mutating: false,
            control_fd_arity: (0, 0),
        },
    ];
    if with_frontier_restore {
        descs.push(deepseek_v41_frontier_restore_descriptor());
    }
    descs
}
