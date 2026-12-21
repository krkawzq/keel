//! Model key geometry is independent of the engine and physical KV layout.
use super::*;
/// Only the digest crosses the preprocessing boundary.
pub fn identity(namespace: &str, req: &keel_protocol::Request) -> BillingIdentity {
    let Some(s) = req.billing_salt.as_deref() else {
        return BillingIdentity::Missing;
    };
    if s.is_empty() || s.chars().take(257).count() > 256 {
        return BillingIdentity::InvalidBody;
    }
    let mut h = Sha256::new();
    h.update(b"keel:");
    h.update(namespace.as_bytes());
    h.update(b":billing-salt\0");
    h.update(s.as_bytes());
    let salt = BillSalt(u128::from_le_bytes(h.finalize()[..16].try_into().unwrap()));
    BillingIdentity::Body(salt)
}

fn media(job: &PreprocessedJob) -> Vec<MediaInput> {
    job.media_spans
        .iter()
        .map(|m| MediaInput {
            span: (m.start_token, m.end_token),
            digest: m.media_id,
        })
        .collect()
}

pub(super) fn seed(
    namespace: &str,
    job: &PreprocessedJob,
    block_tokens: u32,
    tenant: &[u8],
) -> PageKey {
    let mut hash = Sha256::new();
    hash.update(b"keel:");
    hash.update(namespace.as_bytes());
    hash.update(b":history\0");
    hash.update(block_tokens.to_le_bytes());
    hash.update((job.model_id.len() as u64).to_le_bytes());
    hash.update(job.model_id.as_bytes());
    hash.update(tenant);
    PageKey(u128::from_le_bytes(
        hash.finalize()[..16].try_into().unwrap(),
    ))
}

pub(super) fn chain(job: &PreprocessedJob, block_tokens: u32, seed: PageKey) -> Vec<PageKey> {
    let media = media(job);
    let page = block_tokens as usize;
    let mut keys = Vec::with_capacity(job.tokens.len() / page);
    keel_pages::chain(
        keel_pages::Salt(seed.0),
        &job.tokens,
        page,
        &|i| {
            if media.is_empty() {
                None
            } else {
                keel_scheduling::prefix::media_digest(i * page, (i + 1) * page, &media)
            }
        },
        &mut keys,
    );
    keys
}

const BODY: u8 = 1;
const UNSALTED: u8 = 2;

pub(super) fn hint(config: &BillingConfig) -> Vec<u8> {
    let mut flags = 0;
    if config.accept_body_salt {
        flags |= BODY;
    }
    if config.unsalted == Unsalted::Partition
        || config
            .domains
            .values()
            .any(|d| d.unsalted == Some(Unsalted::Partition))
    {
        flags |= UNSALTED;
    }
    let mut bytes = config.block_tokens.to_le_bytes().to_vec();
    bytes.push(flags);
    bytes
}

/// Compute optional keys on the preprocessing pool. The router retains
/// authority over identity, domain selection and admission.
pub fn prepare_keys(
    namespace: &str,
    job: &PreprocessedJob,
    hint: &[u8],
) -> Option<(PageKey, Vec<PageKey>)> {
    let [a, b, c, d, flags] = *hint else {
        return None;
    };
    let blocks = u32::from_le_bytes([a, b, c, d]);
    let needed = match job.billing {
        BillingIdentity::Explicit(_) => true,
        BillingIdentity::Body(_) if flags & BODY != 0 => true,
        BillingIdentity::InvalidBody if flags & BODY != 0 => false,
        BillingIdentity::Invalid => false,
        _ => flags & UNSALTED != 0,
    };
    if !needed || blocks == 0 {
        return None;
    }
    let tenant = if job.shared_page_keys {
        &[][..]
    } else {
        &job.tenant
    };
    let seed = seed(namespace, job, blocks, tenant);
    Some((seed, chain(job, blocks, seed)))
}
