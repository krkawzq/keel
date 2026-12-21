//! A preprocessor owns the compiler processes and published bytes. A ticket
//! holds a publication until the host releases it or the orphan timeout fires.

use crate::{
    compiler::{CompileError, CompilerHost, CompilerPool, Subscription},
    distribution::Publisher,
};
use keel_engine_protocol::generation::{GenerationOptions, MAX_LOCAL_LOCATOR};
use keel_transport::Fabric;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PoolConfig {
    pub command: Vec<String>,
    pub workers: usize,
    pub queue_depth: usize,
    pub timeout_ms: u64,
    pub startup_ms: u64,
    pub cache_bytes: u64,
    pub retention_ms: u64,
    pub process_bytes: u64,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            command: Vec::new(),
            workers: 2,
            queue_depth: 16,
            timeout_ms: 10_000,
            startup_ms: 90_000,
            cache_bytes: 2 << 30,
            retention_ms: 600_000,
            process_bytes: 0,
        }
    }
}

impl PoolConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.command.first().is_none_or(|s| s.trim().is_empty())
            || self.command.iter().any(|s| s.contains('\0'))
        {
            return Err("constraint_pool requires a valid local compiler command".into());
        }
        if !(1..=64).contains(&self.workers)
            || self.queue_depth > 64
            || !(1..=600_000).contains(&self.timeout_ms)
            || !(1..=600_000).contains(&self.startup_ms)
            || !(1..=86_400_000).contains(&self.retention_ms)
            || self.cache_bytes == 0
        {
            return Err("invalid constraint_pool capacity or timeout".into());
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProgramError {
    #[error("invalid constraint declaration")]
    Invalid,
    #[error(transparent)]
    Compile(#[from] CompileError),
    #[error("constraint program publication unavailable")]
    Publication,
}

type Key = [u8; 32];

/// Small hot index only. The publisher owns resource accounting, eviction
/// and generation checks, including when an old reference is renewed.
#[derive(Default)]
struct Index {
    keys: VecDeque<Key>,
    entries: HashMap<Key, Vec<u8>>,
}

impl Index {
    fn insert(&mut self, key: Key, reference: Vec<u8>) {
        if self.entries.insert(key, reference).is_none() {
            self.keys.push_back(key);
            if self.keys.len() > 4096 {
                self.entries.remove(&self.keys.pop_front().unwrap());
            }
        }
    }
}

pub struct ProgramPool {
    compiler: CompilerPool,
    publisher: Arc<Publisher>,
    index: Mutex<Index>,
    publishing: [Mutex<()>; 64],
}

/// Releasing this guard releases exactly one reference even if publication
/// succeeded but the host cancelled before job delivery.
pub struct ProgramLease {
    publisher: Arc<Publisher>,
    reference: Vec<u8>,
}

impl Drop for ProgramLease {
    fn drop(&mut self) {
        self.publisher.release(&self.reference);
    }
}

type Program = Result<Arc<crate::compiler::Staged>, CompileError>;

pub struct Compilation {
    options: GenerationOptions,
    key: Key,
    owner: Arc<ProgramPool>,
    work: Work,
}

enum Work {
    Hit(ProgramLease),
    Pending(Subscription),
    Done(Program),
}

impl Compilation {
    /// Only drive the compiler future on the event loop. Encoding and
    /// publication stay on the host's compute lane.
    pub async fn wait(mut self) -> Self {
        if let Work::Pending(task) = &mut self.work {
            self.work = Work::Done(task.await);
        }
        self
    }

    pub fn publish(mut self) -> Result<(Vec<u8>, ProgramLease), ProgramError> {
        let lease = match self.work {
            Work::Hit(lease) => lease,
            Work::Done(program) => {
                let program = program?;
                let _stripe = self.owner.publishing[self.key[0] as usize % 64]
                    .lock()
                    .unwrap();
                if let Some(lease) = self.owner.lookup(&self.key) {
                    lease
                } else {
                    let publisher = self.owner.publisher.clone();
                    let reference = publisher
                        .publish(program.bytes.clone())
                        .map_err(|_| ProgramError::Publication)?;
                    let lease = ProgramLease {
                        publisher,
                        reference,
                    };
                    self.owner
                        .index
                        .lock()
                        .unwrap()
                        .insert(self.key, lease.reference.clone());
                    lease
                }
            }
            Work::Pending(_) => return Err(ProgramError::Publication),
        };
        self.options.compiled = Some(lease.reference.clone());
        let bytes = self.options.encode().map_err(|_| ProgramError::Invalid)?;
        Ok((bytes, lease))
    }
}

impl ProgramPool {
    pub fn new(config: &PoolConfig, fabric: Arc<Fabric>, advertised: &str) -> Result<Self, String> {
        Self::with_host(config, fabric, advertised, None)
    }

    pub fn with_host(
        config: &PoolConfig,
        fabric: Arc<Fabric>,
        advertised: &str,
        host: Option<Arc<dyn CompilerHost>>,
    ) -> Result<Self, String> {
        config.validate()?;
        let publisher = Publisher::new(
            fabric,
            advertised,
            config.cache_bytes,
            Duration::from_millis(config.retention_ms),
        )?;
        Ok(Self {
            compiler: CompilerPool::with_host(config, host)?,
            publisher: Arc::new(publisher),
            index: Mutex::default(),
            publishing: std::array::from_fn(|_| Mutex::new(())),
        })
    }

    pub fn stats(&self) -> crate::compiler::CompilerStats {
        self.compiler.stats()
    }

    pub fn try_stats(&self) -> Option<crate::compiler::CompilerStats> {
        self.compiler.try_stats()
    }

    fn lookup(&self, key: &Key) -> Option<ProgramLease> {
        let reference = self.index.lock().unwrap().entries.get(key)?.clone();
        self.publisher.renew(&reference).then(|| ProgramLease {
            publisher: self.publisher.clone(),
            reference,
        })
    }

    pub fn start(self: &Arc<Self>, extra: &[u8]) -> Result<Option<Compilation>, ProgramError> {
        self.prepare(extra, Work::Pending)
    }

    /// For synchronous hosts that own a dedicated worker thread.
    pub fn compile(self: &Arc<Self>, extra: &[u8]) -> Result<Option<Compilation>, ProgramError> {
        self.prepare(extra, |subscription| Work::Done(subscription.wait()))
    }

    fn prepare(
        self: &Arc<Self>,
        extra: &[u8],
        run: impl FnOnce(Subscription) -> Work,
    ) -> Result<Option<Compilation>, ProgramError> {
        let options = GenerationOptions::decode(extra).map_err(|_| ProgramError::Invalid)?;
        if options.compiled.is_some() {
            return Err(ProgramError::Invalid);
        }
        let Some(declaration) = options.constraint.as_ref() else {
            return Ok(None);
        };
        let bytes = declaration.encode().map_err(|_| ProgramError::Invalid)?;
        if bytes.len() > 512 * 1024 - MAX_LOCAL_LOCATOR {
            return Err(ProgramError::Invalid);
        }
        let key: Key = Sha256::digest(&bytes).into();
        // A publication must not retire the last staged owner between
        // a cache miss and subscription. Never hold a stripe while waiting.
        let stripe = self.publishing[key[0] as usize % self.publishing.len()]
            .lock()
            .unwrap();
        let work = if let Some(lease) = self.lookup(&key) {
            Work::Hit(lease)
        } else {
            let pending = self.compiler.submit_keyed(key, &bytes);
            drop(stripe);
            match pending {
                Ok(subscription) => run(subscription),
                Err(error) => Work::Done(Err(error)),
            }
        };
        Ok(Some(Compilation {
            options,
            key,
            owner: self.clone(),
            work,
        }))
    }
}
