//! Host bindings and load reporting for a pooled prompt worker.
use super::{JobEncoder, ModelPreprocessor, PreprocessConfig, build_handler};
use keel_gateway::{MediaStash, PreprocessWorker, PreprocessWorkerSource};
use keel_link::{Addr, EndpointOpts, Link};
use keel_multithread::Pool;
use keel_router::wire::{PreprocessLoadReport, PreprocessWorkerInfo};
use keel_scheduling::prefix::CacheDomain as Domain;
use keel_tokenize::SharedChunkStore;
use keel_transport::Fabric;
use std::{sync::Arc, time::Duration};
pub struct WorkerHost<'a> {
    pub link: &'a Link,
    pub router: Addr,
    pub advertised: Option<&'a str>,
    pub transport: Option<(&'a Arc<Fabric>, &'a str)>,
    pub pool: &'a Pool,
}

pub struct Worker<M: JobEncoder> {
    pub info: PreprocessWorkerInfo,
    pub handler: Arc<ModelPreprocessor<M>>,
    pub source: PreprocessWorkerSource<ModelPreprocessor<M>>,
    pub load: Box<dyn Fn() -> PreprocessLoadReport + Send>,
}

pub struct WorkerOptions<'a> {
    pub admission: keel_gateway::AdmissionConfig,
    pub ep: &'a str,
    pub stash_bytes: u64,
    pub chunk_bytes: u64,
    pub threads: usize,
    pub chunk_fetch_timeout: Duration,
    pub sync: keel_gateway::chunk::ChunkSyncConfig,
    pub config: PreprocessConfig,
}

impl WorkerOptions<'_> {
    pub fn build<M: JobEncoder>(
        self,
        model: &Arc<M>,
        domain: Domain,
        host: WorkerHost<'_>,
        configure: impl FnOnce(SharedChunkStore) -> SharedChunkStore,
    ) -> Result<Worker<M>, String> {
        self.build_with_admission(model, domain, host, configure, None)
    }

    pub fn build_with_admission<M: JobEncoder>(
        self,
        model: &Arc<M>,
        domain: Domain,
        host: WorkerHost<'_>,
        configure: impl FnOnce(SharedChunkStore) -> SharedChunkStore,
        live: Option<&keel_gateway::admission::LiveAdmission>,
    ) -> Result<Worker<M>, String> {
        let proc_name = host.link.name();
        let lane = host
            .pool
            .lane("preprocess")
            .ok_or("missing 'preprocess' worker lane")?;
        let ep = host
            .link
            .endpoint(self.ep, EndpointOpts::default())
            .map_err(|e| format!("bind preprocess endpoint '{}': {e}", self.ep))?;
        let chunk_store = if self.chunk_bytes == 0 {
            self.config.chunk_store.clone()
        } else {
            let (fabric, addr) = host.transport.ok_or("chunk cache requires a fabric")?;
            let store = SharedChunkStore::new(
                fabric.clone(),
                proc_name.to_owned(),
                addr.to_owned(),
                self.chunk_bytes,
                self.chunk_fetch_timeout,
            )
            .map_err(|e| format!("create chunk cache arena: {e}"))?;
            Some(Arc::new(configure(store)))
        };

        let cfg = PreprocessConfig {
            chunk_store: chunk_store.clone(),
            ..self.config
        };
        let handler = Arc::new(build_handler(
            model.clone(),
            domain,
            proc_name.to_owned(),
            host.pool.clone(),
            lane.clone(),
            cfg,
            host.transport,
        )?);
        let stash = MediaStash::new(self.stash_bytes);
        let stash = match live {
            Some(l) => stash.with_live_admission(l),
            None => stash.with_admission(&self.admission.media)?,
        };
        let worker = PreprocessWorker::new(
            proc_name.to_owned(),
            ep,
            host.pool.clone(),
            lane,
            handler.clone(),
            Arc::new(stash),
        );
        let mut worker = match live {
            Some(l) => worker.with_live_admission(l)?,
            None => worker.with_admission(&self.admission.preprocess)?,
        };
        if let Some(addr) = host.advertised {
            worker = worker.with_link_addr(addr);
        }
        if let Some(store) = chunk_store {
            worker = worker.with_chunk_cache(host.link.clone(), host.router, store, self.sync);
        }
        Ok(Worker {
            info: PreprocessWorkerInfo {
                ep_name: self.ep.to_string(),
                models: vec![model.id().to_owned()],
                cpu_cores: host.pool.parallelism().max(1) as u32,
                stash_capacity_bytes: self.stash_bytes,
            },
            load: worker.load_provider(),
            handler,
            source: PreprocessWorkerSource::new(
                worker,
                // The orphan sweep must allow the default 120 s router queue,
                // a transparent prefill retry and the final raster fetch.
                Duration::from_secs(300),
                Duration::from_secs(5),
            ),
        })
    }
}

use keel_runtime::{LoopConfig, Runtime, SourceHandle};

/// Keeps the private preprocessing loop alive for the lifetime of an assigned workload.
pub struct PreprocessRuntimeGuard {
    handle: Option<SourceHandle>,
    rt: Option<Runtime>,
}

impl Drop for PreprocessRuntimeGuard {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            h.detach();
        }
        if let Some(rt) = self.rt.take() {
            rt.shutdown();
        }
    }
}

impl PreprocessRuntimeGuard {
    pub fn start<H: keel_gateway::PreprocessHandler>(
        config: LoopConfig,
        source: PreprocessWorkerSource<H>,
    ) -> Result<Self, String> {
        let rt = Runtime::builder()
            .add_loop(config)
            .build()
            .map_err(|e| format!("build preprocess runtime: {e}"))?;
        let lp = rt.loops().next().unwrap();
        let handle = lp
            .attach_blocking(source)
            .map_err(|e| format!("attach preprocess worker: {e}"))?;
        Ok(Self {
            handle: Some(handle),
            rt: Some(rt),
        })
    }
}
