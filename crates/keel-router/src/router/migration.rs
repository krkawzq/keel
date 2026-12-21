//! Owner-thread handoff adapter. All imports target a passive endpoint.
//! A partially restored endpoint must be discarded on error.
use super::*;

type Image = BTreeMap<String, Vec<u8>>;

impl<P: RouterPolicy> Router<P> {
    pub(super) fn migration_frozen(&self) -> bool {
        self.migration_frozen
    }
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    pub fn migration_hold(&mut self) -> Result<(), String> {
        self.router.migration_preflight()?;
        if self
            .tuning_status()
            .iter()
            .any(|(stamp, ack)| stamp.revision != 0 && ack.is_none_or(|a| a.rejection.is_some()))
        {
            return Err("pending or rejected worker tuning".into());
        }
        self.router.migration_frozen = true;
        Ok(())
    }

    pub fn migration_release_capture(&mut self) {
        self.router.cache.migration_stop_delta();
        if let Some(policy) = self.router.usage_policy.as_mut() {
            policy.migration_release();
        }
        self.router.migration_usage_started = false;
    }

    pub fn migration_stage_usage(&mut self, data: &[u8]) -> Result<(), String> {
        if self.router.migration_usage_started
            || self.router.cluster.all_nodes().next().is_some()
            || !self.router.active.is_empty()
        {
            return Err("usage staging requires a fresh target".into());
        }
        match self.router.usage_policy.as_mut() {
            Some(policy) => policy.migration_stage(data)?,
            None if data.is_empty() => (),
            None => return Err("unexpected usage policy base".into()),
        }
        self.router.migration_usage_started = true;
        Ok(())
    }

    /// Install only into a fresh, isolated shadow while the source is live.
    pub fn migration_stage_base(
        &mut self,
        usage: &[u8],
        cache: &[u8],
        origin: Instant,
    ) -> Result<(), String> {
        self.migration_stage_usage(usage)?;
        self.router.cache.migration_import(cache, origin)
    }

    pub fn migration_resume(&mut self) {
        self.migration_release_capture();
        self.router.migration_frozen = false;
        self.router.mark_partial_sweeps_changed();
        self.pending_poll = true;
    }

    pub fn migration_capture(&mut self, origin: Instant, final_cut: bool) -> Result<Image, String> {
        self.capture_parts(origin, final_cut)
    }

    pub fn migration_precopy_usage(&mut self) -> Result<bool, String> {
        if !self.router.migration_frozen || self.router.migration_usage_started {
            return Err("invalid usage precopy".into());
        }
        self.router
            .usage_policy
            .as_mut()
            .map_or(Ok(true), |p| p.migration_precopy())
    }

    pub fn migration_base(
        &mut self,
        copy: crate::cache::CacheCopy,
        origin: Instant,
    ) -> Result<(Image, crate::cache::FrozenCache, crate::UsageEncoder), String> {
        if !self.router.migration_frozen || self.router.migration_usage_started {
            return Err("invalid source cut".into());
        }
        let frozen = copy.freeze(&mut self.router.cache)?;
        let encode: crate::UsageEncoder = match self.router.usage_policy.as_mut() {
            Some(p) => p.migration_freeze(origin)?,
            None => Box::new(|| Ok(Vec::new())),
        };
        self.router.cache.migration_start_delta()?;
        self.router.migration_usage_started = true;
        Ok((self.capture_parts(origin, false)?, frozen, encode))
    }

    fn capture_parts(&mut self, origin: Instant, final_cut: bool) -> Result<Image, String> {
        let r = &self.router;
        if !r.migration_frozen {
            return Err("migration requires a membership hold".into());
        }
        r.migration_preflight()?;
        if final_cut {
            r.validate_work_cut()?;
            r.validate_migrated_graph()?;
        }
        let mut image = Image::new();
        macro_rules! put {
            ($name:literal,$result:expr) => {
                image.insert(
                    $name.into(),
                    $result.map_err(|e| format!("export {}: {e}", $name))?,
                );
            };
        }
        if !r.migration_usage_started {
            if final_cut {
                return Err("usage capture needs a base before seal".into());
            }
            let base = self
                .router
                .usage_policy
                .as_mut()
                .map(|policy| policy.migration_begin(origin))
                .transpose()?
                .unwrap_or_default();
            image.insert("usage_base".into(), base);
            put!("cache_base", self.router.cache.migration_export(origin));
            self.router.cache.migration_start_delta()?;
            self.router.migration_usage_started = true;
        }
        let r = &self.router;
        put!("topology", self.export_topology(origin));
        put!("cache", r.cache.migration_delta(origin));
        put!("work", r.export_work(origin));
        put!("ops", r.export_ops(origin));
        put!("chunks", r.chunks.migration_export(origin));
        put!("effects", self.export_effects(origin));
        put!("policy", RouterPolicy::migration_export(&r.policy, origin));
        macro_rules! optional {
            ($name:literal,$policy:expr) => {
                put!(
                    $name,
                    $policy
                        .as_ref()
                        .map(|p| p.migration_export(origin))
                        .transpose()
                        .map(|d| d.unwrap_or_default())
                );
            };
        }
        optional!("usage_policy", r.usage_policy);
        optional!("resource_policy", r.resource_policy);
        optional!("role_policy", r.role_policy);
        Ok(image)
    }

    pub fn migration_restore(&mut self, mut image: Image, origin: Instant) -> Result<(), String> {
        if self.router.cluster.all_nodes().next().is_some() || !self.router.active.is_empty() {
            return Err("target router must be empty".into());
        }
        if !self.router.migration_usage_started {
            return Err("usage base was not staged".into());
        }
        self.router.migration_frozen = true;
        macro_rules! restore {
            ($name:literal,$target:expr,$method:ident) => {{
                let data = image.remove($name).ok_or(concat!("missing ", $name))?;
                $target
                    .$method(&data, origin)
                    .map_err(|e| format!("restore {}: {e}", $name))?;
            }};
        }
        restore!("topology", self, import_topology);
        restore!("cache", self.router.cache, migration_apply_delta);
        restore!("work", self.router, import_work);
        restore!("ops", self.router, import_ops);
        restore!("chunks", self.router.chunks, migration_import);
        restore!("policy", self.router.policy, migration_import);
        macro_rules! optional {
            ($name:literal,$policy:expr) => {{
                let data = image.remove($name).ok_or(concat!("missing ", $name))?;
                match ($policy.as_mut(), data.is_empty()) {
                    (None, true) => (),
                    (Some(p), false) => p
                        .migration_import(&data, origin)
                        .map_err(|e| format!("restore {}: {e}", $name))?,
                    _ => return Err(concat!("policy presence mismatch: ", $name).into()),
                }
            }};
        }
        optional!("usage_policy", self.router.usage_policy);
        optional!("resource_policy", self.router.resource_policy);
        optional!("role_policy", self.router.role_policy);
        restore!("effects", self, import_effects);
        if !image.is_empty() {
            return Err("unknown state in master image".into());
        }
        self.router.validate_work_cut()?;
        self.router.validate_migrated_graph()?;
        self.router.migration_preflight()?;
        let mut remap = self.migration_verify_workers()?;
        for (addr, proc, incarnation) in self.migration_gateways()? {
            remap.insert(addr, self.migration_gateway_peer(&proc, incarnation, addr)?);
        }
        self.migration_rebind(&remap)?;
        self.router.chunks.migration_rebind(&remap, &self.link)?;
        Ok(())
    }
}
