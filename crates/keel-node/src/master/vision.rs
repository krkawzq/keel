//! Pre-admission media decode, staging and input reservations.
use super::*;

const MAX_IMAGES_IN_FLIGHT: usize = 8;
pub(super) const MAX_DECODE_CALLS: usize = 64;

impl NodeMaster {
    pub fn vision_ready(&self, req_id: ReqId, replica: ReplicaId) -> bool {
        self.vision
            .get(&req_id)
            .is_some_and(|v| v.replica == replica && v.ready)
    }

    pub(super) fn release_vision(&mut self, req_id: ReqId) {
        if let Some(v) = self.vision.remove(&req_id)
            && let Some(media) = self
                .replicas
                .get_mut(&v.replica)
                .and_then(|r| r.replica.port_mut::<dyn keel_engine::MediaPort>())
        {
            media.release(req_id.0);
        }
    }

    pub(super) fn poll_vision(&mut self) -> usize {
        let mut finished = Vec::new();
        for (&req_id, v) in &mut self.vision {
            if v.ready {
                continue;
            }
            let result = self
                .replicas
                .get_mut(&v.replica)
                .and_then(|r| r.replica.port_mut::<dyn keel_engine::MediaPort>())
                .ok_or("vision unavailable")
                .and_then(|media| {
                    let ready = media.ready(req_id.0)?;
                    if !ready && (!v.overlap_gather || !media.submitted(req_id.0)) {
                        return Ok(false);
                    }
                    v.ready = ready;
                    Ok(true)
                });
            if result == Ok(false) {
                continue;
            }
            let sent = v.pixels.take().is_none();
            if sent && result.is_ok() {
                continue;
            }
            finished.push(VisionResult {
                attempt: v.attempt,
                req_id,
                replica_id: v.replica,
                error: result.err().map(|e| ApiError::upstream("vision_failed", e)),
            });
        }
        let n = finished.len();
        for msg in finished {
            if msg.error.is_some() {
                self.release_vision(msg.req_id);
            }
            self.enqueue_ctrl(OutboundCtrl::Vision(msg));
        }
        n
    }

    pub(super) fn vision_error(
        &mut self,
        req_id: ReqId,
        replica_id: ReplicaId,
        attempt: u64,
        error: ApiError,
    ) {
        self.enqueue_ctrl(OutboundCtrl::Vision(VisionResult {
            attempt,
            req_id,
            replica_id,
            error: Some(error),
        }));
    }

    pub(super) fn cancel_pending_media_for_req(&mut self, req_id: ReqId) {
        self.pending_media_retries.remove(&req_id);
        if let Some(prev) = self.pending_media_decodes.remove(&req_id) {
            self.decode_waiters.retain(|&id| id != req_id);
            self.decode_window_blocked = false;
            if let Some((retry_at, _)) = prev.reservation_retry {
                self.reservation_wakes.remove(&(retry_at, req_id));
            }
            for call_id in prev.remaining_calls {
                self.pending_decode_calls.remove(&call_id);
                self.endpoint.cancel(call_id);
            }
        }
    }

    pub(super) fn retry_pending_media_decodes(&mut self) -> usize {
        let now = Instant::now();
        let mut due = Vec::new();
        while let Some(&(retry, id)) = self.reservation_wakes.first()
            && retry <= now
        {
            self.reservation_wakes.pop_first();
            if let Some((_, deadline)) = self
                .pending_media_decodes
                .get(&id)
                .and_then(|d| d.reservation_retry)
            {
                due.push((deadline, id));
            }
        }
        due.sort_unstable_by_key(|x| x.0);
        let mut work = due.len() + self.pump_media_decodes();
        for (_, id) in due {
            self.reserve_decoded_media(id);
        }
        if self.pending_media_retries.is_empty() {
            return work;
        }
        let entries: Vec<PendingMediaRetry> =
            self.pending_media_retries.drain().map(|(_, v)| v).collect();
        for entry in entries {
            if self.dispatch_media_decodes(entry.cmd, Some(entry.deadline)) {
                work += 1;
            }
        }
        work
    }

    pub(super) fn dispatch_media_decodes(
        &mut self,
        cmd: PrepareVisionCmd,
        retry_deadline: Option<Instant>,
    ) -> bool {
        let req_id = cmd.req_id;
        if self.vision.contains_key(&req_id) || self.pending_media_decodes.contains_key(&req_id) {
            return false;
        }
        if cmd.media_blobs.is_empty()
            || !self.replicas.get(&cmd.replica_id).is_some_and(|r| {
                r.accepting()
                    && !r.draining
                    && r.role.can_prefill()
                    && r.role_generation == cmd.role_generation
            })
        {
            self.vision_error(
                req_id,
                cmd.replica_id,
                cmd.attempt,
                ApiError::unavailable(
                    "replica_not_found",
                    format!("unknown prefill replica {:?}", cmd.replica_id),
                ),
            );
            return true;
        }

        if self
            .replicas
            .get_mut(&cmd.replica_id)
            .and_then(|r| r.replica.port_mut::<dyn keel_engine::MediaPort>())
            .is_some_and(|m| {
                m.reserve_cached(
                    req_id.0,
                    cmd.media_blobs.iter().map(|b| b.media_id).collect(),
                )
            })
        {
            self.vision.insert(
                req_id,
                VisionReservation {
                    attempt: cmd.attempt,
                    replica: cmd.replica_id,
                    overlap_gather: false,
                    ready: true,
                    pixels: None,
                },
            );
            self.enqueue_ctrl(OutboundCtrl::Vision(VisionResult {
                attempt: cmd.attempt,
                req_id,
                replica_id: cmd.replica_id,
                error: None,
            }));
            return true;
        }

        let mut waiting_on_dial = false;
        for blob in &cmd.media_blobs {
            if blob.worker_proc != self.link.name()
                && blob
                    .worker_link_addr
                    .as_deref()
                    .is_some_and(|s| !s.is_empty())
            {
                self.ensure_peer_dialed(&blob.worker_proc, blob.worker_link_addr.as_deref());
                let peer = self.link.peer(&blob.worker_proc);
                if self.link.session(peer).is_none() {
                    waiting_on_dial = true;
                }
            }
        }

        if waiting_on_dial {
            let now = Instant::now();
            let deadline = retry_deadline.unwrap_or_else(|| now + PEER_DIAL_TIMEOUT);
            if now < deadline {
                self.pending_media_retries
                    .insert(req_id, PendingMediaRetry { cmd, deadline });
                return false;
            }
            self.vision_error(
                req_id,
                cmd.replica_id,
                cmd.attempt,
                link_err_to_api("decode_media", keel_link::Error::NoRoute),
            );
            return true;
        }

        let pixel_permit = match reserve_pixels(&cmd.media_blobs, &PREFILL_PIXELS) {
            Ok(permit) => permit,
            Err(error) => {
                self.vision_error(req_id, cmd.replica_id, cmd.attempt, error);
                return true;
            }
        };
        self.pending_media_retries.remove(&req_id);
        self.pending_media_decodes.insert(
            req_id,
            PendingMediaDecode {
                pixel_permit,
                cmd,
                remaining_calls: HashSet::new(),
                next_blob: 0,
                dial_deadline: retry_deadline,
                decoded: Vec::new(),
                reservation_retry: None,
            },
        );
        self.decode_waiters.push_back(req_id);
        self.pump_media_decodes();
        true
    }

    /// Each queued request has one turn before a second image is sent. The
    /// raster permit covers retained buffers and the window bounds replies
    /// still in transit across all requests sharing this node's Link.
    fn pump_media_decodes(&mut self) -> usize {
        let mut sent = 0;
        while !self.decode_window_blocked && self.pending_decode_calls.len() < MAX_DECODE_CALLS {
            let Some(req_id) = self.decode_waiters.pop_front() else {
                break;
            };
            let Some(pending) = self.pending_media_decodes.get_mut(&req_id) else {
                continue;
            };
            let index = pending.next_blob;
            let blob = &pending.cmd.media_blobs[index];
            // A valid single raster larger than the window runs alone.
            let size = rgb_bytes(blob).expect("validated by reserve_pixels");
            let charge = size.min(self.decode_window.capacity());
            let Some(permit) = self
                .decode_window
                .try_acquire(charge)
                .expect("bounded charge")
            else {
                self.decode_window_blocked = true;
                self.decode_waiters.push_front(req_id);
                break;
            };
            let ep_name = if blob.worker_ep.is_empty() {
                self.config.preprocess_ep.as_str()
            } else {
                blob.worker_ep.as_str()
            };
            let addr = resolve_proc_ep(&self.link, &blob.worker_proc, ep_name);
            let dreq = DecodeMediaReq {
                req_id,
                blob_id: blob.blob_id,
                target_width: blob.target_width,
                target_height: blob.target_height,
                grid_h: blob.grid_h,
                grid_w: blob.grid_w,
            };
            match self.endpoint.call(
                addr,
                &DECODE_MEDIA,
                dreq,
                CallOpts {
                    prio: Prio::Normal,
                    flush: Flush::Now,
                    deadline: Some(Instant::now() + self.config.rpc_timeout),
                },
            ) {
                Ok(call_id) => {
                    self.pending_decode_calls
                        .insert(call_id, (req_id, index, permit));
                    pending.remaining_calls.insert(call_id);
                    pending.next_blob += 1;
                    sent += 1;
                    if pending.next_blob < pending.cmd.media_blobs.len()
                        && pending.remaining_calls.len() < MAX_IMAGES_IN_FLIGHT
                    {
                        self.decode_waiters.push_back(req_id);
                    }
                }
                Err(e) => {
                    let retry = matches!(e, keel_link::Error::NoRoute)
                        && blob
                            .worker_link_addr
                            .as_deref()
                            .is_some_and(|s| !s.is_empty());
                    let failed = self.pending_media_decodes.remove(&req_id).unwrap();
                    for other in failed.remaining_calls {
                        self.pending_decode_calls.remove(&other);
                        self.endpoint.cancel(other);
                    }
                    let now = Instant::now();
                    let deadline = failed.dial_deadline.unwrap_or(now + PEER_DIAL_TIMEOUT);
                    if retry && now < deadline {
                        self.pending_media_retries.insert(
                            req_id,
                            PendingMediaRetry {
                                cmd: failed.cmd,
                                deadline,
                            },
                        );
                    } else {
                        self.vision_error(
                            req_id,
                            failed.cmd.replica_id,
                            failed.cmd.attempt,
                            link_err_to_api("decode_media", e),
                        );
                    }
                }
            }
        }
        sent
    }

    fn reserve_decoded_media(&mut self, req_id: ReqId) {
        let Some(mut done) = self.pending_media_decodes.remove(&req_id) else {
            return;
        };
        let rid = done.cmd.replica_id;
        let result = self
            .replicas
            .get_mut(&rid)
            .filter(|r| {
                r.accepting()
                    && r.role_generation == done.cmd.role_generation
                    && r.role.can_prefill()
            })
            .and_then(|r| r.replica.port_mut::<dyn keel_engine::MediaPort>())
            .ok_or("vision unavailable")
            .and_then(|m| m.try_reserve(req_id.0, &mut done.decoded));
        match result {
            Ok(true) => {
                self.vision.insert(
                    req_id,
                    VisionReservation {
                        attempt: done.cmd.attempt,
                        overlap_gather: done.cmd.overlap_gather,
                        ready: false,
                        replica: rid,
                        pixels: Some(done.pixel_permit),
                    },
                );
            }
            Ok(false) => {
                // Keep the pixel permit across retries. Cancellation and replica
                // replacement drop the same pending entry as an unfinished decode.
                let now = Instant::now();
                let deadline = done.reservation_retry.map_or_else(
                    || {
                        keel_observability::count("keel_node_vision_reservation_waits_total", 1);
                        now + Duration::from_secs(15)
                    },
                    |(_, deadline)| deadline,
                );
                if now < deadline {
                    let retry_at = (now + PEER_RETRY_POLL_INTERVAL).min(deadline);
                    done.reservation_retry = Some((retry_at, deadline));
                    self.reservation_wakes.insert((retry_at, req_id));
                    self.pending_media_decodes.insert(req_id, done);
                } else {
                    self.vision_error(
                        req_id,
                        rid,
                        done.cmd.attempt,
                        ApiError::overloaded(
                            "vision_busy",
                            "vision embedding budget occupied for 15 seconds",
                        ),
                    );
                }
            }
            Err("vision request exceeds embedding capacity") => self.vision_error(
                req_id,
                rid,
                done.cmd.attempt,
                ApiError::bad_request(
                    "vision_too_large",
                    "vision request exceeds embedding capacity",
                ),
            ),
            Err(e) => self.vision_error(
                req_id,
                rid,
                done.cmd.attempt,
                ApiError::upstream("vision_reservation", e),
            ),
        }
    }

    pub(super) fn on_decode_media_reply(
        &mut self,
        call: CallId,
        req_id: ReqId,
        index: usize,
        result: Result<keel_link::ReplyBody, keel_link::Error>,
    ) {
        let Some(pending) = self.pending_media_decodes.get_mut(&req_id) else {
            return;
        };
        pending.remaining_calls.remove(&call);

        let decoded: Result<DecodeMediaReply, ApiError> = match result {
            Ok(body) => match body.take(&DECODE_MEDIA) {
                Ok(Ok(reply)) => check_pixels(&pending.cmd.media_blobs[index], reply),
                Ok(Err(api_err)) => Err(api_err),
                Err(e) => Err(ApiError::upstream(
                    "decode_media_codec_error",
                    format!("DECODE_MEDIA reply codec error: {e}"),
                )),
            },
            Err(e) => Err(link_err_to_api("decode_media", e)),
        };

        match decoded {
            Ok(reply) => {
                pending.decoded.push(MediaPixels {
                    media_id: reply.media_id,
                    width: reply.width,
                    height: reply.height,
                    grid_h: reply.grid_h,
                    grid_w: reply.grid_w,
                    rgb8: reply.rgb8,
                });
                if pending.next_blob < pending.cmd.media_blobs.len() {
                    if pending.remaining_calls.len() + 1 == MAX_IMAGES_IN_FLIGHT {
                        self.decode_waiters.push_back(req_id);
                    }
                } else if pending.remaining_calls.is_empty() {
                    self.reserve_decoded_media(req_id);
                }
            }
            Err(err) => {
                let replica = pending.cmd.replica_id;
                let attempt = pending.cmd.attempt;
                self.cancel_pending_media_for_req(req_id);
                self.vision_error(req_id, replica, attempt, err);
            }
        }
    }
}
