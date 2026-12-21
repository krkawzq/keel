use super::*;

pub(super) fn deliver(
    cfg: &HookConfig,
    id: &str,
    node_id: Option<keel_router::NodeId>,
    stop: &AtomicBool,
    limit: Option<Instant>,
    state: &Mutex<State>,
    mut invoke: impl FnMut(u32, &HookContext<'_>) -> ResultCode,
) -> bool {
    for attempt in 1..=cfg.max_retries + 1 {
        let start = Instant::now();
        if stop.load(Ordering::Acquire) || limit.is_some_and(|d| start >= d) {
            let mut state = state.lock();
            state.skipped += 1;
            return false;
        }
        let deadline = start + Duration::from_secs(cfg.timeout_secs);
        let context = HookContext {
            deadline: limit.map_or(deadline, |d| d.min(deadline)),
            stop,
        };
        state.lock().active = Some(Attempt {
            delivery_id: id.to_owned(),
            node_id,
            attempt,
            started_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            elapsed_ms: 0,
            result: None,
        });
        let outcome = catch_unwind(AssertUnwindSafe(|| invoke(attempt, &context)));
        let result = match outcome {
            _ if stop.load(Ordering::Acquire) => ResultCode::Cancelled,
            Err(_) => ResultCode::Panic,
            Ok(_) if context.cancelled() => ResultCode::Timeout,
            Ok(code) => code,
        };
        let delay = Duration::from_secs((1u64 << (attempt - 1)).min(60));
        let retry = result.retryable()
            && attempt <= cfg.max_retries
            && limit.is_none_or(|d| Instant::now() + delay < d);
        {
            let mut state = state.lock();
            let mut current = state.active.take().unwrap();
            current.elapsed_ms = start.elapsed().as_millis() as u64;
            current.result = Some(result);
            if state.recent.len() == 16 {
                state.recent.pop_front();
            }
            state.recent.push_back(current);
            state.timeouts += u64::from(result == ResultCode::Timeout);
            if retry {
                state.retries += 1;
            } else if result == ResultCode::Success {
                state.succeeded += 1;
            } else {
                state.failed += 1;
            }
        }
        if !matches!(result, ResultCode::Success | ResultCode::Cancelled) {
            keel_observability::Event::new("serving", "hook.failure")
                .text("hook", &cfg.name)
                .text("delivery_id", id)
                .num("attempt", attempt.into())
                .text("result", &format!("{result:?}"))
                .warn()
                .emit();
        }
        if !retry {
            return result == ResultCode::Success;
        }
        pause(stop, delay.as_secs());
    }
    false
}
