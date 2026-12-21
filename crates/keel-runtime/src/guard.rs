use crate::Local;

pub fn on_loop() -> bool {
    Local::with_current(|_| ()).is_some()
}

#[track_caller]
pub fn assert_may_block() {
    let location = std::panic::Location::caller();
    Local::with_current(|local| {
        #[cfg(debug_assertions)]
        panic!(
            "blocking call on loop {} at {location}",
            local.shared().config.name
        );

        #[cfg(not(debug_assertions))]
        {
            let shared = local.shared();
            crate::stats::add(&shared.counters.blocking_on_loop, 1);
            let first = shared.hooks.blocking_sites.lock().insert(location);
            if first {
                local.warn(crate::Warning::BlockingOnLoop {
                    loop_name: &shared.config.name,
                    location,
                });
            }
        }
    });
}
