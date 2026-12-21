#!/usr/bin/env bash
# Run from a Linux build worker. Each pass has a wall-clock watchdog.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-stress}
rounds=${2:-1}
[[ $rounds =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive round count" >&2; exit 2; }
args=(--locked --workspace --lib --tests --no-fail-fast)
filters=()
target=${CARGO_TARGET_DIR:-$PWD/target}
case "$mode" in
    stress)
        filters=(distributed execution:: connector:: sparse grouped_import grouped_region mixed_schedulers
                 independent_namespace constant_arrival steady_arrival full_queue_can_replace
                 concurrent race cancel shutdown disconnect reentrant pressure wake
                 ring_space full_event_ring partial_lookup partial_fd_registration
                 idle_ring_poll interleaved_aux request_rejects_cross unrelated_connector
                 independent_stream_credit native_retry mixed_cluster_native connector_failures declined_consumer
                 seal_range seal_finish frontier_ physical_sealing atomic_tier_move cascading_anchor
                 private_full_pages handoff_without_handoff handoff_commit_reordered early_shared_load_done
                 pending_bind_targets_merges randomized_property_test_enforces_fences
                 delayed_router_disconnect exhausted_first_candidate admission_pressure
                 component_deadline replacing_a_waker completion_requires_exactly
                 unpolled_mux_call mutually_stopping prepare_uses_prepare_timeout retire_the_fabric deadlock)
        ;;
    tsan)
        # The Rust standard library and test harness must also be instrumented.
        triple=$(rustc -vV | awk '/^host:/ {print $2}')
        args+=(-Zbuild-std --target "$triple")
        export RUSTFLAGS="${RUSTFLAGS:-} -Zsanitizer=thread -Cdebuginfo=1"
        export TSAN_OPTIONS="halt_on_error=1${TSAN_OPTIONS:+:$TSAN_OPTIONS}"
        export CARGO_TARGET_DIR="$target/tsan"
        target="$CARGO_TARGET_DIR/$triple"
        # These assertions measure service time or bandwidth on a normal build.
        for test in weights_split_worker_time_for_short_and_long_tasks \
            background_copies_keep_to_their_limit background_file_io_keeps_to_its_limit \
            estimates_follow_measured_transfers urgent_work_passes_held_background_work
        do
            filters+=(--skip "$test")
        done
        ;;
    *) echo "Usage: $0 [stress|tsan] [rounds]" >&2; exit 2 ;;
esac

if [[ -z ${KEEL_ENGINE_MOCK_BIN:-} ]]; then
    build=(--locked -p keel-engine-mock)
    if [[ $mode == tsan ]]; then build+=(-Zbuild-std --target "$triple"); fi
    cargo build "${build[@]}"
    export KEEL_ENGINE_MOCK_BIN="$target/debug/keel-engine-mock"
fi
cargo test "${args[@]}" --no-run
for ((i=1; i<=rounds; i++)); do
    echo "Keel $mode round $i/$rounds"
    timeout --kill-after=10s "${KEEL_TEST_TIMEOUT:-600s}" cargo test "${args[@]}" -- \
        --test-threads="${RUST_TEST_THREADS:-4}" \
        --skip deepseek_v41_full_http_to_sse_pd_stack_with_real_python_vllm_keel "${filters[@]}"
done
