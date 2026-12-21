use super::*;
#[test]
fn interleaves_streams_and_recomputes_final_token() {
    let s = Stream {
        tier: "a".into(),
        at_us: 100,
        interval_us: 10,
        count: 2,
        prompt: 64,
        cached: 64,
        output: 1,
    };
    let mut b = s.clone();
    b.tier = "b".into();
    b.at_us = 95;
    let jobs = workload(&["a", "b"], &[s, b], 64).unwrap();
    assert_eq!(
        jobs.iter().map(|r| r.tier).collect::<Vec<_>>(),
        [1, 0, 1, 0]
    );
    assert_eq!(jobs[0].cached, 63);
}

#[test]
fn percentiles_count_actual_gaps_and_no_gap_for_one_token() {
    let mut m = Metrics::default();
    m.first_token(7, 12);
    assert_eq!(m.report(1).tpot_us_p99, None);
    let mut m = Metrics::default();
    m.first_token(7, 12);
    for gap in [7, 7, 7, 20] {
        m.token_gap(gap);
    }
    let r = m.report(1);
    assert_eq!(
        (r.ttft_us_p50, r.tpot_us_p50, r.tpot_us_p99),
        (Some(5), Some(7), Some(20))
    );
}

#[test]
fn lazy_arrivals_merge_ties_and_preflight_the_last_timestamp() {
    let burst = Stream {
        tier: "a".into(),
        at_us: 2,
        interval_us: 0,
        count: 3,
        prompt: 8,
        cached: 4,
        output: 1,
    };
    let timed = Stream {
        at_us: 0,
        interval_us: 2,
        ..burst.clone()
    };
    let mut a = Arrivals::new(&["a"], &[timed.clone(), burst.clone()], 4).unwrap();
    assert_eq!(a.len(), 6);
    assert_eq!(a.next().unwrap().id, 0);
    assert_eq!(a.next().unwrap().id, 1);
    let (first, count) = a.next_burst().unwrap();
    assert_eq!((first.id, count, a.len()), (3, 3, 1));
    assert_eq!(a.next().unwrap().id, 2);
    assert_eq!(a.next(), None);
    let invalid = Stream {
        at_us: u64::MAX - 1,
        ..timed
    };
    assert!(Arrivals::new(&["a"], &[invalid], 4).is_err());
    assert!(Arrivals::new(&["a", "a"], &[burst], 4).is_err());
}

#[test]
fn weighted_percentiles_include_zero_gaps_without_expanding_samples() {
    let mut m = Metrics::default();
    m.token_gaps(0, 98);
    m.token_gaps(50, 2);
    let r = m.report(1);
    assert_eq!(
        (r.tpot_us_p50, r.tpot_us_p99, r.tpot_samples),
        (Some(0), Some(50), 100)
    );
}
