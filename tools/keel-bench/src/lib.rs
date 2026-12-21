//! CLI and statistics shared by Keel's standalone Cargo benchmark targets.

use clap::Parser;

/// Cargo adds --bench for measurements. During cargo test --all-targets,
/// harness-free executables must not allocate devices or start workloads.
pub fn parse<T: Parser>(target: &str) -> T {
    let mut args: Vec<_> = std::env::args_os().collect();
    let Some(marker) = args.iter().position(|arg| arg == "--bench") else {
        std::process::exit(0);
    };
    args.remove(marker);
    args[0] = target.into();
    let empty = args.len() == 1;
    match T::try_parse_from(args) {
        Ok(options) => options,
        // A workspace run supplies no mode, checkpoint or peer configuration.
        Err(err) if empty && err.kind() == clap::error::ErrorKind::MissingRequiredArgument => {
            eprintln!("Skipping {target} (requires arguments, see --help)");
            std::process::exit(0);
        }
        Err(err) => err.exit(),
    }
}

/// Nearest-rank quantile of ascending samples, in thousandths (999 = p99.9).
pub fn quantile<T: Copy>(sorted: &[T], per_mille: usize) -> T {
    assert!(!sorted.is_empty() && (1..=1000).contains(&per_mille));
    sorted[(sorted.len() * per_mille).div_ceil(1000) - 1]
}

/// A latency distribution computed after the timed region. The conversion
/// keeps native clocks and sample storage out of the reporting interface.
pub struct Latency {
    unit: &'static str,
    samples: usize,
    min: f64,
    pub p50: f64,
    p90: f64,
    p95: f64,
    p99: f64,
    p999: f64,
    max: f64,
    mean: f64,
}

impl Latency {
    pub fn from_sorted<T: Copy>(
        unit: &'static str,
        samples: &[T],
        convert: impl Fn(T) -> f64,
    ) -> Self {
        let at = |rank| convert(quantile(samples, rank));
        Self {
            unit,
            samples: samples.len(),
            min: convert(samples[0]),
            p50: at(500),
            p90: at(900),
            p95: at(950),
            p99: at(990),
            p999: at(999),
            max: at(1000),
            mean: samples.iter().copied().map(convert).sum::<f64>() / samples.len() as f64,
        }
    }

    pub fn measure(unit: &'static str, samples: &mut [f64]) -> Self {
        samples.sort_unstable_by(f64::total_cmp);
        Self::from_sorted(unit, samples, |v| v)
    }
}

impl std::fmt::Display for Latency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            unit,
            samples,
            min,
            p50,
            p90,
            p95,
            p99,
            p999,
            max,
            mean,
        } = self;
        write!(
            f,
            "samples={samples} mean_{unit}={mean:.3} min_{unit}={min:.3} p50_{unit}={p50:.3} p90_{unit}={p90:.3} p95_{unit}={p95:.3} p99_{unit}={p99:.3} p999_{unit}={p999:.3} max_{unit}={max:.3}"
        )
    }
}

/// Sample counts must leave at least one observation for every percentile.
pub fn count(value: &str) -> Result<usize, String> {
    value
        .parse::<std::num::NonZeroUsize>()
        .map(Into::into)
        .map_err(|e| e.to_string())
}

pub fn positive(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "expected a finite positive number".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_preserves_tail_samples() {
        let values: Vec<_> = (1..=1000).collect();
        assert_eq!(quantile(&values[..1], 999), 1);
        assert_eq!(quantile(&values[..4], 500), 2);
        assert_eq!(quantile(&values[..5], 500), 3);
        assert_eq!(quantile(&values[..100], 990), 99);
        assert_eq!(quantile(&values, 999), 999);
    }
}
