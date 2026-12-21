//! Deterministic offline scheduling experiments. Simulated times are microseconds.
mod metrics;
mod workload;
pub use metrics::{Metrics, Report};
pub use workload::{Arrivals, Request, Stream, workload};
#[cfg(feature = "simulation")]
mod simulation;
#[cfg(feature = "simulation")]
pub use simulation::*;
#[cfg(feature = "simulation")]
pub mod replay;
#[cfg(test)]
mod tests;
