//! Optional routing and resource policies. The router owns all real leases.
//! No model dependency is required to run the planner in a simulation.
pub mod balance;
pub mod cost;
mod migration;
mod qos;
mod scheduling;
mod selection;
pub use selection::*;

pub use qos::*;
pub use scheduling::{QosPolicy, TierRouting};
