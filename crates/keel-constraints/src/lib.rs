//! Components for constrained decoding.
//!
//! Enable `schema` for declaration admission and `runtime` for the
//! per-session controller and portable scheduler cursor. The caller owns
//! worker selection, request lifetime, polling and command transport.

#![deny(unsafe_code)]

#[cfg(feature = "pool")]
pub mod compiler;
#[cfg(feature = "pool")]
pub mod distribution;
#[cfg(feature = "pool")]
pub mod pool;

#[cfg(feature = "schema")]
pub mod schema;

#[cfg(feature = "runtime")]
pub mod cursor;
#[cfg(feature = "runtime")]
pub mod runtime;

#[cfg(feature = "schema")]
mod declaration;
#[cfg(feature = "schema")]
pub mod policy;
#[cfg(feature = "schema")]
pub use declaration::{Constraint, ControlGate};
#[cfg(all(feature = "schema", feature = "runtime"))]
pub mod wire;
