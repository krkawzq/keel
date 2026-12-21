//! Service assembly for applications supplying a model and an execution backend.
pub mod config;
pub mod hooks;
pub mod management;
pub mod qos;
pub mod serving;
pub mod text;

pub use config::Profile;
pub use keel_billing as billing;
pub use serving::{
    BackendOptions, BoundEndpoints, Deployment, KvBackingMode, NodeRole, Recording, ReplicaPlan,
    ServeError, ServeMode, Serving, ServingHandle, ServingShutdown, StandaloneConfig,
    StoragePoolSpec, run, run_with_args,
};
pub mod generation;
pub mod process;
