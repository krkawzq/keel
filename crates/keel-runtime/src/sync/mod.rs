//! Waker-based channels and synchronization. They do not depend on a loop:
//! they work between loops, and between loops and blocking or compute
//! threads.

pub mod mailbox;
pub mod mpsc;
mod notify;
pub mod oneshot;
mod semaphore;
mod waiters;

pub use mailbox::{Mailbox, Postbox, mailbox};
pub use notify::{Notified, Notify};
pub use semaphore::{AcquireError, OwnedPermit, Permit, Semaphore, TryAcquireError};
