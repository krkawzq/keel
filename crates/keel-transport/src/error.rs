use std::fmt::Display;

/// Why a call, or one transfer of a batch, did not succeed.
///
/// The transport layer never retries: the caller decides whether to use
/// another source or recompute.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The batch deadline passed before this part started.
    #[error("timed out")]
    TimedOut,
    /// The batch was cancelled before this part started.
    #[error("cancelled")]
    Cancelled,
    /// The peer is gone or cannot be reached.
    #[error("peer unreachable: {0}")]
    PeerUnreachable(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("no space: {0}")]
    NoSpace(String),
    /// A region the request names is no longer registered (or never was).
    #[error("registration invalid: {0}")]
    RegistrationInvalid(String),
    /// The owning peer confirmed this exact guarded span is no longer current.
    #[error("guarded read version is stale")]
    StaleRead,
    /// A malformed request: bounds, lengths, alignment, ownership.
    #[error("invalid request: {0}")]
    Invalid(String),
    /// The request needs a capability this process does not have.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Not executed because an operation it depends on failed.
    #[error("skipped: {0}")]
    Skipped(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// Short stable name of the variant, for bindings and metrics.
    pub fn kind(&self) -> &'static str {
        match self {
            Error::TimedOut => "timed_out",
            Error::Cancelled => "cancelled",
            Error::PeerUnreachable(_) => "peer_unreachable",
            Error::Io(_) => "io",
            Error::NoSpace(_) => "no_space",
            Error::RegistrationInvalid(_) => "registration_invalid",
            Error::StaleRead => "stale_read",
            Error::Invalid(_) => "invalid",
            Error::Unsupported(_) => "unsupported",
            Error::Skipped(_) => "skipped",
        }
    }

    /// Maps an OS error, keeping "out of space" distinguishable.
    pub(crate) fn os(context: impl Display, err: std::io::Error) -> Error {
        match err.raw_os_error() {
            Some(libc::ENOSPC) | Some(libc::EDQUOT) => Error::NoSpace(format!("{context}: {err}")),
            _ => Error::Io(format!("{context}: {err}")),
        }
    }

    pub(crate) fn last_os(context: impl Display) -> Error {
        Error::os(context, std::io::Error::last_os_error())
    }

    pub(crate) fn invalid(msg: impl Into<String>) -> Error {
        Error::Invalid(msg.into())
    }
}
