use std::fmt;

/// Why a task, a Source or a blocking job ended without producing its output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JoinError {
    /// It was cancelled (aborted, detached, or its runtime shut down) before
    /// it finished.
    Cancelled,
    /// It panicked; the payload rendered as text.
    Panicked(String),
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JoinError::Cancelled => f.write_str("task was cancelled"),
            JoinError::Panicked(msg) => write!(f, "task panicked: {msg}"),
        }
    }
}

impl std::error::Error for JoinError {}

/// Renders a panic payload for [`JoinError::Panicked`] and panic reports.
pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}
