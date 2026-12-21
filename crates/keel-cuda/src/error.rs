use std::fmt;

/// Errors of the CUDA layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The driver library could not be loaded or initialised (no driver, no
    /// device, missing symbol). GPU features are unavailable in this process.
    DriverUnavailable(String),
    /// The crate was built without the transfer kernels, or the driver
    /// rejected every embedded image for this device.
    KernelsUnavailable(String),
    /// A driver call failed.
    Cuda {
        call: &'static str,
        code: i32,
        name: String,
        text: String,
    },
    /// The request is malformed (sizes, page lists, ranges).
    InvalidArgument(String),
    /// The request is well formed but this driver or this memory cannot
    /// serve it, e.g. exporting an allocation that was not made shareable.
    Unsupported(String),
    /// A pipeline stopped accepting work after an earlier failure left its
    /// streams in an unknown state; the original error is kept.
    Broken(Box<Error>),
}

impl Error {
    /// The driver result code, if this is a driver call failure (directly or
    /// as the cause of a broken pipeline).
    pub fn cuda_code(&self) -> Option<i32> {
        match self {
            Error::Cuda { code, .. } => Some(*code),
            Error::Broken(e) => e.cuda_code(),
            _ => None,
        }
    }
}

impl Error {
    /// Whether host memory could not be registered because the driver has
    /// it registered already (for example by the CUDA runtime's pinned
    /// allocator); such memory is usable as pinned memory as it is.
    pub fn is_already_registered(&self) -> bool {
        self.cuda_code() == Some(crate::driver::CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::DriverUnavailable(why) => write!(f, "CUDA driver unavailable: {why}"),
            Error::KernelsUnavailable(why) => write!(f, "transfer kernels unavailable: {why}"),
            Error::Cuda {
                call,
                code,
                name,
                text,
            } => write!(f, "{call} failed: {name} ({code}): {text}"),
            Error::InvalidArgument(why) => write!(f, "invalid argument: {why}"),
            Error::Unsupported(why) => write!(f, "unsupported: {why}"),
            Error::Broken(e) => write!(f, "pipeline stopped after an earlier failure: {e}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T, E = Error> = std::result::Result<T, E>;

pub(crate) fn unsupported<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Unsupported(why.into()))
}

pub(crate) fn invalid<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::InvalidArgument(why.into()))
}
