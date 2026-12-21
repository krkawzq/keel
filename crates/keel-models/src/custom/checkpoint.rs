//! Checkpoint helpers. The adapter selects its files, schema and identity scheme.
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader},
    path::Path,
};

#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    #[error("cannot open checkpoint file {file}: {source}")]
    Io {
        file: &'static str,
        source: io::Error,
    },
    #[error("cannot parse checkpoint file {file}: {source}")]
    Json {
        file: &'static str,
        source: serde_json::Error,
    },
}

pub fn read_json<T: serde::de::DeserializeOwned>(
    root: &Path,
    file: &'static str,
) -> Result<T, ReadError> {
    let handle = File::open(root.join(file)).map_err(|source| ReadError::Io { file, source })?;
    serde_json::from_reader(BufReader::new(handle))
        .map_err(|source| ReadError::Json { file, source })
}

/// SHA-256 over existing file contents in the supplied order. Use only when
/// the engine defines its identity by concatenation with absent files skipped.
pub fn digest_files(root: &Path, files: &[&'static str]) -> Result<String, ReadError> {
    let mut digest = Sha256::new();
    for &file in files {
        match File::open(root.join(file)) {
            Ok(mut input) => {
                io::copy(&mut input, &mut digest)
                    .map_err(|source| ReadError::Io { file, source })?;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(source) => return Err(ReadError::Io { file, source }),
        }
    }
    Ok(format!("{:x}", digest.finalize()))
}
