//! Anonymous, immutable local storage for a committed cut. The SCM_RIGHTS
//! envelope carries only lengths. The manifest authenticates the state digest
//! independently of descriptor identity and file position.
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::FileExt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    CheckpointManifest, GenerationSpec, LocalMap, MANIFEST_LIMIT, STATE_LIMIT, SlotControl,
    SlotRef, SlotReply, encoded_size,
};

const METADATA_LIMIT: usize = 16 << 20;
const SEALS: i32 = libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid checkpoint section")
}

fn create(metadata: &[u8], state: &[u8]) -> io::Result<OwnedFd> {
    if metadata.len() > METADATA_LIMIT || state.is_empty() || state.len() > STATE_LIMIT {
        return Err(invalid());
    }
    // SAFETY: the static name is NUL terminated and the returned FD is owned.
    let raw = unsafe {
        libc::memfd_create(
            c"keel-cut".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the descriptor was just created and has no other owner.
    let mut file = unsafe { File::from_raw_fd(raw) };
    file.write_all(metadata)?;
    file.write_all(state)?;
    // SAFETY: this is an open memfd without shared writable mappings.
    if unsafe { libc::fcntl(raw, libc::F_ADD_SEALS, SEALS) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(file.into())
}

fn open(fd: OwnedFd, metadata: usize, state: usize) -> io::Result<File> {
    if metadata > METADATA_LIMIT || state == 0 || state > STATE_LIMIT {
        return Err(invalid());
    }
    // SAFETY: F_GET_SEALS requires no pointer argument. Check immutability
    // before inspecting the final length or allocating either section.
    let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
    if seals < 0 || seals & SEALS != SEALS {
        return Err(invalid());
    }
    crate::ipc::shm::verify_sealed_memfd(&fd, (metadata + state) as u64, true)?;
    Ok(fd.into())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportMetadata<'a> {
    slot: SlotRef,
    owner_epoch: u64,
    spec: Cow<'a, GenerationSpec>,
    maps: Cow<'a, [LocalMap]>,
    manifest: Cow<'a, CheckpointManifest>,
    #[serde(default, skip_serializing_if = "media_empty")]
    media: Cow<'a, [(String, u32)]>,
}

fn media_empty(media: &[(String, u32)]) -> bool {
    media.is_empty()
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Header {
    ImportFd {
        metadata_bytes: usize,
        state_bytes: usize,
    },
    ExportedFd {
        slot: SlotRef,
        state_bytes: usize,
    },
}

fn sections(op: &SlotControl) -> Option<(ImportMetadata<'_>, &[u8])> {
    let SlotControl::ImportSlotInactive {
        slot,
        owner_epoch,
        spec,
        maps,
        manifest,
        media,
        state,
    } = op
    else {
        return None;
    };
    Some((
        ImportMetadata {
            slot: *slot,
            owner_epoch: *owner_epoch,
            spec: Cow::Borrowed(spec),
            maps: Cow::Borrowed(maps),
            manifest: Cow::Borrowed(manifest),
            media: Cow::Borrowed(media),
        },
        state,
    ))
}

pub(super) fn fits_import(op: &SlotControl) -> bool {
    sections(op).is_some_and(|(meta, state)| {
        (1..=STATE_LIMIT).contains(&state.len()) && encoded_size(&meta, METADATA_LIMIT).is_ok()
    })
}

pub fn encode_import(op: &SlotControl) -> io::Result<(Value, OwnedFd)> {
    let (meta, state) = sections(op).ok_or_else(invalid)?;
    meta.manifest.validate(state).map_err(|_| invalid())?;
    let len = encoded_size(&meta, METADATA_LIMIT).map_err(|_| invalid())?;
    let mut buf = Vec::with_capacity(len);
    serde_json::to_writer(&mut buf, &meta)?;
    let header = Header::ImportFd {
        metadata_bytes: buf.len(),
        state_bytes: state.len(),
    };
    Ok((serde_json::to_value(header)?, create(&buf, state)?))
}

pub fn decode_import(params: Value, fd: OwnedFd) -> io::Result<SlotControl> {
    let Header::ImportFd {
        metadata_bytes,
        state_bytes,
    } = serde_json::from_value(params)?
    else {
        return Err(invalid());
    };
    if metadata_bytes == 0 {
        return Err(invalid());
    }
    let file = open(fd, metadata_bytes, state_bytes)?;
    let mut metadata = vec![0; metadata_bytes];
    file.read_exact_at(&mut metadata, 0)?;
    let meta: ImportMetadata<'_> = serde_json::from_slice(&metadata)?;
    if encoded_size(&meta.manifest, MANIFEST_LIMIT).is_err()
        || meta.manifest.integrity.state_bytes != state_bytes as u64
    {
        return Err(invalid());
    }
    let mut state = vec![0; state_bytes];
    file.read_exact_at(&mut state, metadata_bytes as u64)?;
    meta.manifest.validate(&state).map_err(|_| invalid())?;
    Ok(SlotControl::ImportSlotInactive {
        slot: meta.slot,
        owner_epoch: meta.owner_epoch,
        spec: meta.spec.into_owned(),
        maps: meta.maps.into_owned(),
        manifest: Box::new(meta.manifest.into_owned()),
        media: meta.media.into_owned(),
        state,
    })
}

pub fn encode_export(slot: SlotRef, state: &[u8]) -> io::Result<(Value, OwnedFd)> {
    let header = Header::ExportedFd {
        slot,
        state_bytes: state.len(),
    };
    Ok((serde_json::to_value(header)?, create(&[], state)?))
}

/// Consumers must validate the returned state against the frozen receipt.
pub fn decode_export(reply: Value, fd: OwnedFd) -> io::Result<SlotReply> {
    let Header::ExportedFd { slot, state_bytes } = serde_json::from_value(reply)? else {
        return Err(invalid());
    };
    let file = open(fd, 0, state_bytes)?;
    let mut state = vec![0; state_bytes];
    file.read_exact_at(&mut state, 0)?;
    Ok(SlotReply::Exported { slot, state })
}
