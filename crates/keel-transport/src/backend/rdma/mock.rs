//! Explicit host simulator for integration tests on machines without HCAs.
//! The wire carries offsets into exported regions, never dereferenceable pointers.
use super::rail::Job;
use crate::backend::{Side, copy_extents};
use crate::control::Conn;
use crate::fabric::Core;
use crate::wire::{Blob, Msg, Reply};
use crate::{Error, Result};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};
pub(super) struct Pending {
    req: u64,
    response: Receiver<Result<Reply>>,
    start: Instant,
    local: Vec<(usize, usize)>,
}

pub(super) fn start(job: &Job) -> Result<Pending> {
    let Side::Remote(rr, _) = (if job.read {
        &job.step.src
    } else {
        &job.step.dst
    }) else {
        unreachable!()
    };
    let mut offsets = Vec::new();
    let mut local = Vec::new();
    for p in &job.plan {
        let offset = p
            .remote_address()
            .checked_sub(rr.desc.addr)
            .ok_or_else(|| Error::invalid("remote offset"))?;
        offsets.push((offset, p.length() as u64));
        local.push((p.local_address() as usize, p.length() as usize));
    }
    let len = job.step.len as usize;
    let write = (!job.read).then(|| {
        let mut bytes = vec![0u8; len];
        // SAFETY: the active step pins all host extents.
        unsafe { copy_extents(&local, &[(bytes.as_mut_ptr() as usize, len)]) }
        Blob(bytes)
    });
    let (tx, response) = mpsc::channel();
    let req = job.conn.request(
        &Msg::MockCopy {
            id: rr.desc.id,
            offsets,
            write,
        },
        Box::new(move |r| drop(tx.send(r))),
    );
    Ok(Pending {
        req,
        response,
        start: Instant::now(),
        local,
    })
}
pub(super) fn poll(job: &Job, pending: &Pending) -> Result<bool> {
    let len = job.step.len as usize;
    let reply = match pending.response.try_recv() {
        Ok(v) => v?,
        Err(TryRecvError::Empty) if pending.start.elapsed() < Duration::from_secs(10) => {
            return Ok(false);
        }
        Err(_) => {
            job.conn.abandon(pending.req);
            return Err(Error::PeerUnreachable("mock copy timed out".into()));
        }
    };
    match reply {
        Reply::MockDone(Blob(bytes)) if job.read && bytes.len() == len => {
            // SAFETY: validated byte count and the active step owns the destination.
            unsafe { copy_extents(&[(bytes.as_ptr() as usize, len)], &pending.local) }
            Ok(true)
        }
        Reply::MockDone(Blob(bytes)) if !job.read && bytes.is_empty() => Ok(true),
        Reply::Err(e) => Err(e.error(job.conn.name())),
        _ => Err(Error::Io("bad mock response".into())),
    }
}

pub(crate) fn respond(
    core: &Core,
    conn: &Conn,
    id: u64,
    offsets: &[(u64, u64)],
    write: Option<Blob>,
) -> Result<Blob> {
    if !conn
        .net()
        .is_some_and(|p| p.rails.iter().all(|r| r.port.is_none()))
    {
        return Err(Error::Unsupported("mock rail required".into()));
    }
    let r = core
        .exported(id)
        .ok_or_else(|| Error::RegistrationInvalid("stale mock region".into()))?;
    r.allow_plain_export()?;
    let ptr = r
        .host_ptr()
        .ok_or_else(|| Error::invalid("expected host region"))? as usize;
    let mut extents = Vec::new();
    let mut len = 0u64;
    for &(offset, n) in offsets {
        if offset.checked_add(n).is_none_or(|e| e > r.len()) || n == 0 || n > (32 << 20) - len {
            return Err(Error::invalid("invalid mock span"));
        }
        len += n;
        extents.push((ptr + offset as usize, n as usize));
    }
    let n = len as usize;
    // SAFETY: r pins the entire validated range until the copy completes.
    if let Some(Blob(bytes)) = write {
        if bytes.len() != n {
            return Err(Error::invalid("invalid mock data length"));
        }
        unsafe { copy_extents(&[(bytes.as_ptr() as usize, n)], &extents) }
        Ok(Blob(Vec::new()))
    } else {
        let mut bytes = vec![0u8; n];
        unsafe { copy_extents(&extents, &[(bytes.as_mut_ptr() as usize, n)]) }
        Ok(Blob(bytes))
    }
}
