//! Linux subprocess adapter. Keep the process group leader waitable until
//! cleanup so its PID cannot be recycled before the group is signalled.
use super::*;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};

const LIMIT: usize = 16 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    status: HookOutcome,
}

struct Group(Child);

impl Drop for Group {
    fn drop(&mut self) {
        let pid = self.0.id() as libc::pid_t;
        // An embedding application may reap children elsewhere. Never signal
        // a group after losing ownership of its leader.
        if pid > 1 && exited(&self.0).is_ok() {
            // SAFETY: process_group(0) creates a private group with this PID.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
        let _ = self.0.wait();
    }
}

fn nonblocking(pipe: &impl AsRawFd) -> io::Result<()> {
    // SAFETY: the owned pipe remains open and no other users share this end.
    let result = unsafe { libc::fcntl(pipe.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) };
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn exited(child: &Child) -> io::Result<Option<bool>> {
    loop {
        // SAFETY: waitid initializes the status for this child, or leaves si_pid zero.
        unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            if libc::waitid(
                libc::P_PID,
                child.id(),
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            ) == 0
            {
                return Ok((info.si_pid() != 0)
                    .then(|| info.si_code == libc::CLD_EXITED && info.si_status() == 0));
            }
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

pub(super) fn invoke(
    cfg: &HookConfig,
    request: &impl Serialize,
    ctx: &HookContext<'_>,
) -> ResultCode {
    let Ok(mut input) = serde_json::to_vec(request) else {
        return ResultCode::InvalidResponse;
    };
    input.push(b'\n');
    let Some((program, args)) = cfg.command.split_first() else {
        return ResultCode::SpawnError;
    };
    let mut command = Command::new(program);
    command
        .args(args)
        .env_clear()
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    for name in &cfg.pass_env {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    if ctx.stop.load(Ordering::Acquire) {
        return ResultCode::Cancelled;
    }
    if Instant::now() >= ctx.deadline {
        return ResultCode::Timeout;
    }
    let Ok(child) = command.spawn() else {
        return ResultCode::SpawnError;
    };
    let mut group = Group(child);
    communicate(&mut group.0, &input, ctx).unwrap_or(ResultCode::IoError)
}

fn communicate(
    child: &mut Child,
    mut input: &[u8],
    ctx: &HookContext<'_>,
) -> io::Result<ResultCode> {
    let mut stdin = child.stdin.take();
    let mut stdout = child.stdout.take().unwrap();
    nonblocking(stdin.as_ref().unwrap())?;
    nonblocking(&stdout)?;
    let mut output = Vec::new();
    let mut buf = [0; 4096];
    while !ctx.cancelled() {
        if let Some(writer) = &mut stdin {
            match writer.write(input) {
                Ok(0) => return Ok(ResultCode::IoError),
                Ok(n) => {
                    input = &input[n..];
                    if input.is_empty() {
                        stdin.take();
                    }
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                    ) => {}
                Err(e) => return Err(e),
            }
        }
        let done = exited(child)?;
        match stdout.read(&mut buf) {
            Ok(n) if n > 0 => {
                if output.len() + n > LIMIT {
                    return Ok(ResultCode::OutputLimit);
                }
                output.extend_from_slice(&buf[..n]);
                continue;
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e),
        }
        if let Some(success) = done {
            if !success {
                return Ok(ResultCode::ExitFailure);
            }
            if !input.is_empty() {
                return Ok(ResultCode::IoError);
            }
            if output.iter().all(u8::is_ascii_whitespace) {
                return Ok(ResultCode::Success);
            }
            return Ok(match serde_json::from_slice::<Reply>(&output) {
                Ok(reply) => reply.status.into(),
                Err(_) => ResultCode::InvalidResponse,
            });
        }
        thread::sleep(Duration::from_millis(5));
    }
    Ok(ResultCode::Timeout)
}
