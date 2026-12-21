use std::io;

pub(crate) fn validate(cpus: &[usize]) -> io::Result<()> {
    if cpus.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "empty CPU mask",
        ));
    }
    #[cfg(target_os = "linux")]
    {
        if cpus.iter().any(|&cpu| cpu >= libc::CPU_SETSIZE as usize) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CPU index exceeds CPU_SETSIZE",
            ));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    Err(io::Error::new(io::ErrorKind::Unsupported, "requires Linux"))
}

#[cfg(target_os = "linux")]
pub(crate) fn bind(cpus: &[usize]) -> io::Result<()> {
    // SAFETY: validate checked the indices, and the kernel receives a mask of its declared size.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        for &cpu in cpus {
            libc::CPU_SET(cpu, &mut mask);
        }
        let size = std::mem::size_of_val(&mask);
        if libc::sched_setaffinity(0, size, &mask) != 0
            || libc::sched_getaffinity(0, size, &mut mask) != 0
        {
            return Err(io::Error::last_os_error());
        }
        if cpus.iter().any(|&cpu| !libc::CPU_ISSET(cpu, &mask)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "configured CPUs are outside the worker's allowed mask",
            ));
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn bind(cpus: &[usize]) -> io::Result<()> {
    validate(cpus)
}
