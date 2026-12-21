//! Optional HTTP(S) image transport with a bounded blocking-I/O pool.
use std::io::{self, Read};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_channel::oneshot;
use url::Url;

use crate::fetch::is_forbidden_ip_with_options;
use crate::{
    BoxFuture, FetchError, FetchOptions, Fetcher, Limits, Remote, validate_remote_url_with_options,
};

const MAX_REDIRECTS: usize = 4;

struct Job {
    url: String,
    options: FetchOptions,
    limit: usize,
    deadline: Instant,
    tx: oneshot::Sender<Result<Bytes, FetchError>>,
}

/// Use with a bounded fetch function. No proxy, credentials, cookies, automatic
/// redirects or transparent decompression. File IDs require a separate provider.
#[derive(Clone)]
pub struct HttpFetcher {
    jobs: mpsc::SyncSender<Job>,
    timeout: Duration,
}

impl HttpFetcher {
    pub fn new(workers: usize, timeout: Duration) -> io::Result<Self> {
        if workers == 0 || timeout.is_zero() || Instant::now().checked_add(timeout).is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid HTTP worker count or timeout",
            ));
        }
        let (jobs, rx) =
            mpsc::sync_channel::<Job>(workers.max(crate::DEFAULT_MAX_CONCURRENT_FETCHES));
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..workers {
            let rx = rx.clone();
            std::thread::Builder::new()
                .name(format!("media-http-{i}"))
                .spawn(move || {
                    loop {
                        let next = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                        let Ok(job) = next else { break };
                        let result = download(&job);
                        let _ = job.tx.send(result);
                    }
                })?;
        }
        Ok(Self { jobs, timeout })
    }
}

impl Fetcher for HttpFetcher {
    fn fetch<'a>(&'a self, source: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>> {
        self.fetch_bounded(source, Limits::default().max_image_bytes)
    }

    fn fetch_bounded<'a>(
        &'a self,
        source: &'a Remote,
        limit: usize,
    ) -> BoxFuture<'a, Result<Bytes, FetchError>> {
        self.fetch_with_policy(source, limit, FetchOptions::default())
    }

    fn fetch_with_policy<'a>(
        &'a self,
        source: &'a Remote,
        limit: usize,
        options: FetchOptions,
    ) -> BoxFuture<'a, Result<Bytes, FetchError>> {
        Box::pin(async move {
            let Remote::Url(url) = source else {
                return Err(FetchError);
            };
            if limit == 0 {
                return Err(FetchError);
            }
            let (tx, rx) = oneshot::channel();
            let deadline = Instant::now().checked_add(self.timeout).ok_or(FetchError)?;
            self.jobs
                .try_send(Job {
                    url: url.clone(),
                    options,
                    limit,
                    deadline,
                    tx,
                })
                .map_err(|_| FetchError)?;
            rx.await.map_err(|_| FetchError)?
        })
    }
}

impl Job {
    fn remaining(&self) -> Result<Duration, FetchError> {
        if self.tx.is_canceled() {
            return Err(FetchError);
        }
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or(FetchError)
    }
}

fn check_addresses(addresses: &[SocketAddr], options: FetchOptions) -> Result<(), FetchError> {
    if addresses.is_empty()
        || addresses.iter().any(|addr| {
            is_forbidden_ip_with_options(
                addr.ip(),
                options.allow_loopback,
                options.allow_private_ips,
            )
        })
    {
        return Err(FetchError);
    }
    Ok(())
}

fn download(job: &Job) -> Result<Bytes, FetchError> {
    validate_remote_url_with_options(&job.url, job.options).map_err(|_| FetchError)?;
    let mut url = Url::parse(&job.url).map_err(|_| FetchError)?;
    for hop in 0..=MAX_REDIRECTS {
        job.remaining()?;
        validate_remote_url_with_options(url.as_str(), job.options).map_err(|_| FetchError)?;
        if !url.username().is_empty() || url.password().is_some() {
            return Err(FetchError);
        }
        let addresses = url.socket_addrs(|| None).map_err(|_| FetchError)?;
        check_addresses(&addresses, job.options)?;
        // Pin TCP to this checked answer while retaining the original Host and TLS name.
        let remaining = job.remaining()?;
        let agent = ureq::AgentBuilder::new()
            .try_proxy_from_env(false)
            .redirects(0)
            .max_idle_connections(0)
            .timeout_connect(remaining)
            .timeout(remaining)
            .resolver(move |_: &str| Ok(addresses.clone()))
            .build();
        let response = agent
            .request_url("GET", &url)
            .set("Accept-Encoding", "identity")
            .call()
            .map_err(|_| FetchError)?;
        match response.status() {
            200 => return read_image(response, job),
            301 | 302 | 303 | 307 | 308 if hop < MAX_REDIRECTS => {
                let next = url
                    .join(response.header("Location").ok_or(FetchError)?)
                    .map_err(|_| FetchError)?;
                if url.scheme() == "https" && next.scheme() != "https" {
                    return Err(FetchError);
                }
                url = next;
            }
            _ => return Err(FetchError),
        }
    }
    Err(FetchError)
}

fn read_image(response: ureq::Response, job: &Job) -> Result<Bytes, FetchError> {
    if response
        .all("Content-Encoding")
        .iter()
        .any(|s| !s.eq_ignore_ascii_case("identity"))
    {
        return Err(FetchError);
    }
    let declared = match response.all("Content-Length").as_slice() {
        [] => None,
        [value] if response.header("Transfer-Encoding").is_none() => {
            let size = value.parse::<usize>().map_err(|_| FetchError)?;
            if size > job.limit {
                return Err(FetchError);
            }
            Some(size)
        }
        _ => return Err(FetchError),
    };
    let mut reader = response.into_reader();
    let mut data = Vec::with_capacity(declared.unwrap_or(0).min(65536));
    let mut buf = [0u8; 16384];
    loop {
        job.remaining()?;
        let left = job.limit - data.len();
        let n = buf.len().min(left.saturating_add(1));
        let read = reader.read(&mut buf[..n]).map_err(|_| FetchError)?;
        if read == 0 {
            break;
        }
        if read > left {
            return Err(FetchError);
        }
        data.extend_from_slice(&buf[..read]);
    }
    if data.is_empty() || declared.is_some_and(|n| n != data.len()) {
        return Err(FetchError);
    }
    Ok(data.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    fn loopback() -> FetchOptions {
        FetchOptions {
            allow_loopback: true,
            ..FetchOptions::default()
        }
    }

    #[test]
    fn dns_requires_every_answer_to_be_permitted() {
        let public = "93.184.216.34:443".parse().unwrap();
        let private = "10.0.0.2:443".parse().unwrap();
        let local = "127.0.0.1:443".parse().unwrap();
        assert!(check_addresses(&[], loopback()).is_err());
        assert!(check_addresses(&[public], FetchOptions::default()).is_ok());
        assert!(check_addresses(&[public, local], FetchOptions::default()).is_err());
        assert!(check_addresses(&[local, private], loopback()).is_err());
        for addr in ["[64:ff9b::a00:1]:80", "[::ffff:10.0.0.2]:80"] {
            assert!(check_addresses(&[addr.parse().unwrap()], loopback()).is_err());
        }
    }

    fn fetch(responses: Vec<&'static str>, limit: usize) -> Result<Bytes, FetchError> {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let source = Remote::Url(format!("http://{}/start", server.local_addr().unwrap()));
        let worker = std::thread::spawn(move || {
            for response in responses {
                let (mut socket, _) = server.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                for line in BufReader::new(&socket).lines() {
                    if line.unwrap().is_empty() {
                        break;
                    }
                }
                socket.write_all(response.as_bytes()).unwrap();
            }
        });
        let client = HttpFetcher::new(1, Duration::from_secs(3)).unwrap();
        let mut fut = client.fetch_with_policy(&source, limit, loopback());
        let start = Instant::now();
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let result = loop {
            if let std::task::Poll::Ready(done) = fut.as_mut().poll(&mut cx) {
                break done;
            }
            assert!(start.elapsed() < Duration::from_secs(4));
            std::thread::sleep(Duration::from_millis(1));
        };
        worker.join().unwrap();
        result
    }

    #[test]
    fn redirects_and_body_limits_are_enforced_on_the_socket() {
        const REDIRECT: &str =
            "HTTP/1.1 302 Found\r\nLocation: /image\r\nContent-Length: 0\r\n\r\n";
        const OK: &str = "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc";
        assert_eq!(fetch(vec![REDIRECT, OK], 3).unwrap(), &b"abc"[..]);
        assert!(fetch(vec![REDIRECT; MAX_REDIRECTS + 1], 3).is_err());
        for response in [
            "HTTP/1.1 302 Found\r\nLocation: http://10.0.0.2:80/\r\n\r\n",
            "HTTP/1.1 302 Found\r\nLocation: file:///unavailable\r\n\r\n",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n0\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\na",
            "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nabcd",
        ] {
            assert!(fetch(vec![response], 3).is_err());
        }
    }
}
