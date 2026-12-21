//! Linux microbenchmarks for the local mailbox and socket transports.

mod link;
mod raw;
mod support;

use std::error::Error;
use std::io;
use std::time::Duration;

use support::{Config, Mode};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const TIMEOUT: Duration = Duration::from_secs(10);

fn fail(message: impl Into<String>) -> Box<dyn Error + Send + Sync> {
    io::Error::other(message.into()).into()
}

fn main() -> Result<()> {
    let config: Config = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    config.validate()?;
    if config.mode == Mode::Rpc && config.body > 65536 && !config.uses_byte_value() {
        // Keep the large postcard values inline without using the default thread stack.
        return std::thread::Builder::new()
            .stack_size(32 << 20)
            .spawn(move || execute(config))?
            .join()
            .map_err(|_| fail("large RPC worker panicked"))?;
    }
    execute(config)
}

fn execute(config: Config) -> Result<()> {
    if let Some(cpus) = &config.child_cpus {
        support::pin(cpus[0])?;
        return if config.mode.is_raw() {
            raw::serve(&config)
        } else {
            link::serve(&config, cpus)
        };
    }

    let cpus = support::select_cpus(&config)?;
    config.print(&cpus);
    match config.mode {
        Mode::RawBlock | Mode::RawEpoll => raw::run(&config, &cpus),
        Mode::Local | Mode::Handoff | Mode::LocalRate => link::local(&config, &cpus),
        Mode::Rpc | Mode::Oneway | Mode::Stream => link::run(&config, &cpus),
    }
}
