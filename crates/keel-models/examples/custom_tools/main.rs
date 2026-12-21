//! A CPU-only example with explicit reasoning, JSON output and function calls.
mod deployment;
mod model;
mod output;

fn main() {
    keel_models::custom::serving::run::<deployment::Chat>()
}
