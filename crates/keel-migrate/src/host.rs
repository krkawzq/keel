//! Model adapter for the live serving host.
use crate::{LaneCut, Offer, Seal, Transfer};
use std::collections::BTreeMap;
pub type Parts = BTreeMap<String, Vec<u8>>;
pub type Hello = Offer<Vec<u8>>;
pub trait HostProfile: Send + Sync {
    fn hello(&self) -> Result<Hello, String>;
    fn encoder(&self, transfer: Transfer) -> Result<Box<dyn Encoder>, String>;
    fn decoder(&self, transfer: Transfer, source: &Hello) -> Result<Box<dyn Decoder>, String>;
}
pub trait Encoder: Send {
    fn update(
        &mut self,
        parts: Parts,
        send: &mut dyn FnMut(Vec<u8>) -> Result<(), String>,
    ) -> Result<u64, String>;
    fn seal(&mut self, lanes: Vec<LaneCut>) -> Result<(Seal, Vec<u8>), String>;
}
pub trait Decoder: Send {
    /// Take fixed owner bytes once at the first complete checkpoint. They
    /// remain covered by the final root and must only enter an isolated B.
    fn fixed(&mut self) -> Result<Parts, String>;
    fn receive(&mut self, frame: &[u8]) -> Result<Option<u64>, String>;
    fn finish(self: Box<Self>, expected: &Seal) -> Result<Parts, String>;
}
