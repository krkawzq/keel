//! Shared reservations for components being loaded into a workspace.

use super::{Directory, NONE, Slot};
use crate::{KindId, PageKey};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct FillKey {
    pub page: PageKey,
    pub kind: KindId,
    pub pool: u32,
    pub payload: u64,
}

impl FillKey {
    pub(super) fn hash(self) -> u64 {
        let component = (u64::from(self.pool) << 16) | u64::from(self.kind.0);
        self.page.hash64()
            ^ self.payload.rotate_left(32)
            ^ component.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) enum FillState {
    Loading,
    Done,
    Failed,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Fill {
    pub key: FillKey,
    pub dst: u32,
    /// The ticket holds a reference until finish, even if the region failed.
    pub ticket: u32,
    pub holders: u32,
    pub state: FillState,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct FillItem {
    pub id: u32,
    pub page: u32,
}

#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) enum FillEntry {
    Live(Fill),
    Free(u32),
}

impl FillEntry {
    pub(super) fn live(&self) -> &Fill {
        let Self::Live(fill) = self else {
            unreachable!("fill reference points to a free record");
        };
        fill
    }

    fn live_mut(&mut self) -> &mut Fill {
        let Self::Live(fill) = self else {
            unreachable!("fill reference points to a free record");
        };
        fill
    }
}

impl Directory {
    pub(super) fn fill(&self, id: u32) -> &Fill {
        self.fills[id as usize].live()
    }

    pub(super) fn find_loading(&self, key: FillKey) -> Option<u32> {
        self.loading
            .find(key.hash(), |&id| self.fill(id).key == key)
            .copied()
    }

    pub(super) fn new_fill(&mut self, key: FillKey, page: u32, ticket: u32, reserved: u32) -> u32 {
        let candidates: smallvec::SmallVec<[u32; 2]> = self
            .copies(page)
            .filter(|&s| self.kind_of(s) == key.kind)
            .collect();
        for s in candidates {
            self.retain_reader(s);
            self.tickets[ticket as usize].sources.push(s);
        }
        let id = if self.free_fill == NONE {
            self.fills.len() as u32
        } else {
            self.free_fill
        };
        let dst = if reserved != NONE {
            self.entry_mut(reserved).set_state(Slot::Fill(id));
            reserved
        } else {
            self.alloc(key.pool, key.kind, Slot::Fill(id))
                .expect("room checked")
        };
        let entry = FillEntry::Live(Fill {
            key,
            dst,
            ticket,
            holders: 0,
            state: FillState::Loading,
        });
        if self.free_fill == NONE {
            self.fills.push(entry);
        } else {
            let FillEntry::Free(next) = std::mem::replace(&mut self.fills[id as usize], entry)
            else {
                unreachable!("fill free list points to a live record");
            };
            self.free_fill = next;
        }
        let fills = &self.fills;
        self.loading
            .insert_unique(key.hash(), id, |&i| fills[i as usize].live().key.hash());
        self.tickets[ticket as usize]
            .fills
            .push(FillItem { id, page });
        id
    }

    pub(super) fn hold_fill(&mut self, id: u32) {
        self.fills[id as usize].live_mut().holders += 1;
    }

    pub(super) fn release_fill(&mut self, id: u32) {
        self.fills[id as usize].live_mut().holders -= 1;
        self.collect_fill(id);
    }

    pub(super) fn invalidate_fill(&mut self, id: u32) {
        if self.fill(id).state == FillState::Loading {
            self.set_fill_result(id, FillState::Failed);
        }
    }

    fn set_fill_result(&mut self, id: u32, state: FillState) {
        let fill = self.fills[id as usize].live_mut();
        debug_assert_eq!(fill.state, FillState::Loading);
        let entry = self
            .loading
            .find_entry(fill.key.hash(), |&i| id == i)
            .expect("loading fill is indexed");
        entry.remove();
        fill.state = state;
    }

    pub(super) fn finish_fill(&mut self, FillItem { id, page }: FillItem, ok: bool) -> Option<u32> {
        let f = *self.fill(id);
        let mut target = None;
        if f.state == FillState::Loading {
            if ok && self.entry(f.dst).state() == Slot::Fill(id) {
                // The original page ID may have been recycled while the load ran.
                target = if self.page_live(page, f.key.page) {
                    Some(page)
                } else {
                    self.lookup(f.key.page)
                }
                .filter(|&p| self.span_mask == 0 || self.compatible_payload(p, f.dst));
            }
            if let Some(p) = target {
                self.attach(p, f.dst);
                self.entry_mut(f.dst).b = f.holders;
                self.set_fill_result(id, FillState::Done);
            } else {
                self.set_fill_result(id, FillState::Failed);
            }
        }
        self.fills[id as usize].live_mut().ticket = NONE;
        self.collect_fill(id);
        target
    }

    fn collect_fill(&mut self, id: u32) {
        let f = self.fill(id);
        if f.holders != 0 || f.ticket != NONE {
            return;
        }
        if f.state == FillState::Failed && self.entry(f.dst).state() == Slot::Fill(id) {
            self.release_slot(f.dst);
        }
        self.fills[id as usize] = FillEntry::Free(self.free_fill);
        self.free_fill = id;
    }
}
