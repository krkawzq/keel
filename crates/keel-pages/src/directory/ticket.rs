//! Two-phase operations: migration targets and references to shared loads.

use smallvec::SmallVec;

use super::fill::FillItem;
use super::{Directory, MOVING, NONE};
use crate::{Error, Result, Ticket};

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Item {
    pub(super) page: u32,
    pub(super) src: u32,
    pub(super) dst: u32,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) enum TicketKind {
    #[default]
    Load,
    /// A single segment in deepest-first order, even if split before completion.
    Reclaim,
    /// Physical slot order, possibly spanning independent branches.
    Evacuate,
    /// Retain the source and publish an additional persistent copy.
    Replicate,
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct TicketRec {
    pub(super) generation: u32,
    pub(super) live: bool,
    pub(super) joinable: bool,
    pub(super) kind: TicketKind,
    pub(super) from: u32,
    pub(super) to: u32,
    pub(super) items: Vec<Item>,
    pub(super) fills: Vec<FillItem>,
    /// Pin every source candidate until the caller binds a concrete plan.
    pub(super) sources: Vec<u32>,
}

impl Directory {
    /// Outstanding physical access to a frozen region, including sources
    /// retained for loads issued by another node.
    pub fn region_in_use(&self, region: crate::RegionId) -> bool {
        let touches = |slot: u32| slot != NONE && self.region_of(slot) == region.0;
        self.tickets.iter().any(|t| {
            t.live
                && (t.items.iter().any(|i| touches(i.src) || touches(i.dst))
                    || t.sources.iter().any(|&s| touches(s))
                    || t.fills.iter().any(|f| touches(self.fill(f.id).dst)))
        }) || self
            .pins
            .iter()
            .any(|pin| pin.fork_readers.iter().any(|&slot| touches(slot)))
            || self.frontiers.region_in_use(region)
            || self.catalog.reading_region(region)
    }

    pub(super) fn new_ticket(&mut self, kind: TicketKind, from: u32, to: u32) -> u32 {
        let t = super::issue_index(&mut self.tickets, &mut self.free_ticket, |record| {
            record.generation
        });
        let rec = &mut self.tickets[t as usize];
        rec.generation += 1;
        rec.live = true;
        rec.joinable = true;
        rec.kind = kind;
        rec.from = from;
        rec.to = to;
        self.pools[to as usize].incoming_tickets += 1;
        rec.items.clear();
        t
    }

    pub(super) fn ticket_id(&self, t: u32) -> Ticket {
        Ticket((u64::from(self.tickets[t as usize].generation) << 32) | u64::from(t))
    }

    pub(super) fn push_item(&mut self, t: u32, page: u32, src: u32, dst: u32) {
        self.tickets[t as usize].items.push(Item { page, src, dst });
    }

    pub(super) fn ticket_idx(&self, id: Ticket) -> Result<u32> {
        let idx = id.0 as u32;
        match self.tickets.get(idx as usize) {
            Some(t) if t.live && t.generation == (id.0 >> 32) as u32 => Ok(idx),
            _ => Err(Error::UnknownTicket),
        }
    }

    /// Prevent new dependants on a transfer whose owner may cancel it.
    /// Existing holders and physical grants are untouched. A successful
    /// finish still publishes the copy for ordinary workspace hits.
    pub fn close_load_to_joiners(&mut self, ticket: Ticket) -> Result<()> {
        let t = self.ticket_idx(ticket)? as usize;
        if self.tickets[t].kind != TicketKind::Load {
            return Err(Error::UnknownTicket);
        }
        self.tickets[t].joinable = false;
        Ok(())
    }

    /// Stop sharing a cancelled load without releasing any physical grants.
    /// Existing waiters observe failure immediately. The transfer owner must
    /// still call [`Self::finish`] after fencing every read and write.
    pub fn invalidate_load(&mut self, ticket: Ticket) -> Result<()> {
        let t = self.ticket_idx(ticket)? as usize;
        if self.tickets[t].kind != TicketKind::Load {
            return Err(Error::UnknownTicket);
        }
        for i in 0..self.tickets[t].fills.len() {
            self.invalidate_fill(self.tickets[t].fills[i].id);
        }
        Ok(())
    }

    /// Narrow an admission snapshot to one physical source per fill, before
    /// the first transfer is submitted. A caller that omits this step keeps
    /// the entire snapshot pinned until completion. Selections are unordered.
    pub fn bind_load_sources(
        &mut self,
        ticket: Ticket,
        slots: impl IntoIterator<Item = crate::SlotId>,
    ) -> Result<()> {
        let t = self.ticket_idx(ticket)? as usize;
        let rec = &self.tickets[t];
        if rec.kind != TicketKind::Load {
            return Err(Error::UnknownTicket);
        }
        let mut selected: SmallVec<[u32; 32]> = slots
            .into_iter()
            .map(|s| self.slot_num(s).ok_or(Error::NotCached))
            .collect::<Result<_>>()?;
        selected.sort_unstable();
        selected.dedup();
        let has_selected = |s: u32| selected.binary_search(&s).is_ok();
        if (self.draining_extents != 0 && selected.iter().any(|&s| self.excluded(s)))
            || selected.len() != rec.fills.len()
            || rec.sources.iter().filter(|&&s| has_selected(s)).count() != selected.len()
            || !rec.fills.iter().all(|item| {
                let fill = self.fill(item.id);
                fill.state == super::fill::FillState::Loading
                    && self.page_live(item.page, fill.key.page)
                    && self
                        .copies(item.page)
                        .any(|s| self.kind_of(s) == fill.key.kind && has_selected(s))
            })
        {
            return Err(Error::NotCached);
        }
        let mut sources = std::mem::take(&mut self.tickets[t].sources);
        sources.retain(|&s| {
            let keep = has_selected(s);
            if !keep {
                self.release_reader(s);
            }
            keep
        });
        self.tickets[t].sources = sources;
        Ok(())
    }

    /// The node containing `page`, given the node of a deeper page on the
    /// same chain (or [`NONE`]).
    fn climb(&self, mut n: u32, page: u32) -> u32 {
        if n == NONE {
            return self.node_of_page(page);
        }
        let depth = self.pages[page as usize].depth;
        while depth <= self.nodes[n as usize].start {
            n = self.nodes[n as usize].parent;
        }
        n
    }

    /// Completes a ticket. With `ok`, every target that is still valid
    /// becomes a copy of its page, and moved-out sources are freed. Without
    /// it, migration targets are released and sources stay where they were.
    /// A failed load releases its target once the last holder releases it.
    ///
    /// Each item is checked against the current slot states, so items whose
    /// page was unregistered or whose region failed only give their target
    /// back. A ticket finishes once; later calls with it return
    /// [`Error::UnknownTicket`] and change nothing.
    ///
    /// Retired sources are returned when the last physical reader finishes.
    pub fn finish(&mut self, ticket: Ticket, ok: bool) -> Result<()> {
        self.finish_checked(ticket, ok).map(|_| ())
    }

    /// A successful transport may still have lost a destination, page or
    /// source ownership. Report whether every requested copy committed.
    pub fn finish_checked(&mut self, ticket: Ticket, ok: bool) -> Result<bool> {
        let t = self.ticket_idx(ticket)?;
        let ready;
        let rec = &mut self.tickets[t as usize];
        let (from, to) = (rec.from, rec.to);
        if rec.kind == TicketKind::Load {
            let mut fills = std::mem::take(&mut rec.fills);
            let mut sources = std::mem::take(&mut rec.sources);
            ready = self.finish_load(&fills, ok, to);
            for src in sources.drain(..) {
                self.release_reader(src);
            }
            self.tickets[t as usize].sources = sources;
            fills.clear();
            self.tickets[t as usize].fills = fills;
        } else {
            let mut items = std::mem::take(&mut rec.items);
            ready = self.finish_move(t, &items, ok, from, to);
            items.clear();
            self.tickets[t as usize].items = items;
        }
        self.tickets[t as usize].live = false;
        self.pools[to as usize].incoming_tickets -= 1;
        super::recycle_index(
            &mut self.free_ticket,
            t,
            self.tickets[t as usize].generation,
        );
        if !ready && keel_observability::enabled() {
            let kind = match self.tickets[t as usize].kind {
                TicketKind::Load => "load",
                TicketKind::Reclaim => "reclaim",
                TicketKind::Evacuate => "evacuate",
                TicketKind::Replicate => "replicate",
            };
            keel_observability::count("kv_ticket_failures_total", 1);
            keel_observability::Event::new("pages", "kv.ticket_failed")
                .num("ticket", ticket.0)
                .label("kind", kind)
                .label(
                    "error_code",
                    if ok {
                        "ownership_changed"
                    } else {
                        "copy_not_confirmed"
                    },
                )
                .warn()
                .emit();
        }
        Ok(ready)
    }

    fn finish_load(&mut self, fills: &[FillItem], ok: bool, w: u32) -> bool {
        let mut ready = ok;
        let mut node = NONE;
        let mut touched: SmallVec<[u32; 8]> = SmallVec::new();
        let mut published = SmallVec::<[(u32, u32); 8]>::new();
        for &item in fills {
            let dst = self.fill(item.id).dst;
            if let Some(page) = self.finish_fill(item, ok) {
                published.push((page, dst));
                node = self.climb(node, page);
                if touched.last() != Some(&node) {
                    touched.push(node);
                }
            } else {
                ready = false;
            }
        }
        // Loads walk the lease from leaf to root. Extend the local path
        // in prefix order once every component has reached a terminal state.
        for &(page, dst) in published.iter().rev() {
            self.remember_resident(page, dst);
        }
        for n in touched {
            self.place_member(n, w);
        }
        ready
    }

    fn finish_move(&mut self, t: u32, items: &[Item], ok: bool, p: u32, q: u32) -> bool {
        let mut committed = ok;
        let copy = self.tickets[t as usize].kind == TicketKind::Replicate;
        let mut touched: SmallVec<[(u32, u32); 8]> = SmallVec::new();
        fn note(touched: &mut SmallVec<[(u32, u32); 8]>, n: u32, pool: u32) {
            if !touched.contains(&(n, pool)) {
                touched.push((n, pool));
            }
        }
        let ordered = self.tickets[t as usize].kind == TicketKind::Reclaim;
        let mut node = NONE;
        for it in items {
            let dst_mine = self.entry(it.dst).owned_by_ticket(t);
            if self.entry(it.src).tag() != MOVING {
                committed = false;
                if dst_mine {
                    self.release_slot(it.dst);
                }
                self.release_reader(it.src);
                continue;
            }
            node = if ordered {
                self.climb(node, it.page)
            } else {
                self.node_of_page(it.page)
            };
            // With just the move's own read and no implicit lease, replace
            // the exact source in place. release_slot also retires its evac charge.
            let src = *self.entry(it.src);
            if copy || self.backups.contains(&it.src) {
                self.clear_evac(it.src);
                if ok && dst_mine && (src.is_owner() || self.backups.contains(&it.src)) {
                    self.publish_copy(it.page, it.dst, true);
                    if !copy {
                        self.forget_backup(it.src);
                    }
                    note(&mut touched, node, q);
                } else {
                    committed = false;
                    if dst_mine {
                        self.release_slot(it.dst);
                    }
                }
                self.release_reader(it.src);
                if self.entry(it.src).stationary_copy() {
                    note(&mut touched, node, p);
                }
                continue;
            }
            if ok
                && dst_mine
                && src.is_owner()
                && src.b == 1
                && self.pools[src.pool() as usize].inline_reader.is_none()
                && let Some(copy) = self.pages[it.page as usize]
                    .copies
                    .iter_mut()
                    .find(|s| **s == it.src)
            {
                *copy = it.dst;
                self.bump_mutation();
                self.forget_resident(it.page, it.src);
                self.remember_resident(it.page, it.dst);
                self.entry_mut(it.dst).set_state(super::Slot::Holds {
                    page: it.page,
                    moving: false,
                });
                self.entry_mut(it.src).b = 0;
                self.release_slot(it.src);
                note(&mut touched, node, q);
                continue;
            }
            self.clear_evac(it.src);
            // A concurrent promotion or seal takes precedence over a delayed
            // eviction. Never let a stale move retake ownership.
            if ok && dst_mine && self.entry(it.src).is_owner() {
                self.attach(it.page, it.dst);
                note(&mut touched, node, q);
            } else {
                committed = false;
                if dst_mine {
                    self.release_slot(it.dst);
                }
            }
            self.release_reader(it.src);
            if self.entry(it.src).stationary_copy() {
                note(&mut touched, node, p);
            }
        }
        for (n, pool) in touched {
            self.place_member(n, pool);
        }
        committed
    }
}
