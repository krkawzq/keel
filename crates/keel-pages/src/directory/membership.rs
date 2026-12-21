//! Physical recency is per (segment, pool). A member survives parking
//! and pinning. Only removal from the pool returns its ID to the slab.
use super::*;

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Member {
    pub node: u32,
    pub pool: u32,
    pub state: MemberState,
    pub links: Links,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) enum MemberState {
    Off,
    Chain,
    Parked,
}

impl Directory {
    pub(super) fn member_node(&self, id: u32) -> u32 {
        if id == NONE {
            NONE
        } else {
            self.members[id as usize].node
        }
    }

    pub(super) fn member(&self, n: u32, pool: u32) -> Option<u32> {
        self.nodes[n as usize]
            .members
            .iter()
            .copied()
            .find(|&id| self.members[id as usize].pool == pool)
    }

    pub(super) fn relink_member(&mut self, id: u32, state: MemberState, front: bool) {
        self.unlink_member(id);
        self.link_member(id, state, front);
    }

    pub(super) fn link_member(&mut self, id: u32, state: MemberState, front: bool) {
        let m = &mut self.members[id as usize];
        debug_assert_eq!(m.state, MemberState::Off);
        m.state = state;
        self.pools[m.pool as usize]
            .list_mut(state)
            .insert(&mut self.members, id, front, |r| &mut r.links);
    }

    fn unlink_member(&mut self, id: u32) {
        let m = &mut self.members[id as usize];
        let state = std::mem::replace(&mut m.state, MemberState::Off);
        if state != MemberState::Off {
            let pool = &mut self.pools[m.pool as usize];
            if pool.reclaim_cursor == id {
                pool.reclaim_cursor = if state == MemberState::Parked && m.links.prev == NONE {
                    pool.chain.tail
                } else {
                    m.links.prev
                };
            }
            pool.list_mut(state)
                .remove(&mut self.members, id, |r| &mut r.links);
        }
    }

    pub(super) fn ensure_member(&mut self, n: u32, pool: u32) -> u32 {
        self.member(n, pool)
            .unwrap_or_else(|| self.add_member(n, pool))
    }

    /// A fresh segment or a unique (segment, pool) pair from a restore pass.
    pub(super) fn add_member(&mut self, n: u32, pool: u32) -> u32 {
        debug_assert!(self.member(n, pool).is_none());
        let member = Member {
            node: n,
            pool,
            state: MemberState::Off,
            links: Links::EMPTY,
        };
        let id = if self.free_member == NONE {
            let id = self.members.len() as u32;
            assert_ne!(id, NONE);
            self.members.push(member);
            id
        } else {
            let id = self.free_member;
            self.free_member = self.members[id as usize].links.next;
            self.members[id as usize] = member;
            id
        };
        self.nodes[n as usize].members.push(id);
        id
    }

    pub(super) fn remove_member(&mut self, n: u32, pool: u32) {
        if let Some(i) = self.nodes[n as usize]
            .members
            .iter()
            .position(|&id| self.members[id as usize].pool == pool)
        {
            let id = self.nodes[n as usize].members.swap_remove(i);
            self.free_membership(id);
        }
    }

    pub(super) fn free_membership(&mut self, id: u32) {
        self.unlink_member(id);
        let m = &mut self.members[id as usize];
        m.node = NONE;
        m.links.next = self.free_member;
        self.free_member = id;
    }

    /// A merged segment inherits the parent's more recent position in
    /// every shared pool. Transferring the ID preserves both neighbours.
    pub(super) fn merge_members(&mut self, parent: u32, child: u32) {
        for id in std::mem::take(&mut self.nodes[parent as usize].members) {
            self.remove_member(child, self.members[id as usize].pool);
            self.members[id as usize].node = child;
            self.nodes[child as usize].members.push(id);
        }
    }

    pub(super) fn touch_member(&mut self, id: u32) {
        let Member { node, pool, .. } = self.members[id as usize];
        self.relink_member(id, MemberState::Chain, true);
        let mut a = self.nodes[node as usize].parent;
        while a != ROOT {
            if let Some(id) = self.member(a, pool)
                && self.members[id as usize].state != MemberState::Off
            {
                self.relink_member(id, MemberState::Chain, true);
            }
            a = self.nodes[a as usize].parent;
        }
    }

    pub(super) fn place_member(&mut self, n: u32, pool: u32) {
        let id = self.ensure_member(n, pool);
        if self.nodes[n as usize].pins == 0 {
            self.touch_member(id);
        }
    }

    pub(super) fn pin(&mut self, n: u32) {
        if self.nodes[n as usize].pins == 0 {
            for i in 0..self.nodes[n as usize].members.len() {
                self.unlink_member(self.nodes[n as usize].members[i]);
            }
        }
        self.nodes[n as usize].pins += 1;
    }

    /// Callers unpin deepest first to keep ancestors ahead of descendants.
    pub(super) fn unpin(&mut self, n: u32) {
        self.nodes[n as usize].pins -= 1;
        if self.nodes[n as usize].pins == 0 {
            for i in 0..self.nodes[n as usize].members.len() {
                self.link_member(self.nodes[n as usize].members[i], MemberState::Chain, true);
            }
        }
    }
}
