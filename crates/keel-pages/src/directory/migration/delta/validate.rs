//! Validate the changed graph against a previously checked base. Include
//! incoming references from both cuts so removing an owner cannot strand a
//! reader, segment edge, replica, or intrusive list link.
use super::*;

macro_rules! require {
    ($test:expr, $why:literal) => {
        if !($test) {
            return Err($why.into());
        }
    };
}

// These allocators only pop and push at the head. The part of each stack
// below the touched indices must remain exactly the same at both cuts.
fn suffix(mut head: u32, links: impl Iterator<Item = (u32, u32)>) -> Result<u32, String> {
    let mut links: HashMap<_, _> = links.collect();
    while let Some(next) = links.remove(&head) {
        head = next;
    }
    require!(links.is_empty(), "disconnected directory free list");
    Ok(head)
}

fn spill_next(s: &Spill) -> Option<u32> {
    match s {
        Spill::Free(next) => Some(*next),
        Spill::Copies(_) => None,
    }
}

fn check_stacks(d: &Directory, p: &Patch) -> Result<(), String> {
    macro_rules! stack {
        ($rows:expr, $head:expr, $after:expr, $patch:expr, $next:expr, $new:expr) => {{
            let before = suffix(
                $head,
                $patch.iter().filter_map(|(id, _)| {
                    $rows
                        .get(*id as usize)
                        .and_then($next)
                        .map(|next| (*id, next))
                }),
            )?;
            let after = suffix(
                $after,
                $patch
                    .iter()
                    .filter_map(|(id, row)| ($new)(row).map(|next| (*id, next))),
            )?;
            require!(before == after, "directory free list suffix changed");
        }};
    }
    let page = |a: &Page| (a.depth == 0).then_some(a.prev);
    let node = |n: &Node| (!n.live).then_some(n.parent);
    let member = |m: &Member| (m.node == NONE).then_some(m.links.next);
    stack!(
        d.pages,
        d.free_page,
        p.state.free_page,
        p.pages,
        page,
        |r: &(Page, u64, u64)| page(&r.0)
    );
    stack!(d.nodes, d.nodes.free, p.free_node, p.nodes, node, node);
    stack!(
        d.members,
        d.free_member,
        p.state.free_member,
        p.members,
        member,
        member
    );
    stack!(
        d.spill,
        d.free_spill,
        p.state.free_spill,
        p.spill,
        spill_next,
        spill_next
    );
    Ok(())
}

pub(super) struct Affected {
    pub(super) nodes: Vec<u32>,
    segments: HashSet<u32>,
    pages: HashSet<u32>,
    members: HashSet<u32>,
    slots: HashSet<u32>,
}

impl Affected {
    pub(super) fn prepare(d: &Directory, p: &Patch) -> Result<Self, String> {
        check_stacks(d, p)?;
        check_quota(d, p)?;
        let mut a = Self {
            nodes: p.nodes.iter().map(|row| row.0).collect(),
            segments: HashSet::from([ROOT]),
            pages: HashSet::new(),
            members: HashSet::new(),
            slots: HashSet::new(),
        };
        let mut count = i64::from(d.nodes.count);
        for &(id, ref new) in &p.nodes {
            a.segments.insert(id);
            if let Some(n) = d.nodes.get(id as usize).filter(|n| n.live) {
                count -= 1;
                a.segments.insert(n.parent);
                a.members.extend(&n.members);
                a.pages.extend([n.first, n.end]);
            }
            if new.live {
                count += 1;
                a.segments.insert(new.parent);
                a.pages.extend([new.first, new.end]);
                a.members.extend(&new.members);
            }
        }
        require!(count == i64::from(p.node_count), "segment count mismatch");
        for &(id, ref row) in &p.pages {
            a.pages.insert(id);
            if let Some(old) = d.pages.get(id as usize).filter(|pg| pg.depth > 0) {
                a.pages.extend([old.prev, old.next()]);
                a.segments.insert(old.end_of());
                a.slots.extend(d.copies(id));
            }
            if row.0.depth > 0 {
                a.pages.extend([row.0.prev, row.0.next()]);
                a.segments.insert(row.0.end_of());
            }
        }
        let mut lengths: Vec<_> = d
            .pools
            .iter()
            .map(|p| [i64::from(p.chain.len), i64::from(p.parked.len)])
            .collect();
        for &(id, ref new) in &p.members {
            a.members.insert(id);
            for (member, sign) in [(d.members.get(id as usize), -1), (Some(new), 1)] {
                if let Some(member) = member
                    && member.node != NONE
                    && member.state != MemberState::Off
                {
                    let parked = usize::from(member.state == MemberState::Parked);
                    lengths[member.pool as usize][parked] += sign;
                }
            }
            for m in d.members.get(id as usize).into_iter().chain([new]) {
                if m.node != NONE {
                    a.members.extend([m.links.prev, m.links.next]);
                    a.segments.insert(m.node);
                }
            }
        }
        for (lengths, pool) in lengths.into_iter().zip(&p.state.pools) {
            require!(
                lengths == [i64::from(pool.chain.len), i64::from(pool.parked.len)],
                "pool chain length mismatch"
            );
        }
        for &(s, e) in &p.slots {
            a.slots.insert(s);
            for entry in [*d.entry(s), e] {
                if let Slot::Holds { page, .. } = entry.state() {
                    a.pages.insert(page);
                }
            }
        }
        for &(id, ref new) in &p.spill {
            for item in d.spill.get(id as usize).into_iter().chain([new]) {
                if let Spill::Copies(copies) = item {
                    require!(!copies.is_empty(), "empty replica spill");
                    a.slots.extend(copies);
                }
            }
        }
        a.include_grants(d)?;
        Ok(a)
    }

    fn include_grants(&mut self, d: &Directory) -> Result<HashMap<u32, u32>, String> {
        let mut readers = HashMap::<u32, u32>::new();
        let moving = d.count_readers(|s| {
            let count = readers.entry(s).or_default();
            *count = count.checked_add(1).ok_or("reader overflow")?;
            Ok(())
        })?;
        for &s in readers.keys() {
            if d.entry(s).tag() == MOVING && !moving.contains(&s) {
                return Err("moving slot missing ticket".into());
            }
        }
        self.slots.extend(readers.keys());
        self.slots.extend(&d.backups);
        for lease in d.leases.iter().filter(|l| l.live) {
            if !lease.broken {
                self.segments.insert(lease.node);
            }
            for &slot in lease.tables.iter().flatten().chain(&lease.private) {
                self.slots
                    .insert(d.slot_num(slot).ok_or("invalid lease slot")?);
            }
        }
        for pin in d.pins.iter().filter(|p| p.live && !p.broken) {
            self.segments.insert(pin.node);
        }
        for t in d.tickets.iter().filter(|t| t.live) {
            self.slots.extend(t.items.iter().map(|item| item.dst));
        }
        for entry in &d.fills {
            if let fill::FillEntry::Live(f) = entry {
                self.slots.insert(f.dst);
            }
        }
        Ok(readers)
    }

    pub(super) fn validate(mut self, d: &Directory) -> Result<(), String> {
        require!(
            d.table.len() == d.page_count as usize,
            "delta page count mismatch"
        );
        for &id in &self.pages {
            if id == NONE {
                continue;
            }
            let i = id as usize;
            let page = &d.pages[i];
            let generation = d.page_incarnations[i];
            let parent = d.page_parent_incarnations[i];
            if page.depth == 0 {
                require!(
                    generation == 0
                        && parent == 0
                        && page.copies.iter().all(|&s| s == NONE)
                        && page.more == NONE,
                    "invalid free page"
                );
                continue;
            }
            require!(
                generation != 0 && generation < d.next_incarnation,
                "invalid page generation"
            );
            let ancestor = if page.prev == NONE {
                require!(page.depth == 1 && parent == 0, "invalid first page");
                ROOT
            } else {
                let prev = &d.pages[page.prev as usize];
                require!(
                    parent != 0
                        && parent == d.page_incarnations[page.prev as usize]
                        && prev.depth.checked_add(1) == Some(page.depth),
                    "invalid page parent"
                );
                prev.end_of()
            };
            if ancestor != NONE {
                let child = d.nodes[ancestor as usize]
                    .children
                    .get(page.key())
                    .ok_or("missing child edge")?;
                require!(d.nodes[child as usize].first == id, "wrong child edge");
            } else {
                require!(
                    d.pages[page.prev as usize].next() == id,
                    "broken page predecessor"
                );
            }
            if page.next() != NONE {
                let next = &d.pages[page.next() as usize];
                require!(
                    next.prev == id
                        && page.depth.checked_add(1) == Some(next.depth)
                        && d.page_parent_incarnations[page.next() as usize] == generation,
                    "broken page successor"
                );
            } else {
                let node = &d.nodes[page.end_of() as usize];
                require!(node.live && node.end == id, "invalid segment end");
            }
            require!(
                page.copies[0] != NONE
                    && !page.copies.windows(2).any(|p| p[0] == NONE && p[1] != NONE)
                    && (page.more == NONE
                        || page.inline_copies().len() == page.copies.len()
                            && !d.extra_copies(page.more).is_empty()),
                "invalid inline copies"
            );
            d.check_page_copies(id)?;
        }
        let readers = self.include_grants(d)?;
        // Check both directions without re-scanning a long lease table or
        // ticket for each individual destination.
        let mut writers = HashSet::new();
        for (id, lease) in d.leases.iter().enumerate().filter(|(_, l)| l.live) {
            for &slot in lease
                .tables
                .iter()
                .flat_map(|t| &t[lease.depth as usize..])
                .chain(&lease.private)
            {
                let s = d.slot_num(slot).ok_or("invalid write slot")?;
                let e = d.entry(s);
                require!(
                    (lease.broken && e.tag() == DEAD)
                        || (e.owned_by_lease(id as u32)
                            && e.pool() == lease.workspace
                            && writers.insert(s)),
                    "invalid lease writer"
                );
            }
        }
        d.check_ticket_slots()?;
        for ticket in d.tickets.iter().filter(|t| t.live) {
            for item in &ticket.items {
                require!(writers.insert(item.dst), "duplicate ticket writer");
            }
        }
        for &s in &self.slots {
            let e = d.checked_entry(s).ok_or("delta slot outside region")?;
            match e.state() {
                Slot::Lease(_) | Slot::Ticket(_) => {
                    require!(writers.contains(&s), "unlisted slot writer")
                }
                Slot::Free | Slot::Dead => {}
                _ => d.check_occupied(s, e)?,
            }
            if matches!(e.tag(), HOLDS | MOVING | RETIRED) {
                require!(
                    e.b == readers.get(&s).copied().unwrap_or(0),
                    "delta reader mismatch"
                );
            }
            if d.backups.contains(&s) {
                require!(
                    !e.is_owner() && matches!(e.state(), Slot::Holds { .. }),
                    "orphan backup"
                );
            }
        }
        self.segments.remove(&NONE);
        for &id in &self.segments {
            let n = &d.nodes[id as usize];
            if id == ROOT {
                require!(
                    n.live && n.parent == NONE && n.first == NONE && n.end == NONE && n.start == 0,
                    "invalid segment root"
                );
            } else if !n.live {
                require!(n.children.len() == 0, "freed segment with children");
            } else {
                let parent = &d.nodes[n.parent as usize];
                let first = &d.pages[n.first as usize];
                require!(
                    parent.live
                        && parent.children.get(first.key()) == Some(id)
                        && first.prev == parent.end
                        && n.start == d.end_depth(n.parent)
                        && n.start.checked_add(1) == Some(first.depth)
                        && d.end_depth(id) > n.start
                        && d.pages[n.end as usize].end_of() == id,
                    "invalid segment boundary"
                );
                let mut pools = HashSet::new();
                for &mid in &n.members {
                    let m = &d.members[mid as usize];
                    require!(
                        m.node == id
                            && pools.insert(m.pool)
                            && (m.state == MemberState::Off) == (n.pins > 0),
                        "invalid segment membership"
                    );
                }
            }
        }
        for (pool, p) in d.pools.iter().enumerate() {
            if p.reclaim_cursor != NONE {
                let m = &d.members[p.reclaim_cursor as usize];
                require!(
                    m.pool as usize == pool
                        && m.node != NONE
                        && (m.state == MemberState::Chain
                            || p.next != NONE && m.state == MemberState::Parked),
                    "invalid reclaim cursor"
                );
            }
            for (chain, state) in [
                (p.chain, MemberState::Chain),
                (p.parked, MemberState::Parked),
            ] {
                if chain.len == 0 {
                    require!(
                        chain.head == NONE && chain.tail == NONE,
                        "invalid empty chain"
                    );
                } else {
                    require!(
                        d.members[chain.head as usize].links.prev == NONE
                            && d.members[chain.tail as usize].links.next == NONE,
                        "invalid list boundary"
                    );
                    for id in [chain.head, chain.tail] {
                        let m = &d.members[id as usize];
                        require!(
                            m.node != NONE && m.pool as usize == pool && m.state == state,
                            "invalid list endpoint"
                        );
                        self.members.insert(id);
                    }
                }
            }
        }
        for id in self.members {
            if id == NONE {
                continue;
            }
            let m = &d.members[id as usize];
            if m.node == NONE {
                continue;
            }
            let n = &d.nodes[m.node as usize];
            require!(n.live && n.members.contains(&id), "orphan membership");
            let pool = &d.pools[m.pool as usize];
            let chain = match m.state {
                MemberState::Off => continue,
                MemberState::Chain => pool.chain,
                MemberState::Parked => pool.parked,
            };
            for (next, head, left) in [
                (m.links.prev, chain.head, true),
                (m.links.next, chain.tail, false),
            ] {
                if next == NONE {
                    require!(head == id, "broken list head");
                } else {
                    let peer = &d.members[next as usize];
                    require!(
                        next != id
                            && peer.pool == m.pool
                            && peer.node != NONE
                            && peer.state == m.state
                            && if left {
                                peer.links.next == id
                            } else {
                                peer.links.prev == id
                            },
                        "broken list link"
                    );
                }
            }
        }
        d.check_residency()?;
        d.check_fills()?;
        d.check_lease_nodes(self.segments.iter().map(|&id| id as usize))
    }
}

// A fixed region can be much larger than its live prefix. Reconcile quota
// changes only at changed descriptors, including byte-only span commits.
fn check_quota(d: &Directory, p: &Patch) -> Result<(), String> {
    let mut used = HashMap::new();
    for (pool, value) in d.pools.iter().enumerate() {
        for q in &value.quotas {
            used.insert(
                (pool as u32, q.region),
                (
                    i64::from(q.used),
                    i64::from(q.evac),
                    i128::from(q.bytes),
                    i128::from(q.evac_bytes),
                ),
            );
        }
    }
    let mut withheld: Vec<_> = d.regions.iter().map(|r| i64::from(r.withheld)).collect();
    let mut fresh = vec![0u32; d.regions.len()];
    let mut old_links = vec![Vec::new(); d.regions.len()];
    let mut new_links = vec![Vec::new(); d.regions.len()];
    for &(s, after) in &p.slots {
        let rid = d.region_of(s);
        let i = rid as usize;
        let r = &d.regions[i];
        let index = s.checked_sub(r.base).ok_or("invalid delta slot")?;
        require!(index < r.len, "delta slot in alignment gap");
        for (owner, entry, sign) in [(d, *d.entry(s), -1i64), (&p.state, after, 1)] {
            let region = &owner.regions[i];
            if region.failed {
                require!(entry == SlotEntry::DEAD, "slot in failed region");
                continue;
            }
            if index >= region.slots.fresh {
                require!(
                    entry == SlotEntry::FREE || entry == SlotEntry::UNTOUCHED,
                    "occupied fresh slot"
                );
                if sign < 0 && index < p.state.regions[i].slots.fresh {
                    fresh[i] += 1;
                }
                continue;
            }
            if let Some(arena) = &region.arena {
                require!(
                    arena.at(index).is_some() == (entry.tag() != FREE),
                    "invalid arena slot"
                );
            }
            if entry.tag() == FREE {
                require!(entry.pool() == NO_POOL, "free slot has pool");
                if region.closed.contains(&index) {
                    withheld[i] += sign;
                } else {
                    let links = if sign < 0 {
                        &mut old_links
                    } else {
                        &mut new_links
                    };
                    links[i].push((s, entry.a));
                }
                continue;
            }
            require!(entry.tag() != DEAD, "dead slot in live region");
            let q = used
                .get_mut(&(entry.pool(), rid))
                .ok_or("delta slot missing quota")?;
            let bytes = i128::from(owner.charge(s, rid)) * i128::from(sign);
            q.0 += sign;
            q.2 += bytes;
            if entry.tag() == MOVING {
                q.1 += sign;
                q.3 += bytes;
            }
        }
    }
    for (i, region) in p.state.regions.iter().enumerate() {
        let old = &d.regions[i];
        require!(
            i64::from(region.withheld) == withheld[i],
            "withheld slot mismatch"
        );
        require!(
            region.slots.fresh <= region.len
                && old.slots.fresh.checked_add(fresh[i]) == Some(region.slots.fresh),
            "missing new slots"
        );
        let before = suffix(old.slots.free_head, old_links[i].drain(..))?;
        let after = suffix(region.slots.free_head, new_links[i].drain(..))?;
        require!(before == after, "invalid slot free list");
        if let Some(arena) = &region.arena {
            arena.check_invariants()?;
        }
    }
    require!(
        p.state.draining_extents == p.state.regions.iter().filter(|r| r.extent_in_use()).count(),
        "draining extent count mismatch"
    );
    for (pool, value) in p.state.pools.iter().enumerate() {
        for q in &value.quotas {
            let actual = (
                i64::from(q.used),
                i64::from(q.evac),
                i128::from(q.bytes),
                i128::from(q.evac_bytes),
            );
            require!(
                q.used <= q.quota
                    && q.bytes <= q.byte_limit
                    && used.get(&(pool as u32, q.region)) == Some(&actual),
                "delta quota mismatch"
            );
        }
    }
    Ok(())
}
