//! Discrete placement when multiple claims have overlapping eligible resources.
use std::collections::VecDeque;

/// Match at most one resource to each claim, in priority order. Each row
/// contains indices of acceptable alternatives, best first. A shortest
/// augmenting path keeps earlier matches intact whenever a free option exists.
/// Alternatives outside the current resource set are ignored.
/// The caller must omit alternatives that would violate a higher priority SLO.
pub fn match_claims(resources: usize, choices: &[Vec<usize>]) -> Vec<Option<usize>> {
    let mut owners: Vec<Option<usize>> = vec![None; resources];
    let mut assigned = vec![None; choices.len()];
    let mut seen = vec![usize::MAX; choices.len()];
    let mut via = vec![0; resources];
    let mut queue = VecDeque::new();
    let mut free = resources;
    for start in 0..choices.len() {
        // An augmenting path must end at an unused seat. Later claims
        // cannot displace higher-priority claims once every seat is taken.
        if free == 0 {
            break;
        }
        // A direct match is always the shortest path. Avoid building
        // the alternating frontier for preferred seats that are busy.
        if let Some(&seat) = choices[start]
            .iter()
            .find(|&&r| owners.get(r).is_some_and(Option::is_none))
        {
            owners[seat] = Some(start);
            assigned[start] = Some(seat);
            free -= 1;
            continue;
        }
        seen[start] = start;
        queue.clear();
        queue.push_back(start);
        'search: while let Some(claim) = queue.pop_front() {
            for &resource in &choices[claim] {
                let Some(&owner) = owners.get(resource) else {
                    continue;
                };
                if let Some(owner) = owner {
                    if seen[owner] != start {
                        seen[owner] = start;
                        via[resource] = claim;
                        queue.push_back(owner);
                    }
                    continue;
                }
                free -= 1;
                let (mut c, mut r) = (claim, resource);
                loop {
                    owners[r] = Some(c);
                    let Some(old) = assigned[c].replace(r) else {
                        break 'search;
                    };
                    r = old;
                    c = via[r];
                }
            }
        }
    }
    assigned
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_seats_are_ignored_on_direct_and_alternating_paths() {
        let choices = vec![vec![usize::MAX, 0, 1], vec![0, 2], vec![3]];
        assert_eq!(match_claims(2, &choices), [Some(1), Some(0), None]);
    }

    #[test]
    fn every_prefix_gets_the_maximum_feasible_number_of_seats() {
        fn optimum(rows: &[Vec<usize>], used: usize) -> usize {
            let Some((row, rest)) = rows.split_first() else {
                return 0;
            };
            row.iter()
                .filter(|&&seat| used & (1 << seat) == 0)
                .map(|&seat| 1 + optimum(rest, used | (1 << seat)))
                .fold(optimum(rest, used), usize::max)
        }
        for mask in 0..(1u32 << 12) {
            let rows: Vec<Vec<usize>> = (0..4)
                .map(|i| (0..3).filter(|&j| mask & (1 << (3 * i + j)) != 0).collect())
                .collect();
            let assigned = match_claims(3, &rows);
            let mut taken = 0usize;
            for (i, &seat) in assigned.iter().enumerate() {
                if let Some(seat) = seat {
                    assert!(rows[i].contains(&seat));
                    assert_eq!(taken & (1 << seat), 0);
                    taken |= 1 << seat;
                }
                assert_eq!(taken.count_ones() as usize, optimum(&rows[..=i], 0));
            }
        }
    }

    #[test]
    fn constrained_claims_find_alternating_paths_without_displacing_priorities() {
        let choices = vec![vec![0, 1], vec![1, 2], vec![0], vec![0, 1, 2]];
        assert_eq!(match_claims(3, &choices), [Some(1), Some(2), Some(0), None]);
        assert_eq!(
            match_claims(2, &[vec![0, 1], vec![0, 1]]),
            [Some(0), Some(1)]
        );
    }
}
