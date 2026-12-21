use std::collections::HashMap;

/// Tracks unconsumed calls in chronological message order.
#[derive(Default)]
pub struct Pairing<'a> {
    pending: HashMap<&'a str, usize>,
}

impl<'a> Pairing<'a> {
    /// Includes consumed calls so a duplicate can be distinguished from an orphan.
    pub fn has_call(&self, id: &str) -> bool {
        self.pending.contains_key(id)
    }

    pub fn call(&mut self, id: &'a str) {
        if !id.is_empty() {
            *self.pending.entry(id).or_default() += 1;
        }
    }

    pub fn result(&mut self, id: Option<&'a str>) -> Option<&'a str> {
        let id = id?;
        let count = self.pending.get_mut(id).filter(|count| **count > 0)?;
        *count -= 1;
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumes_only_preceding_calls_with_a_matching_nonempty_id() {
        let mut pairing = Pairing::default();
        assert_eq!(pairing.result(Some("repeat")), None);
        pairing.call("repeat");
        pairing.call("");
        pairing.call("other");
        pairing.call("repeat");
        assert_eq!(pairing.result(None), None);
        assert_eq!(pairing.result(Some("")), None);
        assert_eq!(pairing.result(Some("repeat")), Some("repeat"));
        assert_eq!(pairing.result(Some("repeat")), Some("repeat"));
        assert_eq!(pairing.result(Some("repeat")), None);
        assert_eq!(pairing.result(Some("other")), Some("other"));
    }
}
