//! Keep summaries compact. Readers copy references and decode outside the writer lock.
use super::*;
pub(super) struct Packed {
    pub at: u64,
    data: Box<[u8]>,
}
impl Packed {
    pub fn read(&self) -> Option<Record> {
        serde_json::from_slice(&self.data).ok()
    }
    fn cost(&self) -> usize {
        self.data.len() + 256
    }
    fn new(r: &Record) -> Self {
        Self {
            at: r.timestamp_us,
            data: serde_json::to_vec(r)
                .expect("JSON record")
                .into_boxed_slice(),
        }
    }
}
#[derive(Default)]
pub(super) struct Archive {
    rows: HashMap<String, Arc<Packed>>,
    order: VecDeque<String>,
    bytes: usize,
    evicted: u64,
}
impl Archive {
    pub fn status(&self) -> Value {
        json!({"records":self.rows.len(),"bytes":self.bytes,"evicted":self.evicted,"oldest_us":self.order.front().and_then(|id|self.rows.get(id)).map(|p|p.at)})
    }
    pub fn get(&self, id: &str) -> Option<Record> {
        self.rows.get(id)?.read()
    }
    pub fn snapshot(&self, q: &Query) -> Vec<Arc<Packed>> {
        if !q.request_id.is_empty() {
            return self.rows.get(&q.request_id).cloned().into_iter().collect();
        }
        self.order
            .iter()
            .rev()
            .filter_map(|id| self.rows.get(id))
            .filter(|p| p.at >= q.since_us && (q.before_us == 0 || p.at < q.before_us))
            .cloned()
            .collect()
    }
    pub fn insert(&mut self, r: &Record, limit: usize, cap: usize) {
        let packed = Arc::new(Packed::new(r));
        self.bytes += packed.cost();
        if let Some(old) = self.rows.insert(r.request_id.clone(), packed) {
            self.bytes -= old.cost()
        } else {
            self.order.push_back(r.request_id.clone());
        }
        while self.bytes > limit || self.order.len() > cap {
            let id = self.order.pop_front().unwrap();
            self.bytes -= self.rows.remove(&id).unwrap().cost();
            self.evicted += 1;
        }
    }
    pub fn query(mut rows: Vec<Arc<Packed>>, q: Query) -> Page {
        rows.sort_unstable_by_key(|p| std::cmp::Reverse(p.at));
        let limit = if q.limit == 0 { 100 } else { q.limit.min(1000) };
        let mut results = vec![];
        for row in rows {
            if results.len() > limit
                && results
                    .last()
                    .is_some_and(|r: &Arc<Record>| r.timestamp_us > row.at)
            {
                break;
            }
            if let Some(record) = row.read()
                && store::matches(&record, &q)
            {
                results.push(Arc::new(record));
            }
        }
        store::page(results, q)
    }
}
