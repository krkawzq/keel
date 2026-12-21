//! Physical placement is immutable for an execution attempt. Rank numbers
//! belong to the engine. Device names and rank affinity are local to a member.
use crate::{IncarnationId, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Parallelism {
    pub tp: u32,
    pub pp: u32,
    pub dcp: u32,
    /// Additional named dimensions may overlap existing communication groups.
    pub axes: BTreeMap<String, u32>,
}
impl Default for Parallelism {
    fn default() -> Self {
        Self {
            tp: 1,
            pp: 1,
            dcp: 1,
            axes: BTreeMap::new(),
        }
    }
}
impl Parallelism {
    pub fn validate(&self) -> Result<(), String> {
        if self.tp == 0
            || self.pp == 0
            || self.dcp == 0
            || self.axes.iter().any(|(name, n)| {
                *n == 0 || name.trim().is_empty() || matches!(name.as_str(), "tp" | "pp" | "dcp")
            })
        {
            return Err("parallel dimensions must be distinct and positive".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberPlan {
    pub node: NodeId,
    pub incarnation: IncarnationId,
    pub devices: Vec<String>,
    /// Local rank order, with values in the global rank space.
    pub ranks: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionGroup {
    pub name: String,
    pub epoch: u64,
    pub parallelism: Parallelism,
    /// Member zero owns dispatch, generation and output.
    pub members: Vec<MemberPlan>,
    /// Engine rendezvous address. Independent of the Keel control path.
    pub rendezvous: Option<String>,
    /// Engine-specified groups can overlap and need not partition the world.
    pub collectives: BTreeMap<String, Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberAssignment {
    pub group: ExecutionGroup,
    pub member: u32,
}
impl MemberAssignment {
    pub fn local(tp: u32, devices: Vec<String>) -> Self {
        Self {
            group: ExecutionGroup {
                name: String::new(),
                epoch: 0,
                parallelism: Parallelism {
                    tp,
                    ..Default::default()
                },
                members: vec![MemberPlan {
                    node: NodeId(0),
                    incarnation: IncarnationId(0),
                    devices,
                    ranks: (0..tp.min(65536)).collect(),
                }],
                rendezvous: None,
                collectives: BTreeMap::new(),
            },
            member: 0,
        }
    }
    pub fn is_coordinator(&self) -> bool {
        self.member == 0
    }
    pub fn local_plan(&self) -> Result<&MemberPlan, String> {
        self.group
            .members
            .get(self.member as usize)
            .ok_or_else(|| "invalid member index".into())
    }
    pub fn validate(&self) -> Result<(), String> {
        self.local_plan()?;
        self.group.validate()
    }
}

impl ExecutionGroup {
    pub fn distributed(&self) -> bool {
        self.members.len() > 1
    }
    pub fn world_size(&self) -> usize {
        self.members.iter().map(|m| m.ranks.len()).sum()
    }
    pub fn validate(&self) -> Result<(), String> {
        self.parallelism.validate()?;
        let world = self.world_size();
        if world == 0
            || world > 65536
            || self.parallelism.tp as usize > world
            || self.parallelism.pp as usize > world
            || self.parallelism.dcp as usize > world
        {
            return Err("invalid execution world or parallel dimensions".into());
        }
        if self.distributed() && (self.name.trim().is_empty() || self.epoch == 0) {
            return Err("distributed execution needs a group name and epoch".into());
        }
        let mut nodes = HashSet::new();
        let mut ranks = vec![false; world];
        for m in &self.members {
            if m.ranks.is_empty() || !nodes.insert(m.node) {
                return Err("execution group needs distinct nodes with nonempty ranks".into());
            }
            let mut devices = HashSet::new();
            if m.devices.iter().any(|d| {
                d.trim().is_empty() || d.trim() != d || d.contains(',') || !devices.insert(d)
            }) {
                return Err("invalid or duplicate member device".into());
            }
            for &rank in &m.ranks {
                if rank as usize >= world || std::mem::replace(&mut ranks[rank as usize], true) {
                    return Err("global ranks must be unique and dense".into());
                }
            }
        }
        for (name, group) in &self.collectives {
            let mut seen = HashSet::new();
            if name.trim().is_empty()
                || group.is_empty()
                || group
                    .iter()
                    .any(|&rank| rank as usize >= world || !seen.insert(rank))
            {
                return Err("invalid communication group".into());
            }
        }
        Ok(())
    }
}
