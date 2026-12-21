use std::collections::BTreeSet;

use keel_runtime::cpu::{
    BlockingSpec, ComputeSpec, CpuInfo, CpuPlan, EngineHostSpec, LoopSpec, PlanError, PlanSpec,
    SmtPolicy, Topology, TransportSpec, set_thread_affinity, thread_affinity,
};

fn single_node(count: usize) -> Topology {
    Topology::from_cpus(
        (0..count)
            .map(|id| CpuInfo {
                id,
                node: 0,
                package: 0,
                core: id as u32,
            })
            .collect(),
    )
}

#[test]
fn assigns_disjoint_roles_with_numa_locality_and_reserves_loop_siblings() {
    let mut cpus = Vec::new();
    for node in 0..2 {
        for core in 0..8 {
            for sibling in 0..2 {
                cpus.push(CpuInfo {
                    id: usize::from(node) * 16 + core as usize * 2 + sibling,
                    node,
                    package: u32::from(node),
                    core,
                });
            }
        }
    }
    let topo = Topology::from_cpus(cpus.clone());
    assert_eq!(topo.nodes(), [0, 1]);
    assert_eq!(topo.node_cpus(1), (16..32).collect::<Vec<_>>());
    assert_eq!(topo.siblings(0), [1]);
    assert_eq!(topo.siblings(16), [17]);

    let spec = PlanSpec {
        loops: vec![
            LoopSpec::new("remote").numa(1),
            LoopSpec::new("local").numa(0),
        ],
        engine_host: vec![EngineHostSpec::new("e0", 3).numa(1)],
        transport: TransportSpec {
            cpus: 4,
            numa: vec![1, 0],
        },
        compute: ComputeSpec {
            workers: 4,
            numa: None,
        },
        blocking: BlockingSpec::Spare { min: 2 },
        smt: SmtPolicy::ExclusiveCore,
    };
    let plan = CpuPlan::new(&topo, &spec).unwrap();
    assert_eq!(plan.loops, [vec![16], vec![0]]);
    assert_eq!(plan.engine_host, [vec![18, 20, 22]]);
    assert_eq!(plan.transport, [24, 2, 26, 4]);
    assert_eq!(plan.compute, [vec![6], vec![28], vec![8], vec![30]]);

    let all: Vec<_> = plan
        .loops
        .iter()
        .flatten()
        .copied()
        .chain(plan.engine_host.iter().flatten().copied())
        .chain(plan.transport.iter().copied())
        .chain(plan.compute.iter().flatten().copied())
        .chain(plan.blocking.iter().copied())
        .collect();
    let used: BTreeSet<_> = all.iter().copied().collect();
    assert_eq!(all.len(), used.len());
    assert_eq!(used, (0..32).filter(|id| *id != 1 && *id != 17).collect());

    cpus.reverse();
    assert_eq!(
        CpuPlan::new(&Topology::from_cpus(cpus), &spec).unwrap(),
        plan
    );
}

#[test]
fn uses_fresh_cores_across_eligible_nodes_before_reusing_siblings() {
    let topo = Topology::from_cpus(vec![
        CpuInfo {
            id: 0,
            node: 0,
            package: 0,
            core: 0,
        },
        CpuInfo {
            id: 1,
            node: 0,
            package: 0,
            core: 0,
        },
        CpuInfo {
            id: 2,
            node: 1,
            package: 1,
            core: 0,
        },
        CpuInfo {
            id: 3,
            node: 1,
            package: 1,
            core: 1,
        },
        CpuInfo {
            id: 4,
            node: 1,
            package: 1,
            core: 2,
        },
    ]);
    let mut spec = PlanSpec {
        engine_host: vec![EngineHostSpec::new("e0", 1).numa(0)],
        compute: ComputeSpec {
            workers: 4,
            numa: None,
        },
        blocking: BlockingSpec::Spare { min: 0 },
        ..PlanSpec::default()
    };
    let plan = CpuPlan::new(&topo, &spec).unwrap();
    assert_eq!(plan.engine_host, [vec![0]]);
    assert_eq!(plan.compute, [vec![2], vec![3], vec![4], vec![1]]);
    assert!(plan.blocking.is_empty());
    spec.compute.numa = Some(1);
    assert_eq!(
        CpuPlan::new(&topo, &spec),
        Err(PlanError::NotEnough {
            role: "compute".into(),
            needed: 4,
            available: 3,
        }),
    );
}

#[test]
fn shared_core_releases_loop_siblings_and_spare_uses_compute_tail() {
    let topo = Topology::from_cpus(vec![
        CpuInfo {
            id: 0,
            node: 0,
            package: 0,
            core: 0,
        },
        CpuInfo {
            id: 1,
            node: 0,
            package: 0,
            core: 0,
        },
        CpuInfo {
            id: 2,
            node: 0,
            package: 0,
            core: 1,
        },
        CpuInfo {
            id: 3,
            node: 0,
            package: 0,
            core: 1,
        },
        CpuInfo {
            id: 4,
            node: 0,
            package: 0,
            core: 2,
        },
    ]);
    let spec = PlanSpec {
        loops: vec![LoopSpec::new("link")],
        compute: ComputeSpec {
            workers: 3,
            numa: Some(0),
        },
        blocking: BlockingSpec::Spare { min: 2 },
        smt: SmtPolicy::SharedCore,
        ..PlanSpec::default()
    };
    let plan = CpuPlan::new(&topo, &spec).unwrap();
    assert_eq!(plan.loops, [vec![0]]);
    assert_eq!(plan.compute, [vec![1], vec![2], vec![3]]);
    assert_eq!(plan.blocking, [2, 3]);
}

#[test]
fn reports_the_limited_role_and_available_cpus() {
    let topo = single_node(3);
    let mut spec = PlanSpec {
        loops: vec![LoopSpec::new("link").numa(0)],
        engine_host: vec![EngineHostSpec::new("engine", 3).numa(0)],
        ..PlanSpec::default()
    };
    let error = CpuPlan::new(&topo, &spec).unwrap_err();
    assert_eq!(
        error,
        PlanError::NotEnough {
            role: "engine-host engine".into(),
            needed: 3,
            available: 2,
        }
    );
    assert_eq!(
        error.to_string(),
        "engine-host engine needs 3 CPUs, but only 2 are available"
    );
    spec.engine_host.clear();
    spec.compute = ComputeSpec {
        workers: 1,
        numa: Some(2),
    };
    assert_eq!(CpuPlan::new(&topo, &spec), Err(PlanError::UnknownNode(2)));
    spec.compute.numa = Some(0);
    spec.blocking = BlockingSpec::Spare { min: 2 };
    assert_eq!(
        CpuPlan::new(&topo, &spec),
        Err(PlanError::NotEnough {
            role: "blocking".into(),
            needed: 2,
            available: 1,
        })
    );
}

#[test]
fn explicit_blocking_set_must_be_available() {
    let topo = single_node(4);
    let mut spec = PlanSpec {
        loops: vec![LoopSpec::new("link")],
        blocking: BlockingSpec::Shared(vec![3, 1, 3]),
        ..PlanSpec::default()
    };
    let plan = CpuPlan::new(&topo, &spec).unwrap();
    assert_eq!(plan.blocking, [1, 3]);
    for cpu in [0, 4] {
        spec.blocking = BlockingSpec::Shared(vec![cpu]);
        assert_eq!(
            CpuPlan::new(&topo, &spec),
            Err(PlanError::Invalid(format!(
                "CPU {cpu} is unavailable for blocking work"
            )))
        );
    }
}

#[test]
fn detects_the_calling_threads_available_cpus() {
    let allowed = thread_affinity().unwrap();
    let topo = Topology::detect().unwrap();
    assert_eq!(
        topo.cpus().iter().map(|cpu| cpu.id).collect::<Vec<_>>(),
        allowed
    );
    let highest = topo.cpus().last().unwrap().clone();
    std::thread::spawn(move || {
        let cpu = highest.id;
        set_thread_affinity(&[cpu]).unwrap();
        assert_eq!(thread_affinity().unwrap(), [cpu]);
        let restricted = Topology::detect().unwrap();
        assert_eq!(restricted.cpus(), std::slice::from_ref(&highest));
        assert_eq!(restricted.nodes(), [highest.node]);
        assert!(restricted.siblings(cpu).is_empty());
    })
    .join()
    .unwrap();
}
