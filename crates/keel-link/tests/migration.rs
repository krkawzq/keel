mod common;

use common::*;
use keel_link::{Addr, EpId, Error, Incoming, Link, Message, PeerEvent, Target, Watch};

const REPORT: Message<(u64, u64)> = Message::new("test.node.report", 1);

#[test]
fn master_migration_fences_the_old_master_and_collects_node_state() {
    for mode in WIRES {
        eprintln!("{mode:?}");
        let dir = SocketDir::new();
        let a = Link::new(config(mode, "master-a", &dir)).unwrap();
        let b = Link::new(config(mode, "master-b", &dir)).unwrap();
        let n2 = Link::new(config(mode, "node-2", &dir)).unwrap();
        let mut old = endpoint(&a, "master", 1, true);
        let mut node1 = endpoint(&a, "node-1", 0, false);
        let mut node2 = endpoint(&n2, "node-2", 0, false);

        let master = || Target::Service("master");
        let links = [&a, &b, &n2];
        let old_to_node = [node1.addr(), remote(&a, n2.name(), node2.name())];
        a.set_route("master", old.addr());
        n2.set_route("master", remote(&n2, a.name(), old.name()));
        dial(&n2, &a, retry());
        drive_until(&links, "old master and remote node session", || {
            connected(&a, &n2).then_some(())
        });

        let mut state = Vec::new();
        for (i, (node, to)) in [(&mut node1, old_to_node[0]), (&mut node2, old_to_node[1])]
            .into_iter()
            .enumerate()
        {
            old.send(to, &NOTICE, (i + 1) as u64, send_opts()).unwrap();
            let value = notice(&links, node);
            assert_eq!(value, (i + 1) as u64);
            node.send(master(), &REPORT, (value, 1), send_opts())
                .unwrap();
            let Incoming::Message(report) = next(&links, &mut old) else {
                panic!("expected initial node report");
            };
            assert_eq!(report.take(&REPORT).unwrap(), (value, 1));
            state.push(value);
        }

        let mut new = endpoint(&b, "master", 2, true);
        node1.watch(Watch::Peer(a.peer(b.name())));
        node2.watch(Watch::Peer(n2.peer(b.name())));
        dial(&b, &a, retry());
        dial(&b, &n2, retry());
        for (link, node) in [(&a, &mut node1), (&n2, &mut node2)] {
            let Incoming::Peer(PeerEvent::Up {
                peer,
                services,
                incarnation,
                ..
            }) = next(&links, node)
            else {
                panic!("expected new master service advertisement");
            };
            assert_eq!(peer, link.peer(b.name()));
            assert_eq!(incarnation, b.incarnation());
            let [(service, epoch)] = &services[..] else {
                panic!("expected one advertised service: {services:?}");
            };
            assert_eq!((service.as_str(), *epoch), ("master", 2));
            let ep = EpId::of(service);
            link.fence(ep, *epoch);
            link.set_route(service, Addr { peer, ep });
        }

        for to in old_to_node {
            old.send(to, &NOTICE, 101, send_opts()).unwrap();
            let id = old.call(to, &RPC, 102, call_opts(None)).unwrap();
            assert!(matches!(reply(&links, &mut old, id), Err(Error::Fenced)));
        }
        assert!(node1.poll().is_none());
        assert!(node2.poll().is_none());
        assert!(a.stats().fenced > 0 && n2.stats().fenced > 0);

        node1
            .send(master(), &REPORT, (state[0], 2), send_opts())
            .unwrap();
        node2
            .send(master(), &REPORT, (state[1], 2), send_opts())
            .unwrap();
        let expected_sources = [
            remote(&b, a.name(), node1.name()),
            remote(&b, n2.name(), node2.name()),
        ];
        let mut reported = [false; 2];
        for _ in 0..2 {
            let Incoming::Message(report) = next(&links, &mut new) else {
                panic!("expected report at new master");
            };
            let source = expected_sources
                .iter()
                .position(|&from| from == report.from())
                .unwrap();
            assert!(!reported[source], "duplicate node report");
            assert_eq!(report.take(&REPORT).unwrap(), (state[source], 2));
            reported[source] = true;
        }
        assert_eq!(reported, [true, true]);
        assert!(old.poll().is_none());

        for (link, node) in [(&a, &mut node1), (&n2, &mut node2)] {
            let to = remote(&b, link.name(), node.name());
            new.send(to, &NOTICE, 201, send_opts()).unwrap();
            assert_eq!(notice(&links, node), 201);
        }
    }
}
