//! Opt-in two-process test. See docs/operations/master-authority.md.
use keel_migrate::{
    Offer, Seal, Transfer, WIRE_VERSION,
    authority::{Authority, Error, Phase},
};
use std::{
    env, fs,
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

#[test]
#[ignore = "run on two hosts with a fresh shared test directory"]
fn shared_authority_decisions() {
    let path =
        PathBuf::from(env::var_os("KEEL_AUTH_TEST_DIR").expect("fresh shared test directory"));
    let role = env::var("KEEL_AUTH_TEST_ROLE").unwrap();
    assert!(matches!(role.as_str(), "source" | "target"));
    let source = role == "source";
    let dir = path.join("decisions");
    let store = Authority::new(&dir, 37);
    let signal = |key: &str| fs::create_dir(path.join(key)).unwrap();
    let wait = |key: &str| {
        let until = Instant::now() + Duration::from_secs(30);
        while !path.join(key).try_exists().unwrap() {
            assert!(Instant::now() < until, "waiting for {key}");
            thread::sleep(Duration::from_millis(1));
        }
    };
    let bounded = || store.until(Instant::now() + Duration::from_secs(5));
    signal(&role);
    if source {
        fs::create_dir(&dir).unwrap();
        bounded().bootstrap(100).unwrap();
        let guard = store.try_probe().unwrap().unwrap();
        signal("held");
        wait("contended");
        drop(guard);
        signal("released");
    } else {
        wait("held");
        assert!(store.try_probe().unwrap().is_none());
        signal("contended");
        wait("released");
        assert!(store.try_probe().unwrap().is_some());
        signal("reacquired");
    }
    wait("reacquired");
    let offer = Offer {
        wire: WIRE_VERSION,
        family: "race".into(),
        version: 1,
        sections: vec![],
        binding: (),
    };
    let mut current = bounded().read().unwrap();
    let mut commits = 0;
    for i in 1..=100u64 {
        let tx = Transfer {
            cluster: 37,
            source_epoch: current.owner_epoch,
            target_epoch: 200 + i,
            attempt: u128::from(i),
            term: current.term,
            base: 0,
        };
        let seal = Seal {
            through: i,
            state_root: [i as u8; 32],
            lanes: vec![],
        };
        if source {
            bounded().begin(tx, &offer).unwrap();
            signal(&format!("pending-{i}"));
            wait(&format!("prepared-{i}"));
            signal(&format!("go-{i}"));
        } else {
            wait(&format!("pending-{i}"));
            bounded().prepare(tx, &seal).unwrap();
            signal(&format!("prepared-{i}"));
            wait(&format!("go-{i}"));
        }
        // Include late committers and late aborts, as well as immediate races.
        if (source && i % 4 == 1) || (!source && i % 4 == 2) {
            thread::sleep(Duration::from_millis(8));
        }
        let decision = if source {
            bounded().commit(tx, &seal)
        } else {
            bounded().abort(tx)
        };
        let won = match decision {
            Ok(_) => true,
            Err(Error::Conflict) => false,
            Err(e) => panic!("unexpected decision error: {e}"),
        };
        signal(&format!("{role}-{i}-won-{won}"));
        signal(&format!("{role}-{i}-done"));
        let other = if source { "target" } else { "source" };
        wait(&format!("{other}-{i}-done"));
        assert!(
            path.join(format!("{other}-{i}-won-{}", !won)).exists(),
            "round {i} did not have a unique decision"
        );
        let next = bounded().read().unwrap();
        if source == won {
            assert_eq!(bounded().verify_commit(tx, &offer, &seal).unwrap(), next);
            assert_eq!(next.term, current.term + 1);
            commits += 1;
        } else {
            assert!(matches!(&next.phase,Phase::Aborted(p) if p.transfer==tx));
            assert_eq!(next.owner_epoch, current.owner_epoch);
            assert_eq!(next.term, current.term);
        }
        current = next;
        signal(&format!("{role}-{i}-checked"));
        wait(&format!("{other}-{i}-checked"));
    }
    eprintln!(
        "{role} 100 decisions, commits={commits}, aborts={}, term={}",
        100 - commits,
        current.term
    );
}
