//! Behaviour without a usable driver; runs on any machine.

use std::path::Path;

use keel_cuda::{Driver, Error, kernel_build};

#[test]
fn missing_library_is_reported_as_unavailable() {
    let err = Driver::load(Some(Path::new("/nonexistent/libcuda.so.1")))
        .err()
        .expect("loading must fail");
    match err {
        Error::DriverUnavailable(why) => {
            assert!(why.contains("/nonexistent/libcuda.so.1"), "{why}")
        }
        e => panic!("unexpected error {e}"),
    }
}

#[test]
fn library_without_the_driver_api_is_reported_as_unavailable() {
    let err = Driver::load(Some(Path::new("libm.so.6")))
        .err()
        .expect("loading must fail");
    match err {
        Error::DriverUnavailable(why) => assert!(why.contains("no symbol"), "{why}"),
        e => panic!("unexpected error {e}"),
    }
}

#[test]
fn default_driver_loads_or_reports_unavailable() {
    match Driver::load(None) {
        Ok(d) => {
            assert!(d.version() > 0);
            d.device_count().unwrap();
        }
        Err(Error::DriverUnavailable(_)) => {}
        Err(e) => panic!("unexpected error {e}"),
    }
}

#[test]
fn kernel_build_explains_missing_kernels() {
    let b = kernel_build();
    assert_eq!(b.available(), b.note.is_empty(), "{b:?}");
}
