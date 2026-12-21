//! Bundled model serving entry point.
fn main() {
    keel_models::custom::serving::run::<keel_models::deepseek_v41::Deployment>();
}
