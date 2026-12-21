//! Run an offline serving scenario from a TOML file.
use keel_sim::Scenario;

fn main() -> Result<(), String> {
    let path = std::env::args()
        .nth(1)
        .ok_or("expected a scenario TOML path")?;
    let input = std::fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
    let scenario: Scenario = toml::from_str(&input).map_err(|e| format!("parse {path}: {e}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&scenario.run()?).map_err(|e| e.to_string())?
    );
    Ok(())
}
