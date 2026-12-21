//! Keel model adapters.

pub mod custom;
#[cfg(feature = "deepseek_v41")]
pub mod deepseek_v41;
pub mod relay;

#[cfg(feature = "deepseek_v41")]
pub fn register_deepseek_v41(
    models: &mut keel_render::Models,
    checkpoint: &std::path::Path,
    policy: deepseek_v41::Policy,
    aliases: &[&str],
) -> Result<(), deepseek_v41::LoadError> {
    let model = deepseek_v41::DeepseekV41::load(checkpoint, policy)?;
    models.register(std::sync::Arc::new(model), aliases);
    Ok(())
}
