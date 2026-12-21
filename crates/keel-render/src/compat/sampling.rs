#[inline]
pub fn clamp(value: Option<f64>, default: f64, min: f64, max: f64) -> f32 {
    value
        .filter(|v| v.is_finite())
        .unwrap_or(default)
        .clamp(min, max) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_for_missing_and_non_finite_values_and_clamps_finite_values() {
        for (value, expected) in [
            (None, 0.5),
            (Some(f64::NAN), 0.5),
            (Some(f64::INFINITY), 0.5),
            (Some(f64::NEG_INFINITY), 0.5),
            (Some(-0.5), 0.0),
            (Some(0.25), 0.25),
            (Some(1.5), 1.0),
        ] {
            assert_eq!(clamp(value, 0.5, 0.0, 1.0), expected);
        }
    }
}
