#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort<'a> {
    Disabled,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
    Level(u8),
    Other(&'a str),
}

pub fn parse(text: &str) -> Effort<'_> {
    match text {
        "none" => Effort::Disabled,
        "minimal" => Effort::Minimal,
        "low" => Effort::Low,
        "medium" => Effort::Medium,
        "high" => Effort::High,
        "xhigh" => Effort::XHigh,
        "max" => Effort::Max,
        _ => match text.parse::<u8>() {
            Ok(n @ 1..=100) => Effort::Level(n),
            _ => Effort::Other(text),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_exact_names_and_levels_and_preserves_other_text() {
        for (text, expected) in [
            ("none", Effort::Disabled),
            ("minimal", Effort::Minimal),
            ("low", Effort::Low),
            ("medium", Effort::Medium),
            ("high", Effort::High),
            ("xhigh", Effort::XHigh),
            ("max", Effort::Max),
            ("1", Effort::Level(1)),
            ("+50", Effort::Level(50)),
            ("100", Effort::Level(100)),
            ("0", Effort::Other("0")),
            ("101", Effort::Other("101")),
            (" 50 ", Effort::Other(" 50 ")),
            ("ultra", Effort::Other("ultra")),
        ] {
            assert_eq!(parse(text), expected);
        }
    }
}
