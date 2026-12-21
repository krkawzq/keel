use crate::Json;
use crate::input::{Input, Object};

impl Input<'_> {
    fn numeric_text(&self) -> Option<&str> {
        match self {
            Self::Number(number) => Some(number.get()),
            Self::String(text) => Some(text.trim()),
            _ => None,
        }
    }

    pub(crate) fn float(&self) -> Option<f64> {
        let number: f64 = self.numeric_text()?.parse().ok()?;
        number.is_finite().then_some(number)
    }

    pub(crate) fn int(&self) -> Option<i64> {
        let text = self.numeric_text()?;
        text.parse().ok().or_else(|| decimal_integer(text))
    }

    pub(crate) fn boolean(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            Self::String(text) => parse_boolean(text),
            _ => None,
        }
    }
}

fn decimal_integer(text: &str) -> Option<i64> {
    // Check syntax and finiteness with the float parser, then use the digits for exact arithmetic.
    if !text.parse::<f64>().ok()?.is_finite() {
        return None;
    }
    let negative = text.starts_with('-');
    let text = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let exponent = exponent.parse::<i64>().unwrap_or_else(|_| {
        if exponent.starts_with('-') {
            i64::MIN
        } else {
            i64::MAX
        }
    });
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = whole.bytes().chain(fraction.bytes());
    let Some(first_nonzero) = digits.clone().position(|digit| digit != b'0') else {
        return Some(0);
    };
    let point = (whole.len() as i64).saturating_add(exponent);
    let integer_digits = point.saturating_sub(first_nonzero as i64);
    if integer_digits <= 0 {
        return None;
    }
    let count = usize::try_from(integer_digits).unwrap_or(usize::MAX);
    let digits = digits.skip(first_nonzero);
    if digits.clone().skip(count).any(|digit| digit != b'0') {
        return None;
    }
    if count > 19 {
        return Some(if negative { i64::MIN } else { i64::MAX });
    }
    let sign = if negative { -1 } else { 1 };
    Some(
        digits
            .chain(std::iter::repeat(b'0'))
            .take(count)
            .fold(0_i64, |value, digit| {
                value
                    .saturating_mul(10)
                    .saturating_add(sign * i64::from(digit - b'0'))
            }),
    )
}

impl Object<'_> {
    pub(crate) fn float(&self, field: &str) -> Option<f64> {
        self.get(field)?.float()
    }

    pub(crate) fn int(&self, field: &str) -> Option<i64> {
        self.get(field)?.int()
    }

    pub(crate) fn boolean(&self, field: &str) -> Option<bool> {
        self.get(field)?.boolean()
    }

    pub(crate) fn strings(&self, field: &str) -> Option<Vec<String>> {
        Some(
            self.get(field)?
                .as_array()?
                .iter()
                .filter_map(Input::as_str)
                .map(str::to_owned)
                .collect(),
        )
    }

    pub(crate) fn stop(&self, field: &str) -> Option<Vec<String>> {
        let mut values = self
            .text(field)
            .map(|text| vec![text])
            .or_else(|| self.strings(field))?;
        values.retain(|text| !text.is_empty());
        Some(values)
    }

    pub(crate) fn effort(&self, field: &str) -> Option<String> {
        match self.get(field)? {
            Input::String(text) => Some(text.to_lowercase()),
            Input::Number(number) => Some(number.get().to_ascii_lowercase()),
            _ => None,
        }
    }

    pub(crate) fn schema(&self, field: &str) -> Option<Json> {
        self.get(field)
            .filter(|value| matches!(value, Input::Object(_) | Input::Bool(_)))
            .map(Input::owned)
    }
}

pub(crate) fn parse_boolean(text: &str) -> Option<bool> {
    let text = text.trim();
    if text.eq_ignore_ascii_case("true") || text == "1" {
        Some(true)
    } else if text.eq_ignore_ascii_case("false") || text == "0" {
        Some(false)
    } else {
        None
    }
}
