use super::*;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookType {
    Embedded,
    Exec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookConfig {
    pub name: String,
    pub event: String,
    #[serde(default)]
    pub mode: HookMode,
    #[serde(default)]
    pub filter: HookFilter,
    #[serde(rename = "type")]
    pub kind: HookType,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub pass_env: Vec<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub max_retries: u32,
    #[serde(default)]
    pub cooldown_secs: u64,
    #[serde(default = "default_capacity")]
    pub queue_capacity: usize,
}

fn default_timeout() -> u64 {
    30
}
fn default_capacity() -> usize {
    64
}

pub fn validate(configs: &[HookConfig]) -> Result<(), String> {
    validate_role(configs, ServiceRole::Master)
}

pub(crate) fn validate_role(configs: &[HookConfig], role: ServiceRole) -> Result<(), String> {
    if configs.len() > 32 {
        return Err("at most 32 hooks are allowed".into());
    }
    let mut names = BTreeSet::new();
    for (i, c) in configs.iter().enumerate() {
        let invalid = |field: &str| format!("invalid hooks[{i}].{field}");
        if c.name.is_empty()
            || c.name.len() > 64
            || !c
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            || !names.insert(&c.name)
        {
            return Err(invalid("name (expected a unique identifier)"));
        }
        if ClusterEventKind::from_event_name(&c.event).is_some() {
            if role != ServiceRole::Master
                || c.mode != HookMode::Async
                || c.filter != HookFilter::default()
            {
                return Err(invalid(
                    "cluster events require an asynchronous master subscription without filters",
                ));
            }
        } else {
            let event = LifecycleEvent::parse(&c.event).ok_or_else(|| invalid("event"))?;
            if !event.supports(role, c.mode) || !c.labels.is_empty() {
                return Err(invalid("event, role, mode or labels"));
            }
            if c.mode != HookMode::Async
                && (c.cooldown_secs != 0 || c.queue_capacity != default_capacity())
            {
                return Err(invalid("cooldown and queue settings require async"));
            }
        }
        if !(1..=3600).contains(&c.timeout_secs) {
            return Err(invalid("timeout_secs (1..=3600)"));
        }
        if c.cooldown_secs > 86400 {
            return Err(invalid("cooldown_secs (0..=86400)"));
        }
        if c.max_retries > 10 {
            return Err(invalid("max_retries (0..=10)"));
        }
        if !(1..=1024).contains(&c.queue_capacity) {
            return Err(invalid("queue_capacity (1..=1024)"));
        }
        for (key, list) in [("pass_env", &c.pass_env), ("labels", &c.labels)] {
            if list.len() > 64
                || list
                    .iter()
                    .any(|s| s.trim().is_empty() || s.len() > 128 || s.contains(['\0', '=']))
                || list.iter().collect::<BTreeSet<_>>().len() != list.len()
            {
                return Err(invalid(key));
            }
        }
        match c.kind {
            HookType::Exec
                if c.command.first().is_none_or(|s| s.trim().is_empty())
                    || c.command.iter().any(|s| s.contains('\0')) =>
            {
                return Err(invalid("command"));
            }
            HookType::Embedded if !c.command.is_empty() || !c.pass_env.is_empty() => {
                return Err(invalid("command/pass_env (exec only)"));
            }
            _ => {}
        }
    }
    Ok(())
}
