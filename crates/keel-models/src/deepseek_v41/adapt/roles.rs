use keel_protocol::Role as RequestRole;

use super::super::encoding::Role;

pub(super) fn adapt(role: RequestRole, only_message: bool) -> Role {
    match role {
        RequestRole::Developer if only_message => Role::User,
        RequestRole::System | RequestRole::Developer => Role::System,
        RequestRole::User => Role::User,
        RequestRole::Assistant => Role::Assistant,
        RequestRole::Tool => Role::Tool,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_developer_to_system_unless_it_is_the_only_message() {
        assert_eq!(adapt(RequestRole::Developer, true), Role::User);
        assert_eq!(adapt(RequestRole::Developer, false), Role::System);
        assert_eq!(adapt(RequestRole::System, true), Role::System);
        assert_eq!(adapt(RequestRole::Assistant, true), Role::Assistant);
        assert_eq!(adapt(RequestRole::Tool, false), Role::Tool);
    }
}
