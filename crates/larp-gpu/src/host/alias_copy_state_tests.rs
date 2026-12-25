use super::AliasCopyState;

#[test]
fn refreshes_after_source_write_even_if_a_read_intervenes() {
    let mut alias = AliasCopyState::default();
    assert!(alias.needs_refresh(1, 0));
    alias.refreshed(1, 0);
    assert!(!alias.needs_refresh(1, 0));
    assert!(alias.needs_refresh(1, 1));
    assert!(alias.needs_refresh(1, 1));
    alias.refreshed(1, 1);
    assert!(!alias.needs_refresh(1, 1));
    assert!(alias.needs_refresh(1, 2));
}

#[test]
fn tracks_alias_source_identity_and_write_generation() {
    let mut alias = AliasCopyState::default();
    alias.refreshed(1, 4);
    assert!(!alias.needs_refresh(1, 4));
    assert!(alias.needs_refresh(1, 5));
    assert!(alias.needs_refresh(2, 4));
    let other_alias = AliasCopyState::default();
    assert!(other_alias.needs_refresh(1, 4));
}
