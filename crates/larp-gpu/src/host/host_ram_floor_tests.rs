use super::*;

#[test]
fn the_ram_floor_is_a_megabyte_count_with_a_sane_default() {
    assert_eq!(host_ram_floor_from(None), 768);
    assert_eq!(host_ram_floor_from(Some("512")), 512);
    assert_eq!(host_ram_floor_from(Some(" 0 ")), 0);
    assert_eq!(host_ram_floor_from(Some("soon")), 768);
}

#[test]
fn the_measured_death_state_is_not_room() {
    // 147 MiB resident free with a 768 MiB floor: no new host copies.
    assert!(!host_ram_ok_for(Some(147 << 20), 768));
    assert!(host_ram_ok_for(Some(768 << 20), 768));
    assert!(!host_ram_ok_for(Some((768 << 20) - (1 << 20)), 768));
}

#[test]
fn unknown_ram_and_a_zero_floor_count_as_room() {
    assert!(host_ram_ok_for(None, 768));
    assert!(host_ram_ok_for(Some(0), 0));
    assert!(host_ram_ok_for(None, 0));
}
