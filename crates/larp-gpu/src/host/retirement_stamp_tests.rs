use super::retirement_stamp;

#[test]
fn retirement_stamp_covers_pre_start_submission_while_in_flight() {
    assert_eq!(retirement_stamp(false, 10, 10), None);
    assert_eq!(retirement_stamp(false, 12, 10), Some(12));
    assert_eq!(retirement_stamp(true, 10, 10), Some(11));
    assert_eq!(retirement_stamp(true, 12, 10), Some(13));
}
