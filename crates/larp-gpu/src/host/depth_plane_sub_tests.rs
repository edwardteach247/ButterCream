use super::{depth_plane_sub, plane_pass_in_order};
use crate::barriers::{WHOLE, depth_written_discard_enter};

#[test]
fn scopes_local_ranged_barriers_to_depth_plane_and_keeps_fused_whole() {
    assert_eq!(depth_plane_sub(WHOLE, true), WHOLE);
    assert_eq!(depth_plane_sub([u32::MAX, 0, 1, 1, 1, 1], true), WHOLE);
    let flat = [3, 0, 0, 0, 0, 0];
    assert_eq!(depth_plane_sub(flat, true), flat);
    assert_eq!(depth_plane_sub(flat, false), WHOLE);
    let ranged = [1, 2, 0, 1, 0, 2];
    let scoped = depth_plane_sub(ranged, true);
    assert_eq!(scoped, [1, 2, 0, 1, 0, 1]);
    assert!(depth_written_discard_enter(2, scoped));
    assert!(!depth_written_discard_enter(2, depth_plane_sub(ranged, false)));
}

#[test]
fn w14a2_failed_prepare_records_zero_barriers_and_prepared_runs_in_order() {
    let steps = std::cell::RefCell::new(Vec::new());
    let none = plane_pass_in_order(
        None::<()>,
        || steps.borrow_mut().push("enter"),
        |()| steps.borrow_mut().push("draw"),
        || steps.borrow_mut().push("exit"),
    );
    assert!(none.is_none());
    assert!(steps.borrow().is_empty());

    let some = plane_pass_in_order(
        Some(7u32),
        || steps.borrow_mut().push("enter"),
        |v| {
            assert_eq!(v, 7);
            steps.borrow_mut().push("draw");
            v
        },
        || steps.borrow_mut().push("exit"),
    );
    assert_eq!(some, Some(7));
    assert_eq!(*steps.borrow(), ["enter", "draw", "exit"]);
}
