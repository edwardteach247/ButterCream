use super::*;

#[test]
fn trailing_prelude_sharing_requires_enabled_and_work() {
    assert!(share_trailing_prelude(true, true));
    assert!(!share_trailing_prelude(false, true));
    assert!(!share_trailing_prelude(true, false));
}

#[test]
fn a_twin_copy_covers_only_contained_subresources_of_the_same_pair() {
    let whole = crate::barriers::WHOLE;
    let shape = [3, 4, 1];
    let region = [1, 2, 1, 2, 0, 1];
    let flat = [5, 0, 0, 0, 0, 0];
    let pair = |sub| TwinSync::for_copy(1, 2, sub, shape, false).unwrap();
    let synced = pair(region);
    assert!(pair([0, 3, 0, 4, 0, 1]).is_whole(shape));
    assert!(!synced.is_whole(shape));
    assert!(!pair(whole).is_whole([3, 4, 2]));
    assert!(pair(whole).covers(synced));
    assert!(synced.covers(pair(flat)));
    assert_eq!(pair(flat), pair([2, 1, 1, 1, 0, 1]));
    assert!(!synced.covers(pair([2, 1, 1, 3, 0, 1])));
    assert!(!synced.covers(pair([0, 1, 1, 1, 0, 1])));
    assert!(!synced.covers(pair(whole)));
    assert!(!synced.covers(TwinSync::for_copy(3, 2, flat, shape, false).unwrap()));
    assert!(!synced.covers(TwinSync::for_copy(1, 3, flat, shape, false).unwrap()));
    assert!(TwinSync::for_copy(1, 2, whole, shape, true).is_none());
    assert!(TwinSync::for_copy(1, 2, flat, [3, 4, 2], false).is_none());
    let one = |sub| TwinSync::for_copy(1, 2, sub, [1, 1, 1], false);
    assert_eq!(one(whole), one([0; 6]));
    assert_eq!(one(whole), one([0, 1, 0, 1, 0, 1]));
}

#[test]
fn only_read_only_commands_retain_a_twin_sync() {
    assert_eq!(work_after_command(GPU_TWIN_SYNCED, || true), GPU_TWIN_SYNCED);
    assert_eq!(work_after_command(GPU_TWIN_SYNCED, || false), GPU_COMMANDS);
    for work in [GPU_EMPTY, GPU_BARRIERS, GPU_COMMANDS] {
        assert_eq!(work_after_command(work, || panic!("no synchronized twin")), GPU_COMMANDS);
    }
}

#[test]
fn folded_title_barriers_and_preludes_preserve_order() {
    use crate::barriers::{Batch, FULL, Global};
    use PreludeWork::{Fills, Sync, TitleBarriers};

    let narrower = Global { sync: [0, 0], access: [0, 0] };
    let full = || Batch::new(&[FULL], &[], &[]);
    let mut prelude = Vec::new();
    queue_prelude(&mut prelude, false, vec![1]);
    queue_barriers(&mut prelude, vec![full(), full()]);
    queue_barriers(&mut prelude, vec![Batch::new(&[narrower], &[], &[]), full()]);
    queue_prelude(&mut prelude, true, vec![2]);
    queue_barriers(&mut prelude, vec![full()]);
    assert!(matches!(
        prelude.as_slice(),
        [Fills(first), TitleBarriers(global), Fills(second), TitleBarriers(tail)]
            if first == &[1] && second == &[2]
                && global.iter().map(Batch::full).eq([true, false, true])
                && tail.iter().map(Batch::full).eq([true])
    ));

    let mut p2 = Vec::new();
    queue_prelude(&mut p2, true, vec![]);
    queue_barriers(&mut p2, vec![full()]);
    queue_prelude(&mut p2, false, vec![1]);
    queue_barriers(&mut p2, vec![full()]);
    assert!(matches!(p2.as_slice(), [Sync, Fills(fills), TitleBarriers(batches)]
        if fills == &[1] && batches.len() == 1 && batches[0].full()));
}
