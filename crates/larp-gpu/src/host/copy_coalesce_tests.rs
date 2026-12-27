use super::{CopyJob, MAX_COALESCE_BATCHES, can_coalesce_batch_signal, should_defer_batch_signal};

fn empty_batch(use_stream: bool) -> CopyJob {
    CopyJob::Batch {
        use_stream,
        signal_val: 1,
        wait_tiles_fence: 0,
        wait_copy_fence: 0,
        ahead_waits: [0, 0],
        reader_waits: [0, 0],
        order_waits: None,
        up: Vec::new(),
        heap: None,
        pieces: Vec::new(),
        staged_dir: None,
        pieces_after_tiles: false,
    }
}

#[test]
fn can_coalesce_batch_signal_rejects_stream_and_waited_jobs() {
    assert!(can_coalesce_batch_signal(&empty_batch(false)));
    assert!(!can_coalesce_batch_signal(&empty_batch(true)));

    let mut tiles = empty_batch(false);
    if let CopyJob::Batch { wait_tiles_fence, .. } = &mut tiles {
        *wait_tiles_fence = 3;
    }
    assert!(!can_coalesce_batch_signal(&tiles));

    let mut copy_wait = empty_batch(false);
    if let CopyJob::Batch { wait_copy_fence, .. } = &mut copy_wait {
        *wait_copy_fence = 7;
    }
    assert!(!can_coalesce_batch_signal(&copy_wait));

    let mut reader = empty_batch(false);
    if let CopyJob::Batch { reader_waits, .. } = &mut reader {
        *reader_waits = [1, 0];
    }
    assert!(!can_coalesce_batch_signal(&reader));

    let mut ahead = empty_batch(false);
    if let CopyJob::Batch { ahead_waits, .. } = &mut ahead {
        *ahead_waits = [0, 2];
    }
    assert!(!can_coalesce_batch_signal(&ahead));

    let frame_tiles = CopyJob::FrameTiles {
        ops: Vec::new(),
        wait_tiles_fence: 0,
        wait_gfx_fence: 0,
        wait_cmp_fence: 0,
        wait_stream_fence: 0,
        signal_copy_val: 2,
    };
    assert!(!can_coalesce_batch_signal(&frame_tiles));
}

#[test]
fn should_defer_batch_signal_respects_stream_next_and_cap() {
    assert!(should_defer_batch_signal(false, 0, true));
    assert!(should_defer_batch_signal(false, MAX_COALESCE_BATCHES - 1, true));
    assert!(!should_defer_batch_signal(false, MAX_COALESCE_BATCHES, true));
    assert!(!should_defer_batch_signal(false, 0, false));
    assert!(!should_defer_batch_signal(true, 0, true));
}

#[test]
fn resolve_retired_tile_stamp_preserves_original_epoch_without_rebump() {
    use super::resolve_retired_tile_stamp;
    assert_eq!(resolve_retired_tile_stamp(None, 0), None);
    assert_eq!(resolve_retired_tile_stamp(None, 50), None);
    assert_eq!(resolve_retired_tile_stamp(Some(10), 10), None);
    assert_eq!(resolve_retired_tile_stamp(Some(10), 11), None);
    assert_eq!(resolve_retired_tile_stamp(Some(12), 10), Some(12));
}
