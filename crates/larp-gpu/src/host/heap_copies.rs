use std::cell::RefCell;
use std::collections::BinaryHeap;

/// A disjoint part of a queued upload, with `skip` bytes taken off its front.
pub(super) struct Chunk {
    pub(super) copy: usize,
    pub(super) skip: u64,
    pub(super) len: u64,
}

/// For one destination buffer, keep the last queued writer of each byte into `chunks`.
/// Sweep by destination offset, with the most recent live writer on top, reusing
/// thread-local scratch storage to avoid per-send heap allocations.
pub(super) fn plan_into(count: usize, range: impl Fn(usize) -> (u64, u64), chunks: &mut Vec<Chunk>) -> Option<()> {
    chunks.clear();
    if count == 0 {
        return Some(());
    }
    let first = range(0);
    let last = count - 1;
    if first == range(last) && (1..last).all(|copy| range(copy) == first) {
        let (start, len) = first;
        if len == 0 {
            return None;
        }
        start.checked_add(len)?;
        chunks.push(Chunk { copy: last, skip: 0, len });
        return Some(());
    }

    thread_local! {
        static SCRATCH: RefCell<(Vec<(u64, usize, u64)>, BinaryHeap<(usize, u64, u64)>)> =
            RefCell::new((Vec::new(), BinaryHeap::new()));
    }

    SCRATCH.with(|cell| {
        let (uploads, active) = &mut *cell.borrow_mut();
        uploads.clear();
        active.clear();
        uploads.reserve(count.saturating_sub(uploads.capacity()));
        for copy in 0..count {
            let (start, len) = range(copy);
            if len == 0 {
                return None;
            }
            uploads.push((start, copy, start.checked_add(len)?));
        }
        uploads.sort_unstable_by_key(|&(start, _, _)| start);
        chunks.reserve(count.saturating_sub(chunks.capacity()));
        let mut idx = 0usize;
        let mut at = 0u64;

        loop {
            while let Some(&(start, copy, end)) = uploads.get(idx) {
                if start > at {
                    break;
                }
                active.push((copy, start, end));
                idx += 1;
            }
            while active.peek().is_some_and(|&(_, _, end)| end <= at) {
                active.pop();
            }
            let Some(&(copy, start, end)) = active.peek() else {
                let Some(&(next, _, _)) = uploads.get(idx) else {
                    break;
                };
                at = next;
                continue;
            };
            let until = uploads.get(idx).map_or(end, |&(next, _, _)| end.min(next));
            let skip = at - start;
            let len = until - at;
            if let Some(last) = chunks.last_mut()
                && last.copy == copy
                && last.skip + last.len == skip
            {
                last.len += len;
            } else {
                chunks.push(Chunk { copy, skip, len });
            }
            at = until;
        }
        Some(())
    })
}

/// For one destination buffer, keep the last queued writer of each byte.
/// Sweep by destination offset, with the most recent live writer on top.
#[cfg(test)]
pub(super) fn plan(count: usize, range: impl Fn(usize) -> (u64, u64)) -> Option<Vec<Chunk>> {
    let mut chunks = Vec::with_capacity(count);
    plan_into(count, range, &mut chunks)?;
    Some(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(uploads: &[(u64, u64)]) {
        let mut expected = [None; 32];
        for (copy, &(start, len)) in uploads.iter().enumerate() {
            for skip in 0..len {
                expected[(start + skip) as usize] = Some((copy, skip));
            }
        }
        let mut actual = [None; 32];
        let mut end = 0;
        for chunk in plan(uploads.len(), |copy| uploads[copy]).unwrap() {
            let (start, len) = uploads[chunk.copy];
            let at = start + chunk.skip;
            assert!(at >= end && chunk.len > 0 && chunk.skip + chunk.len <= len);
            end = at + chunk.len;
            for i in 0..chunk.len {
                actual[(at + i) as usize] = Some((chunk.copy, chunk.skip + i));
            }
        }
        assert_eq!(actual, expected, "{uploads:?}");
    }

    #[test]
    fn every_byte_comes_from_the_last_writer() {
        check(&[]);
        let ranges: Vec<_> = (0..6).flat_map(|start| (1..=6 - start).map(move |len| (start, len))).collect();
        for &a in &ranges {
            for &b in &ranges {
                for &c in &ranges {
                    check(&[a, b, c, (12, 5), (10, 2)]);
                }
            }
        }
    }

    #[test]
    fn fully_shadowed_uploads_do_not_split_the_winner() {
        let uploads = [(3, 2), (8, 2), (0, 32)];
        let chunks = plan(uploads.len(), |copy| uploads[copy]).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!((chunks[0].copy, chunks[0].skip, chunks[0].len), (2, 0, 32));
    }

    #[test]
    fn identical_uploads_keep_only_the_last_copy() {
        let chunks = plan(512, |_| (12, 16)).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!((chunks[0].copy, chunks[0].skip, chunks[0].len), (511, 0, 16));
    }

    #[test]
    fn invalid_ranges_use_the_original_planner() {
        assert!(plan(1, |_| (8, 0)).is_none());
        assert!(plan(1, |_| (u64::MAX, 1)).is_none());
    }
}
