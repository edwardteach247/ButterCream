use super::*;

fn copy_runs_ref(copies: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
    if copies.is_empty() {
        return Vec::new();
    }
    if copies.len() == 1 {
        return vec![vec![0]];
    }
    let mut later: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
    let mut kept = vec![false; copies.len()];
    let mut scratch = Vec::new();
    for (i, &(to, at, len)) in copies.iter().enumerate().rev() {
        let later = later.entry(to).or_default();
        if !later.covers(at, at + len) {
            kept[i] = true;
            later.add(at, at + len, &mut scratch);
        }
    }
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut run: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
    for (i, &(to, at, len)) in copies.iter().enumerate().filter(|(i, _)| kept[*i]) {
        if runs.is_empty() || run.get(&to).is_some_and(|s| s.meets(at, at + len)) {
            runs.push(Vec::new());
            run.clear();
        }
        run.entry(to).or_default().add(at, at + len, &mut scratch);
        if let Some(last) = runs.last_mut() {
            last.push(i);
        }
    }
    runs
}

#[test]
fn copy_runs_matches_reference_fuzz() {
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let fixed: Vec<Vec<(usize, u64, u64)>> = vec![
        vec![],
        vec![(1, 0, 16)],
        vec![(1, 0, 20), (1, 0, 10), (1, 10, 10)],
        vec![(1, 5, 10), (1, 0, 10), (1, 10, 10)],
        vec![(1, 0, 10), (1, 10, 10), (1, 5, 10)],
        vec![(1, 5, 0), (1, 0, 5), (1, 5, 10)],
        vec![(1, 0, 5), (1, 5, 0), (1, 5, 10)],
        vec![(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
    ];
    for case in &fixed {
        let expected = copy_runs_ref(case);
        let actual = copy_runs_core(case.len(), |i| case[i]);
        assert_eq!(actual, expected, "fixed case failed: {case:?}");
    }
    for _ in 0..2000 {
        let n = (next() % 40) as usize;
        let bufs = 1 + (next() % 5) as usize;
        let max_off = 1 + (next() % 64);
        let mut case = Vec::with_capacity(n);
        for _ in 0..n {
            let to = 1 + (next() as usize % bufs);
            let at = next() % max_off;
            let len = if next() % 20 == 0 { 0 } else { 1 + (next() % 16) };
            case.push((to, at, len));
        }
        let expected = copy_runs_ref(&case);
        let actual = copy_runs_core(case.len(), |i| case[i]);
        assert_eq!(actual, expected, "fuzz case failed: {case:?}");
    }
}

#[test]
fn copy_runs_final_superseding_fast_path_and_reserve_growth() {
    // 20 smaller writes all covered by the final full-range copy -> single run `[19]`.
    let mut covered: Vec<(usize, u64, u64)> = (0..19)
        .map(|i| (42, (i as u64) * 16, if i == 7 { 0 } else { 32 }))
        .collect();
    covered.push((42, 0, 1024));
    assert_eq!(copy_runs_core(covered.len(), |i| covered[i]), vec![vec![19]]);
    assert_eq!(copy_runs_core(covered.len(), |i| covered[i]), copy_runs_ref(&covered));

    // Near-miss: one earlier copy extends 1 byte past the final copy's end.
    let mut past_end = covered.clone();
    past_end[10] = (42, 1000, 25);
    assert_eq!(copy_runs_core(past_end.len(), |i| past_end[i]), copy_runs_ref(&past_end));

    // Near-miss: one earlier copy targets a different destination buffer.
    let mut other_buf = covered.clone();
    other_buf[5] = (99, 0, 16);
    assert_eq!(copy_runs_core(other_buf.len(), |i| other_buf[i]), copy_runs_ref(&other_buf));

    // Exercise TLS `items.reserve(n)` growth across increasing batch sizes (64 -> 96 -> 160).
    for n in [16usize, 64, 96, 160] {
        let case: Vec<(usize, u64, u64)> = (0..n).map(|i| (1, (i as u64) * 8, 8)).collect();
        assert_eq!(copy_runs_core(case.len(), |i| case[i]), copy_runs_ref(&case));
    }
}

#[test]
fn sort_dominant_copy_items_matches_full_sort_and_respects_bounds() {
    let mut input: Vec<(usize, u64, u64)> = (0..1024u64)
        .map(|i| {
            let dst = match i % 32 {
                1 => 0,
                3 => usize::MAX,
                _ => 42,
            };
            (dst, (i * 317 % 1024) * 256, 128)
        })
        .collect();
    // Add duplicate offsets, overlaps, and a 48-bit boundary offset.
    input.extend_from_within(..61);
    input.extend([
        (42, 32, 129),
        (42, 32, 100),
        (42, (1u64 << 48) - 1, 131073),
    ]);
    let mut scratch = Vec::new();
    for (at, expect_compact) in [((1u64 << 48) - 1, true), (1u64 << 48, false), (u64::MAX - 1, false)] {
        input.last_mut().unwrap().1 = at;
        let get = |i: usize| input[i];
        let before: Vec<_> = input
            .iter()
            .enumerate()
            .map(|(i, &(d, a, len))| (d, a, a.saturating_add(len), i as u32))
            .collect();
        let mut items = before.clone();
        assert_eq!(sort_dominant_copy_items(&mut items, &mut scratch, &get), expect_compact);
        if expect_compact {
            assert!(items.is_sorted_by_key(|x| (x.0, x.1)));
            items.sort_unstable_by_key(|x| x.3);
        }
        assert_eq!(items, before);
        // Full copy_runs_core output must match reference even across dominant sort.
        if at < (1u64 << 48) {
            assert_eq!(copy_runs_core(input.len(), get), copy_runs_ref(&input));
        }
    }
    // >25% non-dominant falls back cleanly without mutating items.
    let non_dom: Vec<(usize, u64, u64)> = (0..600usize)
        .map(|i| (if i % 3 == 0 { 99 } else { 42 }, (i as u64) * 64, 32))
        .collect();
    let before: Vec<_> = non_dom
        .iter()
        .enumerate()
        .map(|(i, &(d, a, len))| (d, a, a.saturating_add(len), i as u32))
        .collect();
    let mut items = before.clone();
    assert!(!sort_dominant_copy_items(&mut items, &mut scratch, &|i| non_dom[i]));
    assert_eq!(items, before);
}
