use super::merge_release_ranges;
use std::borrow::Cow;

#[test]
fn duplicate_ranges_keep_the_borrowed_slice() {
    let back = [(4, 8), (12, 16)];
    let closed = [(4, 8), (12, 16)];
    let mut merged = Cow::Borrowed(&back[..]);
    let mut duplicates = Vec::new();

    merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

    assert!(matches!(merged, Cow::Borrowed(_)));
    assert_eq!(&*merged, &back);
    assert_eq!(duplicates, closed);
}

#[test]
fn new_ranges_clone_only_when_the_merge_is_needed() {
    let back = [(4, 8), (12, 16)];
    let closed = [(4, 8), (20, 24)];
    let mut merged = Cow::Borrowed(&back[..]);
    let mut duplicates = Vec::new();

    merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

    assert!(matches!(merged, Cow::Owned(_)));
    assert_eq!(&*merged, &[(4, 8), (12, 16), (20, 24)]);
    assert_eq!(duplicates, [(4, 8)]);
}
