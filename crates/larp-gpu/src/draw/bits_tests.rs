use super::Bits;
use crate::host::KEEP_BYTES;

#[test]
fn clear_releases_oversized_bitmap_storage() {
    let mut bits = Bits::default();
    bits.words = Vec::with_capacity(KEEP_BYTES / std::mem::size_of::<u64>() + 1);
    bits.set = Vec::with_capacity(KEEP_BYTES / std::mem::size_of::<u32>() + 1);
    bits.words.push(1);
    bits.set.push(0);

    assert!(bits.words.capacity() * std::mem::size_of::<u64>() > KEEP_BYTES);
    assert!(bits.set.capacity() * std::mem::size_of::<u32>() > KEEP_BYTES);

    bits.clear();

    assert_eq!(bits.words.capacity(), 0);
    assert_eq!(bits.set.capacity(), 0);
    assert!(bits.words.is_empty());
    assert!(bits.set.is_empty());
}

#[test]
fn clear_keeps_reasonable_bitmap_capacity_and_zeroes_words() {
    let mut bits = Bits::default();
    bits.words = Vec::with_capacity(8);
    bits.set = Vec::with_capacity(8);
    bits.words.push(0b101);
    bits.set.push(0);
    let words_capacity = bits.words.capacity();
    let set_capacity = bits.set.capacity();

    bits.clear();

    assert!(bits.words.iter().all(|&w| w == 0));
    assert!(bits.set.is_empty());
    assert_eq!(bits.words.capacity(), words_capacity);
    assert_eq!(bits.set.capacity(), set_capacity);
}
