use super::BAKE_PIXEL_SHADERS;

#[test]
fn bake_pixel_shaders_has_54_sorted_unique_hex_hashes() {
    assert_eq!(BAKE_PIXEL_SHADERS.len(), 54);
    for hash in BAKE_PIXEL_SHADERS {
        assert_eq!(hash.len(), 16, "unexpected hash length: {hash}");
        assert!(
            hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "expected lowercase hex: {hash}"
        );
    }
    for pair in BAKE_PIXEL_SHADERS.windows(2) {
        assert!(
            pair[0] < pair[1],
            "BAKE_PIXEL_SHADERS must be strictly sorted and deduplicated: {} vs {}",
            pair[0],
            pair[1]
        );
    }
}
