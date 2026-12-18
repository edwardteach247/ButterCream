//! Edits the two known RBF resources using bytes read from the title.
//! Offsets are relative to the complete, hash-checked Series 1.0.2.1 resources
//! (`larpcity/larp` #2530, GPL-3.0-or-later).

use std::{ops::Range, sync::OnceLock};

pub(super) const PREFIX_LEN: usize = 4096;
/// Byte span of the stock `PREFAB_List_Item_Settings` row cloned by [`screen`]
/// to create `PREFAB_List_Item_LarpSettings`.
const SCREEN_ROW_SPAN: Range<usize> = 42_533..49_476;

pub(super) struct Resource {
    prefix: &'static str,
    original: &'static str,
    pub size: usize,
    edit: fn(&[u8]) -> Vec<u8>,
    /// Whether `crate::exitgame::patch_inflated` may have rewritten
    /// `ExitGameVisible` -> `SavingAvailable` inside this resource before the
    /// pause reader opens it.
    allow_exitgame: bool,
    pub patched: OnceLock<Vec<u8>>,
}

impl Resource {
    pub fn matches(&self, prefix: blake3::Hash) -> bool {
        prefix.to_hex().as_str() == self.prefix
    }

    pub fn patch(&self, original: &[u8]) -> Option<Vec<u8>> {
        if blake3::hash(original).to_hex().as_str() == self.original {
            return Some((self.edit)(original));
        }
        if !self.allow_exitgame {
            return None;
        }
        let mut restored = original.to_vec();
        let name_range = crate::exitgame::undo_in_place_for_verify(&mut restored)?;
        if blake3::hash(&restored).to_hex().as_str() != self.original {
            return None;
        }
        if name_range.start < SCREEN_ROW_SPAN.end && name_range.end > SCREEN_ROW_SPAN.start {
            tracing::warn!(
                range = ?name_range,
                clone_span = ?SCREEN_ROW_SPAN,
                "pause menu: exitgame binding overlaps cloned Settings row; skipping Settings PC patch"
            );
            return None;
        }
        Some((self.edit)(original))
    }
}

pub(super) static RESOURCES: [Resource; 2] = [
    Resource {
        prefix: "60a78c146b9d12f379a708de591e7bb83165c218541c32ced23c6c14438ceebd",
        original: "59c81740e002a54dceca862864511dc964e4be007b849cf9b01739eec336feb5",
        size: 106_766,
        edit: screen,
        allow_exitgame: true,
        patched: OnceLock::new(),
    },
    Resource {
        prefix: "0f78236c8ecf2d1c0c363416a0a29638e1fdd687cbba7749a5dd0f3f897875f0",
        original: "22339b366acc34cad6db56ebf0ce7b7a7be8a9aa7a6ee0f015c8555ae278a0d4",
        size: 10_614,
        edit: flow,
        allow_exitgame: false,
        patched: OnceLock::new(),
    },
];

fn clone_object(
    source: &[u8],
    span: Range<usize>,
    edits: &[(Range<usize>, &str, bool)],
) -> Vec<u8> {
    let mut result = Vec::new();
    let mut cursor = span.start;
    for (range, value, nul_terminated) in edits {
        result.extend_from_slice(&source[cursor..range.start]);
        if *nul_terminated {
            result.extend_from_slice(&((value.len() + 1) as u32).to_le_bytes());
            result.extend_from_slice(value.as_bytes());
            result.push(0);
        } else {
            result.extend_from_slice(&(value.len() as u16).to_le_bytes());
            result.extend_from_slice(value.as_bytes());
        }
        cursor = range.end;
    }
    result.extend_from_slice(&source[cursor..span.end]);
    result
}

fn screen(source: &[u8]) -> Vec<u8> {
    let row = clone_object(
        source,
        SCREEN_ROW_SPAN,
        &[
            (43_104..43_120, "to_larp_settings", true),
            (44_918..44_948, "PREFAB_List_Item_LarpSettings", true),
            (46_404..46_423, "index_game", true),
            (46_897..46_922, "index_game_focus", true),
            (48_906..48_922, "LARP_PAUSE_SETTINGS", true),
        ],
    );
    let (before, after) = source.split_at(SCREEN_ROW_SPAN.end);
    [before, &row, after].concat()
}

fn flow(source: &[u8]) -> Vec<u8> {
    let link = clone_object(
        source,
        3_909..3_983,
        &[
            (3_919..3_932, "to_larp_settings", false),
            (3_958..3_975, "larp_settings_event", true),
        ],
    );
    let event = clone_object(
        source,
        8_026..8_187,
        &[
            (8_044..8_063, "larp_settings_event", true),
            (8_111..8_125, "LARP_OPEN_SETTINGS", true),
        ],
    );
    let return_link = clone_object(source, 5_436..5_540, &[(5_454..5_460, "next", false)]);
    let close_objects = [0xff; 4];
    [
        &source[..3_983],
        &link,
        &source[3_983..10_323],
        &event,
        &return_link,
        &close_objects,
        &source[10_323..],
    ]
    .concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(size: usize, fields: &[(Range<usize>, bool)]) -> Vec<u8> {
        let mut state = 0x1234_5678u32;
        let mut bytes: Vec<u8> = (0..size)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        for (span, nul_terminated) in fields {
            let field = &mut bytes[span.clone()];
            field.fill(b'x');
            if *nul_terminated {
                let len = (field.len() - 4) as u32;
                field[..4].copy_from_slice(&len.to_le_bytes());
                *field.last_mut().unwrap() = 0;
            } else {
                let len = (field.len() - 2) as u16;
                field[..2].copy_from_slice(&len.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn screen_clones_one_row_and_preserves_surrounding_bytes() {
        let source = fixture(
            106_766,
            &[
                (43_104..43_120, true),
                (44_918..44_948, true),
                (46_404..46_423, true),
                (46_897..46_922, true),
                (48_906..48_922, true),
            ],
        );
        let expected = [
            &source[..49_476],
            &source[42_533..43_104],
            b"\x11\0\0\0to_larp_settings\0",
            &source[43_120..44_918],
            b"\x1e\0\0\0PREFAB_List_Item_LarpSettings\0",
            &source[44_948..46_404],
            b"\x0b\0\0\0index_game\0",
            &source[46_423..46_897],
            b"\x11\0\0\0index_game_focus\0",
            &source[46_922..48_906],
            b"\x14\0\0\0LARP_PAUSE_SETTINGS\0",
            &source[48_922..49_476],
            &source[49_476..],
        ]
        .concat();
        assert_eq!(screen(&source).as_slice(), expected.as_slice());
    }

    #[test]
    fn flow_inserts_links_and_event_and_preserves_surrounding_bytes() {
        let source = fixture(
            10_614,
            &[
                (3_919..3_932, false),
                (3_958..3_975, true),
                (8_044..8_063, true),
                (8_111..8_125, true),
                (5_454..5_460, false),
            ],
        );
        let expected = [
            &source[..3_983],
            &source[3_909..3_919],
            b"\x10\0to_larp_settings",
            &source[3_932..3_958],
            b"\x14\0\0\0larp_settings_event\0",
            &source[3_975..3_983],
            &source[3_983..10_323],
            &source[8_026..8_044],
            b"\x14\0\0\0larp_settings_event\0",
            &source[8_063..8_111],
            b"\x13\0\0\0LARP_OPEN_SETTINGS\0",
            &source[8_125..8_187],
            &source[5_436..5_454],
            b"\x04\0next",
            &source[5_460..5_540],
            &[0xff; 4],
            &source[10_323..],
        ]
        .concat();
        assert_eq!(flow(&source).as_slice(), expected.as_slice());
    }

    #[test]
    fn matching_prefix_does_not_bypass_the_full_hash() {
        let mut source = fixture(10_614, &[]);
        let prefix = blake3::hash(&source[..PREFIX_LEN]);
        let resource = Resource {
            prefix: Box::leak(prefix.to_hex().to_string().into_boxed_str()),
            original: Box::leak(blake3::hash(&source).to_hex().to_string().into_boxed_str()),
            size: source.len(),
            edit: |_| vec![1],
            allow_exitgame: false,
            patched: OnceLock::new(),
        };
        assert!(resource.matches(prefix));
        assert_eq!(resource.patch(&source), Some(vec![1]));

        *source.last_mut().unwrap() ^= 1;
        assert_eq!(source.len(), resource.size);
        assert!(resource.matches(blake3::hash(&source[..PREFIX_LEN])));
        assert_eq!(resource.patch(&source), None);
    }

    #[test]
    fn screen_accepts_exitgame_patch_preserves_saving_available_and_rejects_corruption() {
        let binding = crate::exitgame::binding_bytes();
        let patched_binding = crate::exitgame::patched_binding_bytes();
        for binding_at in [10_000usize, 70_000usize] {
            assert!(binding_at + binding.len() <= SCREEN_ROW_SPAN.start || binding_at >= SCREEN_ROW_SPAN.end);
            let mut stock = fixture(106_766, &[]);
            stock[binding_at..binding_at + binding.len()].copy_from_slice(binding);
            let resource = Resource {
                prefix: Box::leak(blake3::hash(&stock[..PREFIX_LEN]).to_hex().to_string().into_boxed_str()),
                original: Box::leak(blake3::hash(&stock).to_hex().to_string().into_boxed_str()),
                size: stock.len(),
                edit: screen,
                allow_exitgame: true,
                patched: OnceLock::new(),
            };

            let mut with_exit = stock.clone();
            assert!(crate::exitgame::apply_binding_in_place_for_test(&mut with_exit));
            assert_eq!(with_exit.len(), stock.len());

            let out = resource.patch(&with_exit).expect("exitgame-patched screen validates");
            let count_saving = out.windows(b"SavingAvailable".len()).filter(|w| *w == b"SavingAvailable").count();
            assert_eq!(count_saving, 1, "SavingAvailable must stay active without duplicating onto LarpSettings");
            assert_eq!(out.windows(patched_binding.len()).filter(|w| *w == patched_binding).count(), 1);
            assert!(out.windows(b"PREFAB_List_Item_LarpSettings".len()).any(|w| w == b"PREFAB_List_Item_LarpSettings"));

            // Unrelated single-bit corruption is still rejected even when exitgame binding matches.
            let mut corrupted = with_exit.clone();
            corrupted[5_000] ^= 1;
            assert_eq!(resource.patch(&corrupted), None);

            // Non-screen resources (`allow_exitgame: false`) reject the exitgame mutation.
            let flow_like = Resource {
                prefix: resource.prefix,
                original: resource.original,
                size: resource.size,
                edit: screen,
                allow_exitgame: false,
                patched: OnceLock::new(),
            };
            assert_eq!(flow_like.patch(&with_exit), None);
        }

        // Overlapping `SCREEN_ROW_SPAN` is rejected so `SavingAvailable` cannot be duplicated.
        let overlap_at = 43_500usize;
        let mut stock = fixture(106_766, &[]);
        stock[overlap_at..overlap_at + binding.len()].copy_from_slice(binding);
        let resource = Resource {
            prefix: Box::leak(blake3::hash(&stock[..PREFIX_LEN]).to_hex().to_string().into_boxed_str()),
            original: Box::leak(blake3::hash(&stock).to_hex().to_string().into_boxed_str()),
            size: stock.len(),
            edit: screen,
            allow_exitgame: true,
            patched: OnceLock::new(),
        };
        let mut with_exit = stock.clone();
        assert!(crate::exitgame::apply_binding_in_place_for_test(&mut with_exit));
        assert_eq!(resource.patch(&with_exit), None);

        // Sanity check the cloned Settings prefab field length matches `PREFAB_List_Item_Settings\0`.
        assert_eq!(44_948 - 44_918, 4 + b"PREFAB_List_Item_Settings\0".len());
    }
}
