//! Pure RenderGraph transient resource interval-coloring alias packer (`FN2-MEM.5`).

/// Standard D3D12 placed resource alignment / page granularity (64 KiB).
pub const TRANSIENT_PAGE_BYTES: u64 = 64 << 10;

/// Returns `true` for DXGI `R8G8B8A8` formats excluded from aliasing while
/// DLSS Ray Reconstruction is active (`W18A-6`: `TYPELESS=27`, `UNORM=28`, `UNORM_SRGB=29`).
#[inline]
pub const fn is_dlss_rr_gbuffer_rgba8(dxgi_format: u32) -> bool {
    matches!(dxgi_format, 27 | 28 | 29)
}

/// Pure RenderGraph lifetime interval input for [`TransientAliasPacker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransientInterval {
    pub id: u64,
    pub size: u64,
    pub alignment: u64,
    pub first_pass: usize,
    pub last_pass: usize,
    pub can_alias: bool,
    pub is_buffer: bool,
    pub dxgi_format: u32,
}

/// Output of [`TransientAliasPacker::pack`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransientAliasPlan {
    pub offsets: Vec<u64>,
    pub unaliased_bytes: u64,
    pub packed_bytes: u64,
    pub saved_bytes: u64,
}

/// Largest-first greedy interval colorer for pass-disjoint RenderGraph transient resources.
#[derive(Clone, Copy, Debug, Default)]
pub struct TransientAliasPacker {
    pub page_bytes: u64,
}

impl TransientAliasPacker {
    pub const fn new(page_bytes: u64) -> Self {
        Self { page_bytes }
    }

    pub fn pack(&self, items: &[TransientInterval], rr_active: bool) -> TransientAliasPlan {
        let page = self.page_bytes.max(1);
        let n = items.len();
        let mut offsets = vec![0u64; n];
        let mut unaliased_bytes = 0u64;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(items[i].size), items[i].id));
        let mut placed: Vec<(u64, u64, usize, usize, bool)> = Vec::with_capacity(n);
        let mut ends: Vec<u64> = vec![0];
        for &i in &order {
            let it = items[i];
            let align = it.alignment.max(page);
            let size = it.size.next_multiple_of(page);
            unaliased_bytes = unaliased_bytes.saturating_add(size);
            let rr_excl = rr_active && !it.is_buffer && is_dlss_rr_gbuffer_rgba8(it.dxgi_format);
            let eligible = it.can_alias && !rr_excl && size > 0;
            let at = ends
                .iter()
                .map(|&e| e.next_multiple_of(align))
                .find(|&cand| {
                    let cand_end = cand.saturating_add(size);
                    placed.iter().all(|&(p0, p1, f0, l0, p_elig)| {
                        if p1 <= cand || p0 >= cand_end {
                            return true;
                        }
                        eligible && p_elig && (it.last_pass < f0 || l0 < it.first_pass)
                    })
                })
                .unwrap_or_else(|| {
                    placed
                        .iter()
                        .map(|p| p.1)
                        .max()
                        .unwrap_or(0)
                        .next_multiple_of(align)
                });
            offsets[i] = at;
            let end = at.saturating_add(size);
            placed.push((at, end, it.first_pass, it.last_pass, eligible));
            if let Err(pos) = ends.binary_search(&end) {
                ends.insert(pos, end);
            }
        }
        let packed_bytes = placed.iter().map(|p| p.1).max().unwrap_or(0);
        TransientAliasPlan {
            offsets,
            unaliased_bytes,
            packed_bytes,
            saved_bytes: unaliased_bytes.saturating_sub(packed_bytes),
        }
    }
}

/// Convenience helper using standard 64 KiB D3D12 placement granularity.
pub fn pack_transient_intervals(
    items: &[TransientInterval],
    rr_active: bool,
) -> TransientAliasPlan {
    TransientAliasPacker::new(TRANSIENT_PAGE_BYTES).pack(items, rr_active)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_packer_shares_disjoint_lifetimes_and_excludes_rr_rgba8() {
        let mib = |n: u64| n << 20;
        let items = [
            TransientInterval {
                id: 1,
                size: mib(8),
                alignment: TRANSIENT_PAGE_BYTES,
                first_pass: 0,
                last_pass: 1,
                can_alias: true,
                is_buffer: false,
                dxgi_format: 28, // R8G8B8A8_UNORM
            },
            TransientInterval {
                id: 2,
                size: mib(8),
                alignment: TRANSIENT_PAGE_BYTES,
                first_pass: 2,
                last_pass: 3,
                can_alias: true,
                is_buffer: false,
                dxgi_format: 26, // R11G11B10_FLOAT
            },
            TransientInterval {
                id: 3,
                size: mib(8),
                alignment: TRANSIENT_PAGE_BYTES,
                first_pass: 4,
                last_pass: 5,
                can_alias: true,
                is_buffer: false,
                dxgi_format: 26,
            },
        ];

        let no_rr = pack_transient_intervals(&items, false);
        assert_eq!(no_rr.unaliased_bytes, mib(24));
        assert_eq!(no_rr.packed_bytes, mib(8));
        assert_eq!(no_rr.saved_bytes, mib(16));

        let with_rr = pack_transient_intervals(&items, true);
        assert_eq!(with_rr.packed_bytes, mib(16));
        assert_eq!(with_rr.saved_bytes, mib(8));
        assert_eq!(with_rr.offsets[1], with_rr.offsets[2]);
        assert_ne!(with_rr.offsets[0], with_rr.offsets[1]);
    }
}
