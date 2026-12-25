// Ported from larp-more-better v0.8.1 (GPL-3.0-or-later); the raw reflections are Beer by Foxhound's.
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_SHADER_RESOURCE_VIEW_DESC, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::*;

use super::energy::{
    ComputePass, OutputState, PACKING, PackedTarget, Prepared, ReadView, WriteView, cached_pass,
    check_extent, check_texture, groups, packed_outputs, tint_flags, title_view,
};

#[derive(Clone, Copy)]
pub(crate) enum Layer {
    Water,
    Alpha,
}

pub(crate) struct Inputs<'a> {
    pub samples: &'a ID3D12Resource,
    pub sample_format: DXGI_FORMAT,
    pub sample_srv: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    pub owners: &'a ID3D12Resource,
    pub owner_srv: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
}

const ROOT: &str = "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=2))";
static PASS: OnceLock<Result<ComputePass, &'static str>> = OnceLock::new();

fn pass() -> Result<&'static ComputePass, &'static str> {
    cached_pass(&PASS, ROOT, PACKING, SOURCE)
}

pub(crate) fn prepare() -> Result<(), &'static str> {
    pass().map(|_| ())
}

/// Inputs must be compute-readable and both output bindings must be in unordered-access state.
pub(crate) fn plan<'a>(
    layer: Layer,
    inputs: Inputs<'a>,
    targets: [PackedTarget<'a>; 2],
    extent: [u32; 2],
    keep_mask: u16,
    tint: f32,
) -> Result<Prepared<'a, 2, 2, 4>, &'static str> {
    let (reads, writes, words) = bindings(layer, inputs, targets, extent, keep_mask, tint)?;
    pass()?.plan(reads, writes, words, groups(extent, 8), OutputState::Uav)
}

pub(crate) struct ColorPass<'a> {
    pub inputs: Inputs<'a>,
    pub targets: [PackedTarget<'a>; 2],
    pub extent: [u32; 2],
}

pub(crate) struct ColorPlan<'a> {
    pub opaque: super::energy::Plan<'a>,
    pub water: Option<Prepared<'a, 2, 2, 4>>,
    pub alpha: Option<Prepared<'a, 2, 2, 4>>,
}

/// Reserves the available color passes together, so they can record at their respective resolve sites.
pub(crate) fn plan_color<'a>(
    opaque_inputs: super::energy::Inputs<'a>,
    opaque_targets: [PackedTarget<'a>; 2],
    opaque_extent: [u32; 2],
    params: super::energy::Params<'a>,
    count_words: Option<u64>,
    water: Option<ColorPass<'a>>,
    alpha: Option<ColorPass<'a>>,
) -> Result<ColorPlan<'a>, &'static str> {
    let keep_mask = params.keep_mask;
    let tint = params.tint;
    let opaque = super::energy::plan(
        opaque_inputs,
        opaque_targets,
        opaque_extent,
        params,
        count_words,
    )?;
    let layer = |kind, pass: ColorPass<'a>| {
        plan(
            kind,
            pass.inputs,
            pass.targets,
            pass.extent,
            keep_mask,
            tint,
        )
    };
    let water = water.map(|pass| layer(Layer::Water, pass)).transpose()?;
    let alpha = alpha.map(|pass| layer(Layer::Alpha, pass)).transpose()?;
    Ok(ColorPlan {
        opaque,
        water,
        alpha,
    })
}

fn bindings<'a>(
    layer: Layer,
    inputs: Inputs<'a>,
    targets: [PackedTarget<'a>; 2],
    extent: [u32; 2],
    keep_mask: u16,
    tint: f32,
) -> Result<([ReadView<'a>; 2], [WriteView<'a>; 2], [u32; 4]), &'static str> {
    let tint = tint_flags(tint, 1)?;
    check_extent(extent)?;
    if !matches!(
        inputs.sample_format,
        DXGI_FORMAT_R11G11B10_FLOAT
            | DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R32G32B32A32_FLOAT
    ) {
        return Err("raw reflection layer sample format is invalid");
    }
    if inputs.sample_srv.is_none() {
        check_texture(inputs.samples, extent, inputs.sample_format)?;
    }
    let sample_srv = inputs.sample_srv.map(|mut view| {
        view.Format = inputs.sample_format;
        view
    });
    check_texture(inputs.owners, extent, DXGI_FORMAT_R32_UINT)?;
    let owner_srv = inputs.owner_srv.map(|mut view| {
        view.Format = DXGI_FORMAT_R32_UINT;
        view
    });
    let shift = match layer {
        Layer::Water => 8,
        Layer::Alpha => 4,
    };
    let flags = u32::from(matches!(layer, Layer::Water))
        | tint
        | (u32::from(targets[0].resource != targets[1].resource) << 2);
    let reads = [
        title_view(inputs.samples, extent, sample_srv)?,
        if owner_srv.is_some() {
            title_view(inputs.owners, extent, owner_srv)?
        } else {
            ReadView::texture(inputs.owners, DXGI_FORMAT_R32_UINT)
        },
    ];
    let writes = packed_outputs(targets, extent)?;
    Ok((
        reads,
        writes,
        [
            extent[0],
            extent[1],
            u32::from((keep_mask >> shift) & 7),
            flags,
        ],
    ))
}

const SOURCE: &str = r#"
cbuffer Set : register(b0) {
    uint2 extent;
    uint count;
    uint flags;
};
Texture2D<float4> samples : register(t0);
Texture2D<uint> owners : register(t1);
RWTexture2D<uint> lit : register(u0);
RWTexture2D<uint> second_lit : register(u1);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= extent)) return;

    uint word = owners[id.xy];
    bool filled = (word & (1u << 29u)) != 0u;
    if (word == 0xffffffffu || (filled && count == 0u && (flags & 1u) != 0u)) return;

    // 3x3 neighbor-mean adaptive reflection clamp (09-darner 3918ba48):
    // isolated fireflies rescale proportionally to max(48.0, mean3x3(min(peak, 1024.0)))
    // while bright sunlit clouds (256+) survive intact. Bitwise IEEE-754 finite guard.
    // Avoid `continue` inside `[unroll]` for strict fxc cs_5_1 codegen reliability.
    float around = 0.0;
    float near_count = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 at = int2(id.xy) + int2(dx, dy);
            bool in_bounds = (dx != 0 || dy != 0)
                && at.x >= 0 && at.y >= 0
                && at.x < int(extent.x) && at.y < int(extent.y);
            if (in_bounds) {
                uint near_word = owners[at];
                bool near_filled = (near_word & (1u << 29u)) != 0u;
                bool near_valid = near_word != 0xffffffffu
                    && !(near_filled && count == 0u && (flags & 1u) != 0u);
                if (near_valid) {
                    float3 c = samples[at].rgb;
                    if (all((asuint(c) & 0x7F800000u) != 0x7F800000u)) {
                        around += min(max(0.0, max(c.r, max(c.g, c.b))), 1024.0);
                        near_count += 1.0;
                    }
                }
            }
        }
    }
    float limit = max(48.0, near_count > 0.0 ? around / near_count : 0.0);
    float3 color = samples[id.xy].rgb;
    bool3 finite_c = (asuint(color) & 0x7F800000u) != 0x7F800000u;
    color = float3(
        finite_c.r ? clamp(color.r, 0.0, 65408.0) : 0.0,
        finite_c.g ? clamp(color.g, 0.0, 65408.0) : 0.0,
        finite_c.b ? clamp(color.b, 0.0, 65408.0) : 0.0
    );
    float raw_top = max(color.r, max(color.g, color.b));
    if (raw_top > limit) color *= limit / raw_top;
    float scale = 1.0;
    if ((word & (1u << 31u)) != 0u) {
        uint tag = (word >> 24u) & 3u;
        if (filled && count != 0u && count != 4u) {
            scale = 0.0;
        } else if (count == 7u) {
            scale = 4.0 / float(tag + 1u);
        } else if (count >= 5u) {
            scale = exp2(float(4u - tag));
        } else if (count != 0u) {
            scale = 4.0 / float(count);
        }
    }
    color *= scale;
    float peak = max(color.r, max(color.g, color.b));
    if (scale > 1.0 && peak > 24.0) color *= 24.0 / peak;
    color.r = (flags & 2u) != 0u ? color.r * tint_scale(flags) : color.r;

    uint packed = pack_title_rgb9e5(color);
    lit[id.xy] = packed;
    if ((flags & 4u) != 0u) second_lit[id.xy] = packed;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rrraw::energy::tests::{Fixture, READ, bytes_u32, packed, r11g11b10_power};
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;

    #[test]
    fn rrraw_layers_own_sample_masks_bounds_and_second_output() {
        let alloc = [5, 1];
        let extent = [4, 1];
        let sentinel = 0xdeadbeef;
        let mut f = Fixture::new();
        let pass = f.pass(ROOT, PACKING, SOURCE);
        let unguarded = f.pass(
            ROOT,
            PACKING,
            &SOURCE.replace("    if (any(id.xy >= extent)) return;", ""),
        );
        let color = f.texture(
            alloc,
            DXGI_FORMAT_R11G11B10_FLOAT,
            4,
            &bytes_u32([r11g11b10_power(0); 5]),
            READ,
            false,
        );
        let owner = f.texture(
            alloc,
            DXGI_FORMAT_R32_UINT,
            4,
            &bytes_u32([u32::MAX, 0x80000000, 0xa0000000, 0x40000000, 0x80000000]),
            READ,
            false,
        );
        let make_outputs = |f: &mut Fixture| {
            std::array::from_fn(|_| {
                f.texture(
                    alloc,
                    DXGI_FORMAT_R32_UINT,
                    4,
                    &bytes_u32([sentinel; 5]),
                    UAV,
                    true,
                )
            })
        };
        let dispatch =
            |f: &mut Fixture, pass: &ComputePass, layer, targets: &[ID3D12Resource; 2], mask| {
                let input = Inputs {
                    samples: &color,
                    sample_format: DXGI_FORMAT_R11G11B10_FLOAT,
                    sample_srv: None,
                    owners: &owner,
                    owner_srv: None,
                };
                let (reads, writes, words) = bindings(
                    layer,
                    input,
                    targets.each_ref().map(packed),
                    extent,
                    mask,
                    1.0,
                )
                .unwrap();
                f.dispatch(
                    pass,
                    &reads,
                    &writes,
                    &words,
                    groups(extent, 8),
                    OutputState::Uav,
                );
            };
        let water = make_outputs(&mut f);
        dispatch(&mut f, &pass, Layer::Water, &water, 0x010);
        let alpha = make_outputs(&mut f);
        dispatch(&mut f, &pass, Layer::Alpha, &alpha, 0x010);
        let control = make_outputs(&mut f);
        dispatch(&mut f, &unguarded, Layer::Alpha, &control, 0x010);
        let read =
            |targets: &[ID3D12Resource; 2]| targets.each_ref().map(|out| f.read(out, 4, UAV));
        let (water, alpha, control) = (read(&water), read(&alpha), read(&control));
        f.run();
        let own = 0x84020100;
        let four_times_own = 0x94020100;
        for (water, alpha, control) in water
            .into_iter()
            .zip(alpha)
            .zip(control)
            .map(|((w, a), c)| (w, a, c))
        {
            assert_eq!(water.u32_words(), [sentinel, own, sentinel, own, sentinel]);
            assert_eq!(
                alpha.u32_words(),
                [sentinel, four_times_own, 0, own, sentinel]
            );
            assert_eq!(control.u32_words()[4], four_times_own);
        }
    }

    #[test]
    fn rrraw_layers_tint_red_at_the_requested_scale() {
        let size = [1, 1];
        let mut f = Fixture::new();
        let pass = f.pass(ROOT, PACKING, SOURCE);
        let legacy_source = SOURCE.replace("color.r * tint_scale(flags)", "color.r * 1.3");
        assert_ne!(SOURCE, legacy_source);
        let legacy = f.pass(ROOT, PACKING, &legacy_source);
        let samples = f.texture(
            size,
            DXGI_FORMAT_R11G11B10_FLOAT,
            4,
            &bytes_u32([r11g11b10_power(0)]),
            READ,
            false,
        );
        let owners = f.texture(
            size,
            DXGI_FORMAT_R32_UINT,
            4,
            &bytes_u32([0x80000000]),
            READ,
            false,
        );
        let targets = std::array::from_fn(|_| {
            f.texture(
                size,
                DXGI_FORMAT_R32_UINT,
                4,
                &bytes_u32([u32::MAX]),
                UAV,
                true,
            )
        });
        let inputs = || Inputs {
            samples: &samples,
            sample_format: DXGI_FORMAT_R11G11B10_FLOAT,
            sample_srv: None,
            owners: &owners,
            owner_srv: None,
        };
        assert_eq!(
            plan(
                Layer::Alpha,
                inputs(),
                targets.each_ref().map(packed),
                size,
                0x444,
                2.0
            )
            .err(),
            Some("raw reflection tint must be finite and in 1.0..=1.3"),
        );
        let mut results = Vec::new();
        for layer in [Layer::Water, Layer::Alpha] {
            for (pass, scale, expected) in [
                (&pass, 1.0, 0x84020100),
                (&pass, 1.125, 0x84020120),
                (&pass, 1.3, 0x8402014d),
                (&legacy, 1.0, 0x84020100),
                (&legacy, 1.125, 0x8402014d),
            ] {
                let (reads, writes, words) = bindings(
                    layer,
                    inputs(),
                    targets.each_ref().map(packed),
                    size,
                    0x444,
                    scale,
                )
                .unwrap();
                f.dispatch(pass, &reads, &writes, &words, [1, 1], OutputState::Uav);
                results.push((targets.each_ref().map(|out| f.read(out, 4, UAV)), expected));
            }
        }
        f.run();
        for (reads, expected) in results {
            assert!(reads.iter().all(|read| read.u32_words() == [expected]));
        }
    }

    fn unpack_rgb9e5_peak(word: u32) -> f32 {
        let exp = (word >> 27) as i32 - 24;
        let scale = exp2_i32(exp);
        let r = (word & 0x1ff) as f32 * scale;
        let g = ((word >> 9) & 0x1ff) as f32 * scale;
        let b = ((word >> 18) & 0x1ff) as f32 * scale;
        r.max(g).max(b)
    }

    fn exp2_i32(e: i32) -> f32 {
        2.0f32.powi(e)
    }

    #[test]
    fn rrraw_layers_adaptive_3x3_clamp_kills_fireflies_and_keeps_clouds() {
        let size = [3, 3];
        // Case 1: isolated firefly (256.0 center surrounded by 1.0) -> rescaled to 48.0 (not 0 or 256).
        let mut firefly_px = vec![[1.0f32, 1.0, 1.0, 1.0]; 9];
        firefly_px[4] = [256.0, 256.0, 256.0, 1.0];
        let firefly_bytes: Vec<u8> = firefly_px
            .iter()
            .flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        // Case 2: sunlit cloud (256.0 across 3x3) -> survives at 256.0.
        let cloud_px = vec![[256.0f32, 256.0, 256.0, 1.0]; 9];
        let cloud_bytes: Vec<u8> = cloud_px
            .iter()
            .flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        // Case 3: NaN/Inf neighbors + NaN center -> finite neighbors survive, NaN center -> 0.
        let mut nan_px = vec![[256.0f32, 256.0, 256.0, 1.0]; 9];
        nan_px[0] = [f32::NAN, 1.0, 1.0, 1.0];
        nan_px[1] = [f32::INFINITY, 1.0, 1.0, 1.0];
        nan_px[4] = [f32::NAN, 256.0, 256.0, 1.0];
        let nan_bytes: Vec<u8> = nan_px
            .iter()
            .flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes()))
            .collect();

        let run_case = |bytes: &[u8]| {
            let mut f = Fixture::new();
            let pass = f.pass(ROOT, PACKING, SOURCE);
            let owners = f.texture(
                size,
                DXGI_FORMAT_R32_UINT,
                4,
                &bytes_u32([0x80000000; 9]),
                READ,
                false,
            );
            let samples = f.texture(
                size,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                16,
                bytes,
                READ,
                false,
            );
            let targets = std::array::from_fn(|_| {
                f.texture(size, DXGI_FORMAT_R32_UINT, 4, &bytes_u32([u32::MAX; 9]), UAV, true)
            });
            let (reads, writes, words) = bindings(
                Layer::Alpha,
                Inputs {
                    samples: &samples,
                    sample_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    sample_srv: None,
                    owners: &owners,
                    owner_srv: None,
                },
                targets.each_ref().map(packed),
                size,
                0x444,
                1.0,
            )
            .unwrap();
            f.dispatch(&pass, &reads, &writes, &words, groups(size, 8), OutputState::Uav);
            let out = f.read(&targets[0], 4, UAV);
            f.run();
            out.u32_words()
        };

        let ff_words = run_case(&firefly_bytes);
        let cloud_words = run_case(&cloud_bytes);
        let nan_words = run_case(&nan_bytes);

        let ff_center = unpack_rgb9e5_peak(ff_words[4]);
        assert!(
            (ff_center - 48.0).abs() < 1.0,
            "firefly center should rescale to 48.0, got {ff_center} (out={ff_words:#x?})"
        );
        let cl_center = unpack_rgb9e5_peak(cloud_words[4]);
        assert!(
            (cl_center - 256.0).abs() < 2.0,
            "sunlit cloud center should stay 256.0, got {cl_center} (out={cloud_words:#x?})"
        );
        let nan_r = (nan_words[4] & 0x1ff) as f32;
        assert_eq!(nan_r, 0.0, "NaN red channel must be zeroed (out={nan_words:#x?})");
        let neighbor_peak = unpack_rgb9e5_peak(nan_words[5]);
        assert!(
            (neighbor_peak - 256.0).abs() < 2.0,
            "NaN/Inf neighbors must not poison mean, got {neighbor_peak} (out={nan_words:#x?})"
        );
    }
}
