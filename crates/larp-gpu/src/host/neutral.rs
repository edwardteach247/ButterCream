//! The 1x1 mid-grey texture that plain 2D shader views waiting for an upload
//! or unmade show instead of a null view's zeros, which the title's YCoCg and
//! two-channel normal shaders turn bright green (larpcity #1818, setsumi-vrc).

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// The shader-read state [`make_neutral_texture`] leaves its texture in.
pub(crate) const NEUTRAL_SHADER_READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);

/// Initial creation state chosen for the 1x1 neutral texture so Enhanced
/// Barriers never trigger legacy/Enhanced interop `id=1350` outside `COMMON`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NeutralInitial {
    Enhanced(D3D12_BARRIER_LAYOUT),
    LegacyCommon(D3D12_RESOURCE_STATES),
}

#[inline]
const fn neutral_initial_state(has_device10: bool) -> NeutralInitial {
    if has_device10 {
        NeutralInitial::Enhanced(D3D12_BARRIER_LAYOUT_COPY_DEST)
    } else {
        NeutralInitial::LegacyCommon(D3D12_RESOURCE_STATE_COMMON)
    }
}

/// Makes the 1x1 `R8G8B8A8_UNORM` mid-grey (`0x80`) stand-in texture: uploads
/// its texel on `direct_queue`, moves it to [`NEUTRAL_SHADER_READ`] and waits.
pub(crate) fn make_neutral_texture(
    device: &ID3D12Device,
    direct_queue: &ID3D12CommandQueue,
) -> windows::core::Result<ID3D12Resource> {
    // SAFETY: plain resource creation and a copy and transition on a direct
    // queue; `from` and `made` live until the fence is reached.
    unsafe {
        let buffer = |width: u64| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let tex_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        let device10 = device.cast::<ID3D12Device10>().ok();
        let started_common = match neutral_initial_state(device10.is_some()) {
            NeutralInitial::Enhanced(initial_layout) => {
                let d10 = device10.as_ref().expect("device10 checked above");
                let tex_desc1 = D3D12_RESOURCE_DESC1 {
                    Dimension: tex_desc.Dimension,
                    Alignment: tex_desc.Alignment,
                    Width: tex_desc.Width,
                    Height: tex_desc.Height,
                    DepthOrArraySize: tex_desc.DepthOrArraySize,
                    MipLevels: tex_desc.MipLevels,
                    Format: tex_desc.Format,
                    SampleDesc: tex_desc.SampleDesc,
                    Layout: tex_desc.Layout,
                    Flags: tex_desc.Flags,
                    SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
                };
                d10.CreateCommittedResource3(
                    &tex_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc1,
                    initial_layout,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    None,
                    &mut made,
                )?;
                false
            }
            NeutralInitial::LegacyCommon(initial_state) => {
                device.CreateCommittedResource(
                    &tex_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc,
                    initial_state,
                    None,
                    &mut made,
                )?;
                true
            }
        };
        let made = made.ok_or_else(windows::core::Error::empty)?;
        let mut from: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &buffer(256),
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut from,
        )?;
        let from = from.ok_or_else(windows::core::Error::empty)?;
        let mut data = std::ptr::null_mut();
        from.Map(0, None, Some(&mut data))?;
        std::ptr::write_bytes(data.cast::<u8>(), 0x80, 256);
        from.Unmap(0, None);

        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
        if started_common {
            crate::barriers::record_state_transitions(
                &list,
                &[(&made, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)],
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(made.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(from.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        let _ = std::mem::ManuallyDrop::into_inner(to.pResource);
        let _ = std::mem::ManuallyDrop::into_inner(source.pResource);
        crate::barriers::record_state_transitions(
            &list,
            &[(&made, D3D12_RESOURCE_STATE_COPY_DEST, NEUTRAL_SHADER_READ)],
        );
        list.Close()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        super::queue_execute(direct_queue, &[Some(list.cast()?)]);
        super::queue_signal(direct_queue, &fence, 1)?;
        fence.SetEventOnCompletion(1, HANDLE::default())?;
        Ok(made)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_initial_state_uses_enhanced_layout_with_device10_and_common_fallback() {
        assert_eq!(
            neutral_initial_state(true),
            NeutralInitial::Enhanced(D3D12_BARRIER_LAYOUT_COPY_DEST)
        );
        assert_eq!(
            neutral_initial_state(false),
            NeutralInitial::LegacyCommon(D3D12_RESOURCE_STATE_COMMON)
        );
    }
}
