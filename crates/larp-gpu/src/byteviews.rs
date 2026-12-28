//! Buffer shader resource views by byte offset.
//!
//! `ID3D12Device::CreateShaderResourceView` places a buffer view by element
//! and, on Microsoft's runtime, takes none that ends past the buffer's
//! first 4 GiB: it removes the device (DXGI_ERROR_INVALID_CALL), with or
//! without the debug layer, for raw, typed and structured views alike
//! (measured on D3D12Core 10.0.26100.9278 and on the Agility SDK's
//! 1.620.2; a raw view ending at byte
//! 0xFFFFFFC0 is taken, one ending at 0xFFFFFFF0 is not; unordered access
//! views are not held to it; vkd3d-proton takes any). A view inside a
//! host copy longer than 4 GiB needs a byte offset; the buffers of pieces
//! (`crate::pieces`) are far shorter.
//!
//! `ID3D12Device15::TryCreateShaderResourceView` with
//! `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` places the view by a 64-bit
//! byte offset and size (Microsoft's `D3D12RevisedCreateViews.md`), is
//! taken anywhere in the buffer, and answers a view it refuses with an
//! error in place of the removal. It needs the Agility SDK's runtime
//! (`apps/larp` names it to the loader) and a driver that reports
//! `D3D12_OPTIONS22.CreateByteOffsetViewsSupported`. Where the device has
//! it every buffer view is made that way; where it has not (vkd3d-proton),
//! by element as before.
//!
//! `LARP_BYTE_VIEWS=0` makes every buffer view by element, as on a device
//! without them, so a device removal that goes with this path can be told
//! from one that does not (a view ending past 4 GiB is then refused again).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// `ID3D12Device15`.
const DEVICE15: GUID = GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);
/// `D3D12_FEATURE_D3D12_OPTIONS22`.
const OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
/// `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`.
const BYTE_OFFSET: D3D12_SRV_DIMENSION = D3D12_SRV_DIMENSION(12);

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` with its `D3D12_BUFFER_SRV_BYTE_OFFSET`.
#[repr(C)]
struct Desc {
    format: DXGI_FORMAT,
    dimension: D3D12_SRV_DIMENSION,
    mapping: u32,
    offset: u64,
    size: u64,
    stride: u32,
    flags: D3D12_BUFFER_SRV_FLAGS,
}
const _: () = assert!(size_of::<Desc>() == size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>());

type TryCreate =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *const Desc, D3D12_CPU_DESCRIPTOR_HANDLE) -> HRESULT;

/// The device as `ID3D12Device15`, with its `TryCreateShaderResourceView`.
struct ByOffset {
    device: IUnknown,
    create: TryCreate,
}
// SAFETY: a D3D12 device is free-threaded.
unsafe impl Send for ByOffset {}
// SAFETY: as above.
unsafe impl Sync for ByOffset {}

/// Fast lock-free pointer cache for `by_offset`:
/// `UNINIT_PTR` (1) = uninitialized, `null` = unsupported, non-null = `&'static ByOffset`.
const UNINIT_PTR: usize = 1;
static BY_OFFSET_FAST: AtomicPtr<ByOffset> = AtomicPtr::new(UNINIT_PTR as *mut ByOffset);

/// Asked of the host device once, and said.
#[inline(always)]
fn by_offset(device: &ID3D12Device) -> Option<&'static ByOffset> {
    let ptr = BY_OFFSET_FAST.load(Ordering::Acquire);
    if ptr as usize != UNINIT_PTR {
        // SAFETY: once published, `ptr` is either null or points to `&'static ByOffset` inside `BY_OFFSET`.
        return unsafe { ptr.as_ref() };
    }
    by_offset_init(device)
}

#[cold]
#[inline(never)]
fn by_offset_init(device: &ID3D12Device) -> Option<&'static ByOffset> {
    static BY_OFFSET: OnceLock<Option<ByOffset>> = OnceLock::new();
    let res = BY_OFFSET
        .get_or_init(|| {
            if std::env::var("LARP_BYTE_VIEWS").is_ok_and(|v| matches!(v.trim(), "0" | "off")) {
                tracing::info!(
                    "buffer views by byte offset: off (LARP_BYTE_VIEWS=0), every buffer view is made by element"
                );
                return None;
            }
            // `D3D12_FEATURE_DATA_D3D12_OPTIONS22`: BOOL ShaderExecutionReorderingActuallyReorders,
            // BOOL CreateByteOffsetViewsSupported, UINT Max1DDispatchSize, UINT Max1DDispatchMeshSize.
            let mut options = [0i32; 4];
            // SAFETY: writes `options` of the given size.
            let asked =
                unsafe { device.CheckFeatureSupport(OPTIONS22, options.as_mut_ptr().cast(), size_of_val(&options) as u32) };
            let ser_actually_reorders = asked.is_ok() && options[0] != 0 && !crate::hostcaps::pretend_pascal();
            let supported = asked.is_ok() && options[1] != 0 && !crate::hostcaps::pretend_pascal();
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: a live device; `raw` takes a reference of its own.
            let device15 = unsafe { device.query(&DEVICE15, &mut raw) }
                .ok()
                .ok()
                .filter(|()| !raw.is_null())
                // SAFETY: the reference `query` gave.
                .map(|()| unsafe { IUnknown::from_raw(raw) });
            tracing::info!(
                device15 = device15.is_some(),
                asked = ?asked.as_ref().err(),
                supported,
                ser_actually_reorders,
                "buffer views by byte offset (ID3D12Device15, D3D12_OPTIONS22): without them a view ending past a \
                 buffer's first 4 GiB is refused by Microsoft's runtime, which removes the device"
            );
            let device = device15.filter(|_| supported)?;
            // `ID3D12Device15` adds RegisterTrimNotificationCallback,
            // UnregisterTrimNotificationCallback and then
            // TryCreateShaderResourceView to `ID3D12Device14`'s methods.
            let index = size_of::<ID3D12Device14_Vtbl>() / size_of::<usize>() + 2;
            // SAFETY: a COM object's first word is its table of methods,
            // which for this interface has more than `index` entries.
            let create = unsafe { *(*device.as_raw().cast::<*const TryCreate>()).add(index) };
            Some(ByOffset { device, create })
        })
        .as_ref();
    let published = res.map_or(std::ptr::null_mut(), |r| (r as *const ByOffset).cast_mut());
    BY_OFFSET_FAST.store(published, Ordering::Release);
    res
}

/// Whether `ID3D12Device15::TryCreateShaderResourceView` with
/// `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` is supported on `device`.
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    by_offset(device).is_some()
}

/// Creates a buffer SRV by explicit byte offset and byte size via
/// `ID3D12Device15::TryCreateShaderResourceView`. Returns `true` if created;
/// `false` if unavailable or refused by the runtime (making the slot null on refusal).
#[allow(clippy::too_many_arguments)]
pub(crate) fn srv_bytes(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    format: DXGI_FORMAT,
    mapping: u32,
    offset: u64,
    size: u64,
    stride: u32,
    flags: D3D12_BUFFER_SRV_FLAGS,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    let Some(by_offset) = by_offset(device) else {
        return false;
    };
    if offset.checked_add(size).is_none() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                format = format.0,
                offset = format_args!("{offset:#x}"),
                size = format_args!("{size:#x}"),
                stride,
                flags = flags.0,
                "buffer view by byte offset wrapped u64 end: made null (said once)"
            );
        });
        crate::descriptor::host::null_buffer_view(device, at);
        return false;
    }
    let by_bytes = Desc {
        format,
        dimension: BYTE_OFFSET,
        mapping,
        offset,
        size,
        stride,
        flags,
    };
    // SAFETY: the device's own method, a live buffer, a slot of a heap of ours.
    let made = unsafe { (by_offset.create)(by_offset.device.as_raw(), buffer.as_raw(), &by_bytes, at) };
    if made.is_err() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = %windows::core::Error::from(made),
                format = format.0,
                offset = format_args!("{:#x}", by_bytes.offset),
                size = format_args!("{:#x}", by_bytes.size),
                stride = by_bytes.stride,
                flags = by_bytes.flags.0,
                "buffer view by byte offset: refused, made null (said once)"
            );
        });
    }
    finish_srv(made, buffer, |shown| match shown {
        Some(_) => crate::shows::wrote(at, shown, "as a buffer view"),
        None => crate::descriptor::host::null_buffer_view(device, at),
    })
    .is_some()
}

/// Maximum byte end accepted by Microsoft's runtime for an element-indexed
/// buffer SRV (measured: `0xFFFF_FFC0` accepted, `0xFFFF_FFF0` rejected;
/// `12-funk-larp bc87f5f` / `larp-frontier`, GPL-3.0-or-later).
const ELEMENT_VIEW_LIMIT: u64 = 0xFFFF_FFC0;

/// Byte offset of the end of an element-indexed buffer view, saturated on overflow.
fn view_end(first: u64, count: u32, element: u64) -> u64 {
    first
        .checked_add(u64::from(count))
        .and_then(|end| end.checked_mul(element))
        .unwrap_or(u64::MAX)
}

/// Computes `(offset, size)` in bytes for a byte-offset buffer SRV, returning
/// `None` if `first * element`, `count * element`, or `offset + size` overflows
/// `u64` (`W12A-12`, `18-larpcity-neo 3a9a2eb`, `#155`, `Assaf112`, GPL-3.0-or-later).
#[inline]
fn byte_view_range(first: u64, count: u32, element: u64) -> Option<(u64, u64)> {
    let offset = first.checked_mul(element)?;
    let size = u64::from(count).checked_mul(element)?;
    offset.checked_add(size)?;
    Some((offset, size))
}

/// Returns `true` when `element > 0` and the element-indexed end stays within
/// [`ELEMENT_VIEW_LIMIT`] (`0xFFFF_FFC0`), so `ID3D12Device::CreateShaderResourceView`
/// can skip `ID3D12Device15::TryCreateShaderResourceView` (`BYTE_OFFSET`) validation
/// on validated `<= 4 GiB` buffer SRVs (`host.rs::buffer_view_ok`).
#[inline(always)]
fn use_element_srv(element: u64, first: u64, count: u32) -> bool {
    element > 0 && view_end(first, count, element) <= ELEMENT_VIEW_LIMIT
}

/// The buffer view `desc` (dimension BUFFER) of `buffer` into the slot `at`:
/// by element when validated end `<= ELEMENT_VIEW_LIMIT` (`<= 4 GiB`) or when
/// byte-offset views are unavailable, else by byte offset (`TryCreateShaderResourceView`).
/// `element` is the bytes of one of its elements (4 for a raw view, the stride of a
/// structured one, the format's size of a typed one). Returns the buffer
/// shown, or writes a null buffer view and returns `None` on refusal.
pub(crate) fn srv<'a>(
    device: &ID3D12Device,
    buffer: &'a ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    element: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<&'a ID3D12Resource> {
    // SAFETY: the caller's view is a buffer's.
    let view = unsafe { desc.Anonymous.Buffer };
    let element_ok = use_element_srv(element, view.FirstElement, view.NumElements);
    if element == 0 || element_ok || !supported(device) {
        if element > 0 && !element_ok {
            let end = view_end(view.FirstElement, view.NumElements, element);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    format = desc.Format.0,
                    end = format_args!("{end:#x}"),
                    first = view.FirstElement,
                    count = view.NumElements,
                    element,
                    "buffer view by element ending past 4 GiB (no byte offset views on this device): made null (said once)"
                );
            });
            crate::descriptor::host::null_buffer_view(device, at);
            return None;
        }
        // SAFETY: a live buffer and a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(buffer, Some(desc), at) };
        crate::shows::wrote(at, Some(buffer), "as a buffer view");
        return Some(buffer);
    }
    let Some((offset, size)) = byte_view_range(view.FirstElement, view.NumElements, element) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                format = desc.Format.0,
                first = view.FirstElement,
                count = view.NumElements,
                element,
                "buffer view by byte offset overflowed u64 range: made null (said once)"
            );
        });
        crate::descriptor::host::null_buffer_view(device, at);
        return None;
    };
    let ok = srv_bytes(
        device,
        buffer,
        desc.Format,
        desc.Shader4ComponentMapping,
        offset,
        size,
        view.StructureByteStride,
        view.Flags,
        at,
    );
    ok.then_some(buffer)
}

// A failed TryCreate need not overwrite a reused slot. Clear it before
// the caller can retire the old reference or give the slot back.
fn finish_srv<'a, T>(made: HRESULT, buffer: &'a T, write: impl FnOnce(Option<&'a T>)) -> Option<&'a T> {
    let shown = made.is_ok().then_some(buffer);
    write(shown);
    shown
}

#[cfg(test)]
mod refused_srv_tests {
    #[test]
    fn refused_srv_clears_the_previous_buffer() {
        use windows::Win32::Foundation::{E_INVALIDARG, S_OK};

        let mut slot = Some(7);
        let kept = super::finish_srv(S_OK, &11, |shown| slot = shown.copied());
        assert_eq!(slot, Some(11));
        assert_eq!(kept, Some(&11));
        let kept = super::finish_srv(E_INVALIDARG, &23, |shown| slot = shown.copied());
        assert_eq!(slot, None, "the slot must be null after a refused replacement");
        assert_eq!(kept, None, "the refused buffer must not be published");
    }

    #[test]
    fn element_view_limit_stops_at_0xffff_ffc0() {
        use super::{ELEMENT_VIEW_LIMIT, view_end};

        assert_eq!(ELEMENT_VIEW_LIMIT, 0xFFFF_FFC0);
        assert!(view_end(0, (ELEMENT_VIEW_LIMIT / 4) as u32, 4) <= ELEMENT_VIEW_LIMIT);
        assert!(view_end(4, (ELEMENT_VIEW_LIMIT / 4) as u32, 4) > ELEMENT_VIEW_LIMIT);
        assert!(view_end(0, (1u64 << 30) as u32, 4) > ELEMENT_VIEW_LIMIT);
        assert_eq!(view_end(u64::MAX, 1, 4), u64::MAX);
    }

    #[test]
    fn use_element_srv_gates_strictly_at_element_view_limit() {
        use super::{ELEMENT_VIEW_LIMIT, use_element_srv};

        assert!(!use_element_srv(0, 0, 16));
        assert!(use_element_srv(4, 0, (ELEMENT_VIEW_LIMIT / 4) as u32));
        assert!(!use_element_srv(4, 4, (ELEMENT_VIEW_LIMIT / 4) as u32));
        assert!(!use_element_srv(4, 0, (1u64 << 30) as u32));
        assert!(!use_element_srv(4, u64::MAX, 1));
    }

    #[test]
    fn byte_view_range_rejects_u64_mul_and_add_overflow() {
        use super::byte_view_range;

        assert_eq!(byte_view_range(0, 16, 4), Some((0, 64)));
        assert_eq!(byte_view_range(1u64 << 30, 1024, 16), Some((16u64 << 30, 16_384)));
        // `FirstElement * element` overflows u64.
        assert_eq!(byte_view_range((u64::MAX / 4) + 1, 1, 4), None);
        // `NumElements * element` overflows u64.
        assert_eq!(byte_view_range(0, 2, (u64::MAX / 2) + 1), None);
        // `offset` and `size` each fit in u64, but `offset + size` wraps u64.
        assert_eq!(byte_view_range(u64::MAX - 4, 2, 4), None);
        assert_eq!(byte_view_range((u64::MAX / 4) - 1, 2, 4), None);
        // Exact u64::MAX end without wrap is accepted.
        assert_eq!(byte_view_range((u64::MAX / 4) - 1, 1, 4), Some((u64::MAX - 7, 4)));
    }
}
