//! Diagnostic and fallback detour for the title's spatial audio endpoint
//! initializer (`larp_game::hooks::SpatialAudioInit`, `0x1E7_F580` on 1.0.2.1).
//!
//! On setups where the default playback device is a virtual audio router (such
//! as SteelSeries GG Sonar or Voicemeeter) or rejects `ISpatialAudioClient`,
//! the title's initializer returns 0 and runs silent.
//!
//! Fast path: calls the original initializer untouched and returns immediately
//! on non-zero return (zero overhead on working setups).
//!
//! Ported from `DropItLikeItsHot` / `larpcity/larp` v1.2.6-rc.1 (GPL-3.0-or-later).

use std::cmp::Reverse;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

pub type SpatialInitFn =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, *const c_void) -> u32;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static FORCE_STEREO_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Installs the detour for [`larp_game::hooks::SpatialAudioInit`] before any
/// title thread runs.
///
/// # Safety
/// `base` is the mapped title image matching `spec`, and no title thread is
/// running yet.
pub unsafe fn install(
    base: usize,
    spec: &larp_game::hooks::SpatialAudioInit,
) -> Result<(), larp_loader::DetourError> {
    FORCE_STEREO_ADDR.store(base + spec.force_stereo_rva, Ordering::Release);
    // SAFETY: caller guarantees `base` matches `spec` and no title code runs yet.
    unsafe {
        larp_loader::detour(
            base + spec.init.rva,
            spec.init.entry,
            spec.init.rip_relative,
            hook_spatial_init as *const () as usize,
            &ORIGINAL,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateInfo {
    pub index: usize,
    pub id: Option<String>,
    pub friendly_name: Option<String>,
    pub form_factor: Option<u32>,
    pub spatial_ok: bool,
    pub format_count: u32,
}

pub fn form_factor_rank(form_factor: Option<u32>) -> u8 {
    match form_factor {
        Some(3 | 5) => 0,
        Some(1) => 1,
        Some(2 | 6 | 7 | 8 | 9) => 2,
        _ => 3,
    }
}

pub fn headphones_flag_for_form_factor(form_factor: Option<u32>, original_headphones: u32) -> u32 {
    match form_factor {
        Some(3 | 5) => 1,
        Some(1 | 2 | 7 | 8 | 9) => 0,
        _ => original_headphones,
    }
}

pub fn rank_fallback_candidates(
    candidates: &[CandidateInfo],
    failed_id: Option<&str>,
) -> Vec<usize> {
    let mut viable: Vec<&CandidateInfo> = candidates
        .iter()
        .filter(|c| c.spatial_ok && c.format_count > 0)
        .filter(|c| match (failed_id, c.id.as_deref()) {
            (Some(bad), Some(id)) => !id.eq_ignore_ascii_case(bad),
            _ => true,
        })
        .collect();
    viable.sort_by_key(|c| (form_factor_rank(c.form_factor), Reverse(c.format_count), c.index));
    viable.into_iter().map(|c| c.index).collect()
}

/// Temporarily sets `*force_stereo_ptr = 1` when it is currently `0`, runs
/// `call`, and restores the previous byte if `call` fails (`ret & 0xFF == 0`).
///
/// # Safety
/// If non-null, `force_stereo_ptr` must point to a valid, writable `u8`.
pub unsafe fn retry_with_force_stereo<F>(force_stereo_ptr: *mut u8, call: F) -> u32
where
    F: FnOnce() -> u32,
{
    if force_stereo_ptr.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees `force_stereo_ptr` is valid and writable.
    let prev = unsafe { force_stereo_ptr.read_volatile() };
    if prev != 0 {
        return 0;
    }
    // SAFETY: as above.
    unsafe { force_stereo_ptr.write_volatile(1) };
    let ret = call();
    if ret & 0xFF == 0 {
        // SAFETY: as above.
        unsafe { force_stereo_ptr.write_volatile(prev) };
    }
    ret
}

unsafe extern "system" fn hook_spatial_init(
    this: *mut c_void,
    device: *mut c_void,
    headphones: u32,
    device_changed: u32,
    config: *const c_void,
) -> u32 {
    let orig_addr = ORIGINAL.load(Ordering::Acquire);
    if orig_addr == 0 {
        return 0;
    }
    // SAFETY: `ORIGINAL` holds the trampoline created by `larp_loader::detour`.
    let orig: SpatialInitFn = unsafe { std::mem::transmute(orig_addr) };

    // SAFETY: forwarding the title's exact arguments to the original function.
    let ret = unsafe { orig(this, device, headphones, device_changed, config) };
    if ret & 0xFF != 0 {
        return ret;
    }

    #[cfg(windows)]
    {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: inside the title's audio init call with valid arguments.
            unsafe { recover_spatial_init(orig, this, device, headphones, device_changed, config) }
        })) {
            Ok(recovered) => recovered,
            Err(_) => {
                tracing::warn!("audio: panic during spatial audio fallback recovery");
                0
            }
        }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpatialStep {
    ActivateFailed(u32),
    EnumeratorFailed(u32),
    GetCountFailed(u32),
    EmptyFormats,
    GetFormatFailed(u32),
    FormatUnsupported(u32),
    PostFormatStage { format_count: u32 },
}

impl SpatialStep {
    fn summary(&self) -> (&'static str, Option<u32>, u32) {
        match *self {
            Self::ActivateFailed(hr) => ("Activate(ISpatialAudioClient)", Some(hr), 0),
            Self::EnumeratorFailed(hr) => ("GetSupportedAudioObjectFormatEnumerator", Some(hr), 0),
            Self::GetCountFailed(hr) => ("IAudioFormatEnumerator::GetCount", Some(hr), 0),
            Self::EmptyFormats => ("IAudioFormatEnumerator::GetCount(0)", None, 0),
            Self::GetFormatFailed(hr) => ("IAudioFormatEnumerator::GetFormat(0)", Some(hr), 0),
            Self::FormatUnsupported(hr) => ("ISpatialAudioClient::IsAudioObjectFormatSupported", Some(hr), 0),
            Self::PostFormatStage { format_count } => (
                "ActivateSpatialAudioStream or post-format setup (exact step/HRESULT unavailable)",
                None,
                format_count,
            ),
        }
    }

    fn ready(&self) -> bool {
        matches!(self, Self::PostFormatStage { format_count } if *format_count > 0)
    }

    fn format_count(&self) -> u32 {
        match *self {
            Self::PostFormatStage { format_count } => format_count,
            _ => 0,
        }
    }
}

#[cfg(windows)]
mod win_probe {
    use std::ffi::c_void;
    use std::mem::ManuallyDrop;
    use std::sync::atomic::Ordering;

    use windows::Win32::Foundation::PROPERTYKEY;
    use windows::Win32::Media::Audio::{
        DEVICE_STATE_ACTIVE, IAudioClient, IMMDevice, IMMDeviceEnumerator, ISpatialAudioClient,
        MMDeviceEnumerator, eRender,
    };
    use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
    use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree, STGM_READ};
    use windows::Win32::System::Variant::{VT_LPWSTR, VT_UI4};
    use windows::core::{GUID, Interface};

    use super::{
        CandidateInfo, FORCE_STEREO_ADDR, SpatialInitFn, SpatialStep,
        headphones_flag_for_form_factor, rank_fallback_candidates, retry_with_force_stereo,
    };

    const PKEY_DEVICE_FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
        pid: 14,
    };

    const PKEY_AUDIO_ENDPOINT_FORM_FACTOR: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0x1da5d803_d492_4edd_8c23_e0c0ffee7f0e),
        pid: 0,
    };

    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct MixFormatInfo {
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        format_tag: u16,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct ProbeSig {
        id: Option<String>,
        mix_format: Option<MixFormatInfo>,
        spatial: SpatialStep,
    }

    struct WarnState {
        sig: ProbeSig,
        last_report: Instant,
        suppressed: u32,
    }

    /// Deduplicates repeated spatial-init failure warnings per probe signature (`12-funk-larp #3794`).
    #[derive(Default)]
    struct FailureWarnings(OnceLock<Mutex<Option<WarnState>>>);

    impl FailureWarnings {
        const INTERVAL: Duration = Duration::from_secs(30);

        fn count(&self, probe: &DeviceProbe, now: Instant) -> Option<u32> {
            let sig = ProbeSig {
                id: probe.id.clone(),
                mix_format: probe.mix_format,
                spatial: probe.spatial,
            };
            let lock = self.0.get_or_init(|| Mutex::new(None));
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_mut() {
                Some(prev) if prev.sig == sig => {
                    if now.duration_since(prev.last_report) >= Self::INTERVAL {
                        let attempts = prev.suppressed.saturating_add(1);
                        prev.last_report = now;
                        prev.suppressed = 0;
                        Some(attempts)
                    } else {
                        prev.suppressed = prev.suppressed.saturating_add(1);
                        None
                    }
                }
                _ => {
                    *guard = Some(WarnState { sig, last_report: now, suppressed: 0 });
                    Some(1)
                }
            }
        }
    }

    static DEFAULT_WARNINGS: FailureWarnings = FailureWarnings(OnceLock::new());

    fn warn_default_failure(probe: &DeviceProbe) {
        let Some(attempts) = DEFAULT_WARNINGS.count(probe, Instant::now()) else {
            return;
        };
        let (failing_step, hr, fmt_count) = probe.spatial.summary();
        let mix_desc = match probe.mix_format {
            Some(m) => format!(
                "{}ch {}Hz {}bit tag=0x{:04x}",
                m.channels, m.sample_rate, m.bits_per_sample, m.format_tag
            ),
            None => "unavailable".to_string(),
        };
        let hr_desc = match hr {
            Some(code) => format!("0x{code:08x}"),
            None => "unavailable".to_string(),
        };
        tracing::warn!(
            endpoint = probe.friendly_name.as_deref().unwrap_or("<unknown>"),
            endpoint_id = probe.id.as_deref().unwrap_or("<unknown>"),
            form_factor = ?probe.form_factor,
            mix_format = %mix_desc,
            failing_step,
            hresult = %hr_desc,
            spatial_formats = fmt_count,
            attempts_since_report = attempts,
            "audio: spatial init failed on default endpoint"
        );
    }

    struct DeviceProbe {
        id: Option<String>,
        friendly_name: Option<String>,
        form_factor: Option<u32>,
        mix_format: Option<MixFormatInfo>,
        spatial: SpatialStep,
    }

    unsafe fn probe_device(device: &IMMDevice) -> DeviceProbe {
        let id = unsafe {
            device.GetId().ok().map(|pwstr| {
                let s = pwstr.to_string().unwrap_or_default();
                CoTaskMemFree(Some(pwstr.0 as *const c_void));
                s
            })
        };

        let mut friendly_name = None;
        let mut form_factor = None;
        if let Ok(store) = unsafe { device.OpenPropertyStore(STGM_READ) } {
            if let Ok(mut val) = unsafe { store.GetValue(&PKEY_DEVICE_FRIENDLY_NAME) } {
                unsafe {
                    let inner = &val.Anonymous.Anonymous;
                    if inner.vt == VT_LPWSTR && !inner.Anonymous.pwszVal.is_null() {
                        friendly_name = inner.Anonymous.pwszVal.to_string().ok();
                    }
                    let _ = PropVariantClear(&mut val);
                }
            }
            if let Ok(mut val) = unsafe { store.GetValue(&PKEY_AUDIO_ENDPOINT_FORM_FACTOR) } {
                unsafe {
                    let inner = &val.Anonymous.Anonymous;
                    if inner.vt == VT_UI4 {
                        form_factor = Some(inner.Anonymous.ulVal);
                    }
                    let _ = PropVariantClear(&mut val);
                }
            }
        }

        let mix_format = unsafe {
            device
                .Activate::<IAudioClient>(CLSCTX_ALL, None)
                .ok()
                .and_then(|client| client.GetMixFormat().ok())
                .and_then(|fmt| {
                    if fmt.is_null() {
                        return None;
                    }
                    let info = MixFormatInfo {
                        channels: (*fmt).nChannels,
                        sample_rate: (*fmt).nSamplesPerSec,
                        bits_per_sample: (*fmt).wBitsPerSample,
                        format_tag: (*fmt).wFormatTag,
                    };
                    CoTaskMemFree(Some(fmt as *const c_void));
                    Some(info)
                })
        };

        let spatial = unsafe {
            match device.Activate::<ISpatialAudioClient>(CLSCTX_ALL, None) {
                Err(e) => SpatialStep::ActivateFailed(e.code().0 as u32),
                Ok(client) => match client.GetSupportedAudioObjectFormatEnumerator() {
                    Err(e) => SpatialStep::EnumeratorFailed(e.code().0 as u32),
                    Ok(enumerator) => match enumerator.GetCount() {
                        Err(e) => SpatialStep::GetCountFailed(e.code().0 as u32),
                        Ok(0) => SpatialStep::EmptyFormats,
                        Ok(format_count) => match enumerator.GetFormat(0) {
                            Err(e) => SpatialStep::GetFormatFailed(e.code().0 as u32),
                            Ok(fmt) => {
                                let support = if fmt.is_null() {
                                    Err(windows::core::Error::from(
                                        windows::Win32::Foundation::E_POINTER,
                                    ))
                                } else {
                                    client.IsAudioObjectFormatSupported(fmt)
                                };
                                match support {
                                    Err(e) => SpatialStep::FormatUnsupported(e.code().0 as u32),
                                    Ok(()) => SpatialStep::PostFormatStage { format_count },
                                }
                            }
                        },
                    },
                },
            }
        };

        DeviceProbe { id, friendly_name, form_factor, mix_format, spatial }
    }

    pub(super) unsafe fn recover_spatial_init(
        orig: SpatialInitFn,
        this: *mut c_void,
        device: *mut c_void,
        headphones: u32,
        device_changed: u32,
        config: *const c_void,
    ) -> u32 {
        let force_stereo_ptr = FORCE_STEREO_ADDR.load(Ordering::Acquire) as *mut u8;
        let mut failed_id: Option<String> = None;

        if !device.is_null() {
            let borrowed: ManuallyDrop<IMMDevice> =
                ManuallyDrop::new(unsafe { IMMDevice::from_raw(device) });
            let probe = unsafe { probe_device(&borrowed) };
            warn_default_failure(&probe);

            if probe.spatial.ready() {
                let ret = unsafe {
                    retry_with_force_stereo(force_stereo_ptr, || {
                        orig(this, device, headphones, device_changed, config)
                    })
                };
                if ret & 0xFF != 0 {
                    tracing::info!(
                        endpoint = probe.friendly_name.as_deref().unwrap_or("<unknown>"),
                        "audio: recovered spatial audio on default endpoint with force_stereo=1"
                    );
                    return ret;
                }
            }

            failed_id = probe.id;
        } else {
            tracing::warn!("audio: spatial init failed with null IMMDevice");
        }

        let Ok(enumerator) = (unsafe {
            CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL)
        }) else {
            tracing::warn!("audio: spatial fallback could not create IMMDeviceEnumerator");
            return 0;
        };
        let Ok(collection) =
            (unsafe { enumerator.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) })
        else {
            tracing::warn!("audio: spatial fallback could not enumerate active render endpoints");
            return 0;
        };
        let count = unsafe { collection.GetCount() }.unwrap_or(0);
        if count == 0 {
            return 0;
        }

        let mut devices: Vec<Option<IMMDevice>> = Vec::with_capacity(count as usize);
        let mut candidates: Vec<CandidateInfo> = Vec::with_capacity(count as usize);
        for i in 0..count {
            let Ok(dev) = (unsafe { collection.Item(i) }) else {
                devices.push(None);
                continue;
            };
            let probe = unsafe { probe_device(&dev) };
            let index = devices.len();
            candidates.push(CandidateInfo {
                index,
                id: probe.id,
                friendly_name: probe.friendly_name,
                form_factor: probe.form_factor,
                spatial_ok: probe.spatial.ready(),
                format_count: probe.spatial.format_count(),
            });
            devices.push(Some(dev));
        }

        let order = rank_fallback_candidates(&candidates, failed_id.as_deref());
        for idx in order {
            let Some(dev) = devices.get(idx).and_then(|d| d.as_ref()) else {
                continue;
            };
            let Some(info) = candidates.iter().find(|c| c.index == idx) else {
                continue;
            };
            let fallback_headphones =
                headphones_flag_for_form_factor(info.form_factor, headphones);
            let raw = dev.as_raw();
            let ret = unsafe { orig(this, raw, fallback_headphones, device_changed, config) };
            if ret & 0xFF != 0 {
                tracing::info!(
                    endpoint = info.friendly_name.as_deref().unwrap_or("<unknown>"),
                    endpoint_id = info.id.as_deref().unwrap_or("<unknown>"),
                    form_factor = ?info.form_factor,
                    headphones = fallback_headphones,
                    "audio: recovered spatial audio using fallback endpoint"
                );
                return ret;
            }
            let stereo_ret = unsafe {
                retry_with_force_stereo(force_stereo_ptr, || {
                    orig(this, raw, fallback_headphones, device_changed, config)
                })
            };
            if stereo_ret & 0xFF != 0 {
                tracing::info!(
                    endpoint = info.friendly_name.as_deref().unwrap_or("<unknown>"),
                    endpoint_id = info.id.as_deref().unwrap_or("<unknown>"),
                    form_factor = ?info.form_factor,
                    headphones = fallback_headphones,
                    "audio: recovered spatial audio using fallback endpoint with force_stereo=1"
                );
                return stereo_ret;
            }
        }

        0
    }
}

#[cfg(windows)]
use win_probe::recover_spatial_init;

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(
        index: usize,
        id: &str,
        name: &str,
        form_factor: Option<u32>,
        spatial_ok: bool,
        format_count: u32,
    ) -> CandidateInfo {
        CandidateInfo {
            index,
            id: Some(id.to_string()),
            friendly_name: Some(name.to_string()),
            form_factor,
            spatial_ok,
            format_count,
        }
    }

    #[test]
    fn skips_failed_virtual_sonar_and_ranks_physical_endpoints_first() {
        let candidates = vec![
            cand(0, "{sonar-game}", "SteelSeries Sonar - Gaming", Some(10), true, 4),
            cand(1, "{vb-cable}", "CABLE Input (VB-Audio)", Some(10), false, 0),
            cand(2, "{sonar-chat}", "SteelSeries Sonar - Chat", Some(10), true, 8),
            cand(3, "{hdmi}", "NVIDIA High Definition Audio", Some(9), true, 4),
            cand(4, "{speakers}", "Speakers (Realtek Audio)", Some(1), true, 2),
            cand(5, "{headset}", "Headphones (Arctis Nova Pro)", Some(3), true, 2),
            cand(6, "{empty}", "Empty Spatial", Some(5), true, 0),
        ];

        let order = rank_fallback_candidates(&candidates, Some("{SONAR-GAME}"));
        assert_eq!(order, vec![5, 4, 3, 2]);
    }

    #[test]
    fn ties_within_same_form_factor_prefer_higher_format_count_then_index() {
        let candidates = vec![
            cand(0, "{hp-a}", "Headphones A", Some(3), true, 2),
            cand(1, "{hp-b}", "Headset B", Some(5), true, 6),
            cand(2, "{hp-c}", "Headphones C", Some(3), true, 6),
        ];
        let order = rank_fallback_candidates(&candidates, None);
        assert_eq!(order, vec![1, 2, 0]);
    }

    #[test]
    fn headphones_flag_matches_form_factor_or_preserves_original() {
        assert_eq!(headphones_flag_for_form_factor(Some(3), 0), 1);
        assert_eq!(headphones_flag_for_form_factor(Some(5), 0), 1);
        assert_eq!(headphones_flag_for_form_factor(Some(1), 1), 0);
        assert_eq!(headphones_flag_for_form_factor(Some(9), 1), 0);
        assert_eq!(headphones_flag_for_form_factor(Some(10), 1), 1);
        assert_eq!(headphones_flag_for_form_factor(None, 0), 0);
    }

    #[test]
    fn force_stereo_retry_restores_on_failure_and_keeps_on_success() {
        let mut flag: u8 = 0;
        let r_fail = unsafe {
            retry_with_force_stereo(&mut flag, || {
                assert_eq!(flag, 1);
                0
            })
        };
        assert_eq!(r_fail, 0);
        assert_eq!(flag, 0);

        let r_ok = unsafe {
            retry_with_force_stereo(&mut flag, || {
                assert_eq!(flag, 1);
                1
            })
        };
        assert_eq!(r_ok, 1);
        assert_eq!(flag, 1);

        let mut called = false;
        let r_skip = unsafe {
            retry_with_force_stereo(&mut flag, || {
                called = true;
                1
            })
        };
        assert_eq!(r_skip, 0);
        assert!(!called);
        assert_eq!(flag, 1);

        let r_null = unsafe { retry_with_force_stereo(std::ptr::null_mut(), || 1) };
        assert_eq!(r_null, 0);
    }

    #[test]
    fn spatial_step_summary_never_reports_fake_zero_hresult_for_post_format_stage() {
        assert_eq!(
            SpatialStep::ActivateFailed(0x8889_0008).summary(),
            ("Activate(ISpatialAudioClient)", Some(0x8889_0008), 0)
        );
        let (step, hr, count) = SpatialStep::PostFormatStage { format_count: 4 }.summary();
        assert_eq!(hr, None);
        assert_eq!(count, 4);
        assert!(step.contains("unavailable"));
        assert!(SpatialStep::PostFormatStage { format_count: 4 }.ready());
        assert!(!SpatialStep::EmptyFormats.ready());
    }
}
