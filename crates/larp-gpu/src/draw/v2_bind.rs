//! Clean-room zero-allocation OM render-target/DSV and primitive-topology
//! deduplication (`W14C-10`, `83-vividia bd06895` concept).
//!
//! `draw::State::sent` already keeps root arguments in 64-byte-aligned fixed
//! arrays. This module tracks the last emitted `OMSetRenderTargets` and
//! `IASetPrimitiveTopology` states in fixed inline structs (zero heap
//! allocations) so duplicate D3D12 state calls are elided cleanly.
#![deny(unsafe_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const MAX_RTVS: usize = 8;

static OM_EMITTED: AtomicU64 = AtomicU64::new(0);
static OM_SKIPPED: AtomicU64 = AtomicU64::new(0);
static TOPO_EMITTED: AtomicU64 = AtomicU64::new(0);
static TOPO_SKIPPED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn parse_flag_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Default ON (`LARP_V2_BIND_ZERO_ALLOC=0` disables for A/B testing).
#[inline(always)]
pub(super) fn enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| {
            let val = std::env::var("LARP_V2_BIND_ZERO_ALLOC").ok();
            let on = parse_flag_on(val.as_deref());
            tracing::info!(
                on,
                "draw: zero-alloc OM/topology bind dedup (LARP_V2_BIND_ZERO_ALLOC)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// Canonical initialized key for a render-target or depth-stencil view.
/// `desc[0] == 0` means no explicit view description; `desc[0] == 1` carries
/// initialized `Format`, `ViewDimension`, and active variant fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OmViewKey {
    pub(super) host_resource: usize,
    pub(super) desc: [u32; 7],
}

/// Fixed inline tracker for the last emitted OM targets/DSV and topology.
#[derive(Clone, Copy, Default)]
pub(super) struct V2BindState {
    om_valid: bool,
    om_rtv_len: u8,
    om_rtvs: [OmViewKey; MAX_RTVS],
    om_dsv: Option<OmViewKey>,
    topology: Option<i32>,
}

impl V2BindState {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.invalidate_om_and_topology();
    }

    #[inline]
    pub(super) fn invalidate_om_and_topology(&mut self) {
        self.om_valid = false;
        self.om_rtv_len = 0;
        self.om_dsv = None;
        self.topology = None;
    }

    #[inline]
    pub(super) fn invalidate_om(&mut self) {
        self.om_valid = false;
        self.om_rtv_len = 0;
        self.om_dsv = None;
    }

    #[inline]
    pub(super) fn invalidate_topology(&mut self) {
        self.topology = None;
    }

    #[inline]
    pub(super) fn set_topology(&mut self, host_topology: i32) {
        self.topology = Some(host_topology);
    }

    /// Returns `true` if `IASetPrimitiveTopology(host_topology)` must be emitted.
    #[inline]
    pub(super) fn check_and_update_topology(&mut self, host_topology: i32) -> bool {
        if !enabled() {
            self.topology = None;
            TOPO_EMITTED.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if self.topology == Some(host_topology) {
            TOPO_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.topology = Some(host_topology);
        TOPO_EMITTED.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Returns `true` if `OMSetRenderTargets(rtvs, dsv)` must be emitted.
    #[inline]
    pub(super) fn check_and_update_om(
        &mut self,
        rtvs: &[OmViewKey],
        dsv: Option<OmViewKey>,
        cacheable: bool,
    ) -> bool {
        if !enabled() || !cacheable || rtvs.len() > MAX_RTVS {
            self.invalidate_om();
            OM_EMITTED.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if self.om_valid
            && usize::from(self.om_rtv_len) == rtvs.len()
            && self.om_dsv == dsv
            && self.om_rtvs[..rtvs.len()] == *rtvs
        {
            OM_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.om_valid = true;
        self.om_rtv_len = rtvs.len() as u8;
        self.om_rtvs[..rtvs.len()].copy_from_slice(rtvs);
        self.om_dsv = dsv;
        OM_EMITTED.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Returns `true` if `OMSetRenderTargets(0, None, false, None)` must be emitted.
    #[inline]
    pub(super) fn check_and_update_om_empty(&mut self) -> bool {
        self.check_and_update_om(&[], None, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_parsing_defaults_on_and_honors_disable() {
        assert!(parse_flag_on(None));
        assert!(parse_flag_on(Some("on")));
        assert!(!parse_flag_on(Some("0")));
        assert!(!parse_flag_on(Some("false")));
        assert!(!parse_flag_on(Some("OFF")));
    }

    #[test]
    fn dedups_om_and_topology_without_allocation() {
        let mut st = V2BindState::default();
        let rt0 = OmViewKey { host_resource: 0x1000, desc: [1, 28, 4, 0, 0, 0, 0] };
        let rt1 = OmViewKey { host_resource: 0x2000, desc: [1, 28, 4, 0, 0, 0, 0] };
        let dsv = OmViewKey { host_resource: 0x3000, desc: [1, 45, 3, 0, 0, 0, 0] };

        assert!(st.check_and_update_topology(4));
        assert!(!st.check_and_update_topology(4));
        assert!(st.check_and_update_topology(2));
        st.invalidate_topology();
        assert!(st.check_and_update_topology(2));

        assert!(st.check_and_update_om(&[rt0], Some(dsv), true));
        assert!(!st.check_and_update_om(&[rt0], Some(dsv), true));
        assert!(st.check_and_update_om(&[rt0, rt1], Some(dsv), true));
        assert!(!st.check_and_update_om(&[rt0, rt1], Some(dsv), true));
        assert!(st.check_and_update_om_empty());
        assert!(!st.check_and_update_om_empty());

        // Uncacheable or >MAX_RTVS clears cached state and forces emit.
        assert!(st.check_and_update_om(&[rt0], None, false));
        assert!(st.check_and_update_om(&[rt0], None, true));

        st.invalidate_om_and_topology();
        assert!(st.check_and_update_om(&[rt0], None, true));
        assert!(st.check_and_update_topology(2));
    }
}
