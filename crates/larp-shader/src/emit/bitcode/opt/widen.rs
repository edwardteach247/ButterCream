//! Retired opt-in 32-thread compute group widening (`LARP_WIDEN_32_GROUPS` —
//! Bucket-4 sunset, `NS3-5.1`).
//! Signatures retained as no-ops for `opt.rs` / `shader.rs` caller compatibility.

use super::Module;

pub(crate) fn widen_32_groups() -> bool {
    false
}

thread_local! {
    /// The host group of this thread's last translation, where it widened one.
    pub(crate) static WIDENED: std::cell::Cell<Option<[u32; 3]>> = const { std::cell::Cell::new(None) };
}

impl Module {
    pub(crate) fn widen_thread_groups(
        &mut self,
        _threads: [u32; 3],
        _group_base: bool,
    ) -> Option<[u32; 3]> {
        WIDENED.with(|w| w.set(None));
        None
    }
}
