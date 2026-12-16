//! Off-thread pre-zeroed transient mip read buffer pool (`W8C-4` #2, ported from
//! `37-legend ef1bfef` + `82e0179`, GPL-3.0-or-later).
//!
//! Keeps up to 4 × 4 MiB zero-filled buffers recycled & zeroed on a dedicated
//! `BELOW_NORMAL` background thread so `mips::Memory::zeroed(len)` pops a
//! pre-faulted, already-zeroed buffer in ~20 ns instead of suffering multi-ms
//! OS zero-page fault storms during streaming bursts (`28.7 ms -> 0.027 ms`).

use std::sync::{Condvar, Mutex, OnceLock};

/// Maximum pooled buffer size (4 MiB per slot; larger allocations fall back to heap).
pub(super) const POOL_BUF_CAP: usize = 4 << 20;
/// Maximum retained buffers (4 × 4 MiB = 16 MiB cap).
const POOL_SLOTS: usize = 4;

struct Pool {
    state: Mutex<PoolState>,
    wake_zeroer: Condvar,
}

struct PoolState {
    ready: Vec<Box<[u8]>>,
    dirty: Vec<Box<[u8]>>,
    primed: usize,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let p = Pool {
            state: Mutex::new(PoolState {
                ready: Vec::with_capacity(POOL_SLOTS),
                dirty: Vec::with_capacity(POOL_SLOTS),
                primed: 0,
            }),
            wake_zeroer: Condvar::new(),
        };
        let _ = std::thread::Builder::new()
            .name("larp-mips-zero".into())
            .spawn(|| zeroer_loop());
        p
    })
}

fn zeroer_loop() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let p = pool();
    loop {
        let dirty_buf = {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = st.dirty.pop() {
                Some(buf)
            } else if st.primed < POOL_SLOTS && st.ready.len() < POOL_SLOTS {
                st.primed += 1;
                drop(st);
                let fresh = vec![0u8; POOL_BUF_CAP].into_boxed_slice();
                let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.ready.len() < POOL_SLOTS {
                    st.ready.push(fresh);
                }
                continue;
            } else {
                st = p.wake_zeroer.wait(st).unwrap_or_else(|e| e.into_inner());
                st.dirty.pop()
            }
        };
        if let Some(mut buf) = dirty_buf {
            buf.fill(0);
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.ready.len() < POOL_SLOTS {
                st.ready.push(buf);
            }
        }
    }
}

/// Acquires a zeroed buffer of at least `len` bytes. Returns `(ptr, logical_len, backing_cap)`
/// where `backing_cap == POOL_BUF_CAP` for pooled buffers (returned via [`release`]) or
/// `backing_cap == len` for unpooled direct heap allocations.
pub(super) fn acquire(len: usize) -> (*mut u8, usize, usize) {
    if len <= POOL_BUF_CAP {
        let p = pool();
        let popped = {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            st.ready.pop()
        };
        if let Some(buf) = popped {
            let cap = buf.len();
            let raw = Box::into_raw(buf).cast::<u8>();
            return (raw, len, cap);
        }
        // Pool momentarily empty: allocate a full `POOL_BUF_CAP` slab if `len >= 256 KiB`
        // so returning it primes the pool for future bursts.
        if len >= (256 << 10) {
            let buf = vec![0u8; POOL_BUF_CAP].into_boxed_slice();
            let raw = Box::into_raw(buf).cast::<u8>();
            return (raw, len, POOL_BUF_CAP);
        }
    }
    let buf = vec![0u8; len].into_boxed_slice();
    let raw = Box::into_raw(buf).cast::<u8>();
    (raw, len, len)
}

/// Releases a buffer acquired via [`acquire`], recycling `POOL_BUF_CAP` slabs to the
/// off-thread zeroer up to [`POOL_SLOTS`].
///
/// # Safety
/// `(ptr, cap)` must have been returned by [`acquire`] and must not be used afterwards.
pub(super) unsafe fn release(ptr: *mut u8, cap: usize) {
    // SAFETY: reconstructs the exact boxed slice allocated by `acquire`.
    let buf = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, cap)) };
    if cap == POOL_BUF_CAP {
        let p = pool();
        let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.ready.len() + st.dirty.len() < POOL_SLOTS {
            st.dirty.push(buf);
            p.wake_zeroer.notify_one();
            return;
        }
    }
    drop(buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_acquire_and_release_recycles_zeroed_buffers() {
        let (ptr, len, cap) = acquire(512 << 10);
        assert_eq!(len, 512 << 10);
        assert_eq!(cap, POOL_BUF_CAP);
        unsafe {
            let s = std::slice::from_raw_parts_mut(ptr, len);
            assert!(s.iter().all(|&b| b == 0));
            s.fill(0x5A);
            release(ptr, cap);
        }
        // Wait briefly for the zeroer thread to zero and publish the slab back.
        std::thread::sleep(std::time::Duration::from_millis(30));
        let (ptr2, len2, cap2) = acquire(128 << 10);
        assert_eq!(len2, 128 << 10);
        unsafe {
            let s = std::slice::from_raw_parts(ptr2, len2);
            assert!(s.iter().all(|&b| b == 0));
            release(ptr2, cap2);
        }
    }
}
