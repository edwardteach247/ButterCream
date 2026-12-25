//! Lightweight non-poisoning inline futex mutex (`WaitOnAddress` / `WakeByAddressSingle`).

use std::sync::atomic::Ordering;

/// Lightweight non-poisoning mutex backed by an inline 3-state `AtomicU32` futex
/// (`WaitOnAddress` / `WakeByAddressSingle`): uncontended lock/unlock avoids both
/// `ntdll!AcquireSRWLockExclusive` DLL calls and `std::sync::poison::map_result`.
pub(crate) struct FastMutex<T> {
    state: std::sync::atomic::AtomicU32,
    data: std::cell::UnsafeCell<T>,
}

// SAFETY: `FastMutex` enforces mutual exclusion before exposing `&mut T`.
unsafe impl<T: Send> Send for FastMutex<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for FastMutex<T> {}

impl<T: Default> Default for FastMutex<T> {
    fn default() -> Self {
        Self {
            state: std::sync::atomic::AtomicU32::new(0),
            data: std::cell::UnsafeCell::new(T::default()),
        }
    }
}

pub(crate) struct FastMutexGuard<'a, T> {
    lock: &'a FastMutex<T>,
}

impl<T> std::ops::Deref for FastMutexGuard<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: mutual exclusion held for `'a`.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T> std::ops::DerefMut for FastMutexGuard<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: mutual exclusion held for `'a`.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T> Drop for FastMutexGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.lock.state.swap(0, Ordering::AcqRel) == 2 {
            self.lock.wake_slow();
        }
    }
}

impl<T> FastMutex<T> {
    #[inline(always)]
    pub(crate) const fn new(data: T) -> Self {
        Self {
            state: std::sync::atomic::AtomicU32::new(0),
            data: std::cell::UnsafeCell::new(data),
        }
    }

    #[inline(always)]
    pub(crate) fn try_lock(&self) -> Option<FastMutexGuard<'_, T>> {
        self.state
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
            .then_some(FastMutexGuard { lock: self })
    }

    #[inline(always)]
    pub(crate) fn lock(&self) -> FastMutexGuard<'_, T> {
        if self
            .state
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            self.lock_slow();
        }
        FastMutexGuard { lock: self }
    }

    #[inline(always)]
    pub(crate) fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }

    #[cold]
    #[inline(never)]
    fn lock_slow(&self) {
        let mut spins = 0u32;
        loop {
            let mut s = self.state.load(Ordering::Relaxed);
            if s == 0 {
                if self
                    .state
                    .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return;
                }
                continue;
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            if s != 2 {
                match self.state.compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => s = 2,
                    Err(0) => {
                        if self.state.compare_exchange(0, 2, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                            return;
                        }
                        continue;
                    }
                    Err(v) => s = v,
                }
            }
            if s == 2 {
                let expected: u32 = 2;
                // SAFETY: aligned live 4-byte futex word.
                unsafe {
                    let _ = crate::fence::wait_on_address(
                        (&self.state as *const std::sync::atomic::AtomicU32).cast(),
                        (&expected as *const u32).cast(),
                        4,
                        u32::MAX,
                    );
                }
            }
            if self.state.swap(2, Ordering::Acquire) == 0 {
                return;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn wake_slow(&self) {
        crate::fence::wake_address_single((&self.state as *const std::sync::atomic::AtomicU32).cast());
    }
}

