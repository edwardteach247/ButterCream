//! libdeflate's whole-buffer zlib decompression (libdeflate 1.27, Eric Biggers, MIT), built from its source folder
//! by `build.rs`, behind a small safe type: one decompressor per thread.

use std::ffi::c_void;
use std::mem::MaybeUninit;

unsafe extern "C" {
    fn libdeflate_alloc_decompressor() -> *mut c_void;
    fn libdeflate_free_decompressor(d: *mut c_void);
    fn libdeflate_deflate_decompress_ex(
        d: *mut c_void,
        input: *const c_void,
        in_nbytes: usize,
        out: *mut c_void,
        out_nbytes_avail: usize,
        actual_in_nbytes_ret: *mut usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
    fn libdeflate_zlib_decompress_ex(
        d: *mut c_void,
        input: *const c_void,
        in_nbytes: usize,
        out: *mut c_void,
        out_nbytes_avail: usize,
        actual_in_nbytes_ret: *mut usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
}

/// What a decompression ended with (`enum libdeflate_result`): 1 bad data, 2 short output (not given when the
/// actual size is asked for), 3 insufficient space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub i32);

/// A decompressor (a few KB of tables); not shared between threads.
pub struct Decompressor(*mut c_void);

impl Decompressor {
    pub fn new() -> Option<Decompressor> {
        // SAFETY: a plain call; null when out of memory.
        let d = unsafe { libdeflate_alloc_decompressor() };
        (!d.is_null()).then_some(Decompressor(d))
    }

    /// Decompresses a raw DEFLATE stream (no zlib header or Adler-32 trailer) at the start of `input` into `out`,
    /// returning the bytes written.
    pub fn deflate_raw(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        // SAFETY: `MaybeUninit<u8>` has the same layout as `u8`, and `deflate_raw_uninit`
        // only writes initialized bytes, never de-initializing `out`.
        let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len()) };
        self.deflate_raw_uninit(input, out)
    }

    /// Like [`Self::deflate_raw`], accepting uninitialized storage.
    /// Only `Ok(n)` guarantees that the first `n` bytes are initialized.
    pub fn deflate_raw_uninit(
        &mut self,
        input: &[u8],
        out: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        let (mut used, mut written) = (0usize, 0usize);
        // SAFETY: a live decompressor, readable input, and exclusive writable output.
        // libdeflate reads no prior contents from the output buffer.
        let r = unsafe {
            libdeflate_deflate_decompress_ex(
                self.0,
                input.as_ptr().cast(),
                input.len(),
                out.as_mut_ptr().cast(),
                out.len(),
                &mut used,
                &mut written,
            )
        };
        if r == 0 { Ok(written) } else { Err(Error(r)) }
    }

    /// Decompresses the zlib stream at the start of `input` into `out`: the bytes written (the stream may be
    /// shorter than `out`; bytes after the stream in `input` are left alone). Its Adler-32 is checked.
    pub fn zlib(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        // SAFETY: `MaybeUninit<u8>` has the same layout as `u8`, and `zlib_uninit`
        // only writes initialized bytes, never de-initializing `out`.
        let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len()) };
        self.zlib_uninit(input, out)
    }

    /// Like [`Self::zlib`], accepting uninitialized storage (`skuza-oss/vodka` `2475487`).
    /// Only `Ok(n)` guarantees that the first `n` bytes are initialized and verified.
    pub fn zlib_uninit(&mut self, input: &[u8], out: &mut [MaybeUninit<u8>]) -> Result<usize, Error> {
        let (mut used, mut written) = (0usize, 0usize);
        // SAFETY: a live decompressor, readable input, and exclusive writable output.
        // libdeflate reads no prior contents from the output buffer.
        let r = unsafe {
            libdeflate_zlib_decompress_ex(
                self.0,
                input.as_ptr().cast(),
                input.len(),
                out.as_mut_ptr().cast(),
                out.len(),
                &mut used,
                &mut written,
            )
        };
        if r == 0 { Ok(written) } else { Err(Error(r)) }
    }
}

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: the decompressor this owns.
        unsafe { libdeflate_free_decompressor(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decompresses_zlib_and_raw_deflate() {
        // Standard RFC 1950 zlib encoding of b"hello world"
        // header: 0x78 0x9c, raw deflate: 0xcb 0x48 0xcd 0xc9 0xc9 0x57 0x28 0xcf 0x2f 0xca 0x49 0x01 0x00,
        // adler32: 0x1a 0x0b 0x04 0x5d
        let zlib_bytes: &[u8] = &[
            0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0x28, 0xcf, 0x2f, 0xca, 0x49, 0x01,
            0x00, 0x1a, 0x0b, 0x04, 0x5d,
        ];
        let mut d = Decompressor::new().expect("decompressor");
        let mut out = [0u8; 32];
        let n = d.zlib(zlib_bytes, &mut out).expect("zlib");
        assert_eq!(&out[..n], b"hello world");

        let mut raw_out = [0u8; 32];
        let raw_n = d
            .deflate_raw(&zlib_bytes[2..zlib_bytes.len() - 4], &mut raw_out)
            .expect("raw deflate");
        assert_eq!(&raw_out[..raw_n], b"hello world");
    }

    #[test]
    fn zlib_uninit_matches_zlib_and_leaves_len_zero_on_error() {
        let hello: &[u8] = &[
            0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0x28, 0xcf, 0x2f, 0xca, 0x49, 0x01,
            0x00, 0x1a, 0x0b, 0x04, 0x5d,
        ];
        let mut bad = hello.to_vec();
        bad[18] ^= 1;
        let len = b"hello world".len();
        let mut d = Decompressor::new().expect("decompressor");
        for (input, size, expected) in [
            (hello, len, Ok(len)),
            (hello, 32, Ok(len)),
            (&hello[..14], 32, Err(Error(1))),
            (hello, len - 1, Err(Error(3))),
            (bad.as_slice(), 32, Err(Error(1))),
        ] {
            let mut initialized = vec![0u8; size];
            assert_eq!(d.zlib(input, &mut initialized), expected);
            let mut data = Vec::<u8>::with_capacity(size);
            let result = d.zlib_uninit(input, &mut data.spare_capacity_mut()[..size]);
            assert_eq!(result, expected);
            if let Ok(n) = result {
                assert!(n <= size);
                // SAFETY: `zlib_uninit` initialized `..n` on success.
                unsafe { data.set_len(n) };
                assert_eq!(data, initialized[..n]);
            } else {
                assert!(data.is_empty());
            }
        }
    }

    #[test]
    fn deflate_raw_uninit_matches_deflate_raw_and_leaves_len_zero_on_error() {
        let raw: &[u8] = &[
            0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0x28, 0xcf, 0x2f, 0xca, 0x49, 0x01, 0x00,
        ];
        let len = b"hello world".len();
        let mut d = Decompressor::new().expect("decompressor");
        for (input, size, expected) in [
            (raw, len, Ok(len)),
            (raw, 32, Ok(len)),
            (&raw[..raw.len() - 2], 32, Err(Error(1))),
            (raw, len - 1, Err(Error(3))),
        ] {
            let mut initialized = vec![0u8; size];
            assert_eq!(d.deflate_raw(input, &mut initialized), expected);
            let mut data = Vec::<u8>::with_capacity(size);
            let result = d.deflate_raw_uninit(input, &mut data.spare_capacity_mut()[..size]);
            assert_eq!(result, expected);
            if let Ok(n) = result {
                assert!(n <= size);
                // SAFETY: `deflate_raw_uninit` initialized `..n` on success.
                unsafe { data.set_len(n) };
                assert_eq!(data, initialized[..n]);
            } else {
                assert!(data.is_empty());
            }
        }
    }
}
