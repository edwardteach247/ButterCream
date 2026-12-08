//! Zero-network local UUID HLE pseudo-module for `rpcrt4.dll` (WP-BC12).
//!
//! Avoids allowlisting host `rpcrt4.dll` in `HostPolicy` (which exposes Windows
//! DCE/RPC TCP & named-pipe clients), while cleanly satisfying the title's
//! `LoadLibrary("rpcrt4.dll")` UUID probes with RFC 4122 v4 generation via
//! `BCryptGenRandom` (never leaking host MAC addresses).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use windows_sys::Win32::Security::Cryptography::{
    BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
};
use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapAlloc, HeapFree};

use crate::{HleModule, hle_export};

pub type RpcStatus = i32;
pub const RPC_S_OK: RpcStatus = 0;
pub const RPC_S_OUT_OF_MEMORY: RpcStatus = 14;
pub const RPC_S_INVALID_ARG: RpcStatus = 87;
pub const RPC_S_INVALID_STRING_UUID: RpcStatus = 1705;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Uuid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

fn fill_random_v4(out: &mut Uuid) -> RpcStatus {
    let mut bytes = [0u8; 16];
    // SAFETY: valid 16-byte buffer and system preferred RNG flag.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            bytes.as_mut_ptr(),
            bytes.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status < 0 {
        return RPC_S_INVALID_ARG;
    }
    // RFC 4122 version 4 & variant 1 (10xxxxxx).
    let data1 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let data2 = u16::from_le_bytes([bytes[4], bytes[5]]);
    let data3 = (u16::from_le_bytes([bytes[6], bytes[7]]) & 0x0FFF) | 0x4000;
    let mut data4 = [0u8; 8];
    data4.copy_from_slice(&bytes[8..16]);
    data4[0] = (data4[0] & 0x3F) | 0x80;
    *out = Uuid { data1, data2, data3, data4 };
    RPC_S_OK
}

fn format_uuid(u: &Uuid) -> [u8; 36] {
    let s = format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        u.data1,
        u.data2,
        u.data3,
        u.data4[0],
        u.data4[1],
        u.data4[2],
        u.data4[3],
        u.data4[4],
        u.data4[5],
        u.data4[6],
        u.data4[7],
    );
    let mut out = [0u8; 36];
    out.copy_from_slice(s.as_bytes());
    out
}

fn parse_hex_byte(hi: u8, lo: u8) -> Option<u8> {
    let nib = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    Some((nib(hi)? << 4) | nib(lo)?)
}

fn parse_uuid_ascii(bytes: &[u8]) -> Option<Uuid> {
    if bytes.len() != 36
        || bytes[8] != b'-'
        || bytes[13] != b'-'
        || bytes[18] != b'-'
        || bytes[23] != b'-'
    {
        return None;
    }
    let hex_u32 = |s: &[u8]| -> Option<u32> {
        Some(u32::from_be_bytes([
            parse_hex_byte(s[0], s[1])?,
            parse_hex_byte(s[2], s[3])?,
            parse_hex_byte(s[4], s[5])?,
            parse_hex_byte(s[6], s[7])?,
        ]))
    };
    let hex_u16 = |s: &[u8]| -> Option<u16> {
        Some(u16::from_be_bytes([
            parse_hex_byte(s[0], s[1])?,
            parse_hex_byte(s[2], s[3])?,
        ]))
    };
    let data1 = hex_u32(&bytes[0..8])?;
    let data2 = hex_u16(&bytes[9..13])?;
    let data3 = hex_u16(&bytes[14..18])?;
    let data4 = [
        parse_hex_byte(bytes[19], bytes[20])?,
        parse_hex_byte(bytes[21], bytes[22])?,
        parse_hex_byte(bytes[24], bytes[25])?,
        parse_hex_byte(bytes[26], bytes[27])?,
        parse_hex_byte(bytes[28], bytes[29])?,
        parse_hex_byte(bytes[30], bytes[31])?,
        parse_hex_byte(bytes[32], bytes[33])?,
        parse_hex_byte(bytes[34], bytes[35])?,
    ];
    Some(Uuid { data1, data2, data3, data4 })
}

fn write_status(status: *mut RpcStatus, value: RpcStatus) {
    if !status.is_null() {
        // SAFETY: checked non-null out pointer.
        unsafe { status.write(value) };
    }
}

pub extern "system" fn UuidCreate(out: *mut Uuid) -> RpcStatus {
    if out.is_null() {
        return RPC_S_INVALID_ARG;
    }
    let mut u = Uuid::default();
    let st = fill_random_v4(&mut u);
    if st == RPC_S_OK {
        // SAFETY: checked non-null.
        unsafe { out.write(u) };
    }
    st
}

/// Intentionally generates RFC 4122 v4 random UUIDs so host MAC addresses are never leaked.
pub extern "system" fn UuidCreateSequential(out: *mut Uuid) -> RpcStatus {
    UuidCreate(out)
}

pub extern "system" fn UuidCreateNil(out: *mut Uuid) -> RpcStatus {
    if out.is_null() {
        return RPC_S_INVALID_ARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(Uuid::default()) };
    RPC_S_OK
}

pub extern "system" fn UuidIsNil(uuid: *const Uuid, status: *mut RpcStatus) -> i32 {
    write_status(status, RPC_S_OK);
    if uuid.is_null() {
        return 1;
    }
    // SAFETY: checked non-null.
    i32::from(unsafe { *uuid } == Uuid::default())
}

pub extern "system" fn UuidCompare(a: *const Uuid, b: *const Uuid, status: *mut RpcStatus) -> i32 {
    write_status(status, RPC_S_OK);
    let ua = if a.is_null() { Uuid::default() } else { unsafe { *a } };
    let ub = if b.is_null() { Uuid::default() } else { unsafe { *b } };
    match (ua.data1, ua.data2, ua.data3, ua.data4).cmp(&(ub.data1, ub.data2, ub.data3, ub.data4)) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

pub extern "system" fn UuidEqual(a: *const Uuid, b: *const Uuid, status: *mut RpcStatus) -> i32 {
    i32::from(UuidCompare(a, b, status) == 0)
}

pub extern "system" fn UuidHash(uuid: *const Uuid, status: *mut RpcStatus) -> u16 {
    write_status(status, RPC_S_OK);
    let u = if uuid.is_null() { Uuid::default() } else { unsafe { *uuid } };
    let mut h = (u.data1 as u16) ^ ((u.data1 >> 16) as u16) ^ u.data2 ^ u.data3;
    for chunk in u.data4.chunks_exact(2) {
        h ^= u16::from_le_bytes([chunk[0], chunk[1]]);
    }
    h
}

pub extern "system" fn UuidToStringA(uuid: *const Uuid, out: *mut *mut u8) -> RpcStatus {
    if out.is_null() {
        return RPC_S_INVALID_ARG;
    }
    let u = if uuid.is_null() { Uuid::default() } else { unsafe { *uuid } };
    let text = format_uuid(&u);
    // SAFETY: process heap allocation freed via `RpcStringFreeA`.
    let buf = unsafe { HeapAlloc(GetProcessHeap(), 0, 37) }.cast::<u8>();
    if buf.is_null() {
        return RPC_S_OUT_OF_MEMORY;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), buf, 36);
        buf.add(36).write(0);
        out.write(buf);
    }
    RPC_S_OK
}

pub extern "system" fn UuidToStringW(uuid: *const Uuid, out: *mut *mut u16) -> RpcStatus {
    if out.is_null() {
        return RPC_S_INVALID_ARG;
    }
    let u = if uuid.is_null() { Uuid::default() } else { unsafe { *uuid } };
    let text = format_uuid(&u);
    // SAFETY: process heap allocation freed via `RpcStringFreeW`.
    let buf = unsafe { HeapAlloc(GetProcessHeap(), 0, 37 * size_of::<u16>()) }.cast::<u16>();
    if buf.is_null() {
        return RPC_S_OUT_OF_MEMORY;
    }
    unsafe {
        for (i, &b) in text.iter().enumerate() {
            buf.add(i).write(u16::from(b));
        }
        buf.add(36).write(0);
        out.write(buf);
    }
    RPC_S_OK
}

pub extern "system" fn RpcStringFreeA(string: *mut *mut u8) -> RpcStatus {
    if string.is_null() {
        return RPC_S_INVALID_ARG;
    }
    // SAFETY: pointer allocated by `UuidToStringA` on the process heap.
    unsafe {
        let p = *string;
        if !p.is_null() {
            HeapFree(GetProcessHeap(), 0, p.cast::<c_void>());
            string.write(std::ptr::null_mut());
        }
    }
    RPC_S_OK
}

pub extern "system" fn RpcStringFreeW(string: *mut *mut u16) -> RpcStatus {
    if string.is_null() {
        return RPC_S_INVALID_ARG;
    }
    // SAFETY: pointer allocated by `UuidToStringW` on the process heap.
    unsafe {
        let p = *string;
        if !p.is_null() {
            HeapFree(GetProcessHeap(), 0, p.cast::<c_void>());
            string.write(std::ptr::null_mut());
        }
    }
    RPC_S_OK
}

pub extern "system" fn UuidFromStringA(string: *const u8, out: *mut Uuid) -> RpcStatus {
    if out.is_null() {
        return RPC_S_INVALID_ARG;
    }
    if string.is_null() {
        // MSDN: null string yields nil UUID and RPC_S_OK.
        unsafe { out.write(Uuid::default()) };
        return RPC_S_OK;
    }
    // Read up to 37 bytes to verify exact 36-char NUL-terminated string without scanning unbounded memory.
    let mut len = 0usize;
    let mut buf = [0u8; 36];
    // SAFETY: caller passes a NUL-terminated ASCII string.
    unsafe {
        while len < 36 {
            let b = *string.add(len);
            if b == 0 {
                return RPC_S_INVALID_STRING_UUID;
            }
            buf[len] = b;
            len += 1;
        }
        if *string.add(36) != 0 {
            return RPC_S_INVALID_STRING_UUID;
        }
    }
    let Some(u) = parse_uuid_ascii(&buf) else {
        return RPC_S_INVALID_STRING_UUID;
    };
    unsafe { out.write(u) };
    RPC_S_OK
}

pub extern "system" fn UuidFromStringW(string: *const u16, out: *mut Uuid) -> RpcStatus {
    if out.is_null() {
        return RPC_S_INVALID_ARG;
    }
    if string.is_null() {
        unsafe { out.write(Uuid::default()) };
        return RPC_S_OK;
    }
    let mut buf = [0u8; 36];
    // SAFETY: caller passes a NUL-terminated UTF-16 string.
    unsafe {
        for (i, slot) in buf.iter_mut().enumerate() {
            let ch = *string.add(i);
            if ch == 0 || ch > 0x7F {
                return RPC_S_INVALID_STRING_UUID;
            }
            *slot = ch as u8;
        }
        if *string.add(36) != 0 {
            return RPC_S_INVALID_STRING_UUID;
        }
    }
    let Some(u) = parse_uuid_ascii(&buf) else {
        return RPC_S_INVALID_STRING_UUID;
    };
    unsafe { out.write(u) };
    RPC_S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "rpcrt4",
        dlls: &["rpcrt4.dll"],
        exports: vec![
            hle_export!(UuidCreate),
            hle_export!(UuidCreateSequential),
            hle_export!(UuidCreateNil),
            hle_export!(UuidIsNil),
            hle_export!(UuidEqual),
            hle_export!(UuidCompare),
            hle_export!(UuidHash),
            hle_export!(UuidToStringA),
            hle_export!(UuidToStringW),
            hle_export!(RpcStringFreeA),
            hle_export!(RpcStringFreeW),
            hle_export!(UuidFromStringA),
            hle_export!(UuidFromStringW),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_v4_generation_and_string_roundtrip() {
        let mut u = Uuid::default();
        assert_eq!(UuidCreate(&mut u), RPC_S_OK);
        assert_eq!(u.data3 >> 12, 4, "RFC 4122 version 4");
        assert_eq!(u.data4[0] >> 6, 0b10, "RFC 4122 variant 1");

        let mut st = -1;
        assert_eq!(UuidIsNil(&u, &mut st), 0);
        assert_eq!(st, RPC_S_OK);

        // ASCII roundtrip + HeapFree.
        let mut s_a: *mut u8 = std::ptr::null_mut();
        assert_eq!(UuidToStringA(&u, &mut s_a), RPC_S_OK);
        assert!(!s_a.is_null());
        let mut parsed_a = Uuid::default();
        assert_eq!(UuidFromStringA(s_a, &mut parsed_a), RPC_S_OK);
        assert_eq!(parsed_a, u);
        assert_eq!(RpcStringFreeA(&mut s_a), RPC_S_OK);
        assert!(s_a.is_null());

        // UTF-16 roundtrip + HeapFree.
        let mut s_w: *mut u16 = std::ptr::null_mut();
        assert_eq!(UuidToStringW(&u, &mut s_w), RPC_S_OK);
        assert!(!s_w.is_null());
        let mut parsed_w = Uuid::default();
        assert_eq!(UuidFromStringW(s_w, &mut parsed_w), RPC_S_OK);
        assert_eq!(parsed_w, u);
        assert_eq!(RpcStringFreeW(&mut s_w), RPC_S_OK);
        assert!(s_w.is_null());

        // Nil, compare, equal, hash, and invalid input handling.
        let mut nil = u;
        assert_eq!(UuidCreateNil(&mut nil), RPC_S_OK);
        assert_eq!(UuidIsNil(&nil, &mut st), 1);
        assert_eq!(UuidEqual(&u, &parsed_a, &mut st), 1);
        assert_eq!(UuidEqual(&u, &nil, &mut st), 0);
        assert_ne!(UuidCompare(&u, &nil, &mut st), 0);
        let _ = UuidHash(&u, &mut st);
        assert_eq!(st, RPC_S_OK);

        // Null string -> nil UUID + RPC_S_OK.
        let mut from_null = u;
        assert_eq!(UuidFromStringA(std::ptr::null(), &mut from_null), RPC_S_OK);
        assert_eq!(from_null, Uuid::default());
        assert_eq!(UuidFromStringA(b"not-a-uuid\0".as_ptr(), &mut from_null), RPC_S_INVALID_STRING_UUID);
    }
}
