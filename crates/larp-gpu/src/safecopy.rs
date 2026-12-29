//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range: 19,592 a frame in the refresh phase of one run,
//! 75.9 ms with their bytes, and under Wine each one also takes the lock
//! over the process's memory map.
//!
//! Here the bytes are copied by one `rep movsb`, only where the source is
//! known readable from our own notes, decided before the copy
//! (`crate::watch::read_only_why`): every 64 KiB block of the range is
//! view memory we made read-only ourselves and the runtime has not remapped
//! since, and the copy runs while the runtime cannot remap it
//! (`crate::watch::title_memory_reading_now`). Only into memory of ours
//! (`crate::host::read_to`). Anything else (write-watched heaps, whose
//! protection is the title's; blocks open for writing; memory that is no
//! title memory, such as the thread stack beside title memory that one run
//! read through its guard page) goes through the kernel, as before.
//!
//! Two kinds of memory are read in place with the guards not asked:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`larp_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error at the routine's one copy instruction sends the thread to the
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). Guard pages and stack overflows are not taken.

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_read_in_place",
    ".def larp_read_in_place; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place",
    "larp_read_in_place:",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    ".seh_endprologue",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    ".globl larp_read_in_place_at",
    "larp_read_in_place_at:",
    "rep movsb",
    "xor eax, eax",
    "pop rsi",
    "pop rdi",
    "ret",
    ".globl larp_read_in_place_fault",
    "larp_read_in_place_fault:",
    "mov eax, 1",
    "pop rsi",
    "pop rdi",
    "ret",
    ".globl larp_read_in_place_guard",
    "larp_read_in_place_guard:",
    "mov eax, 2",
    "pop rsi",
    "pop rdi",
    "ret",
    ".seh_endproc",

    // VEH-safe AVX2 + branchless-small in-place copy (`dst=rcx, src=rdx, len=r8`).
    // Leaf Win64 function using only volatile registers (`rax,rcx,rdx,r8..r11,ymm0..ymm3`),
    // so the VEH handler can redirect any faulting RIP in `[avx2_start, avx2_end)` directly
    // to `larp_read_in_place_avx2_fault` with zero stack unwinding or register restoration.
    ".p2align 4",
    ".globl larp_read_in_place_avx2",
    ".def larp_read_in_place_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2",
    "larp_read_in_place_avx2:",
    ".seh_endprologue",
    ".globl larp_read_in_place_avx2_start",
    "larp_read_in_place_avx2_start:",
    "cmp r8, 32",
    "jb 5f",
    "cmp r8, 128",
    "jb 3f",
    // len >= 128: when `rcx` is already 64B-aligned (guaranteed for `>= 64B`
    // staging arena cuts), fall straight through into the 128B loop with zero
    // taken jump. Unaligned `dst` branches out-of-line to `200:` (still strictly
    // inside `[avx2_start, avx2_end)`) with strictly non-overlapping, naturally
    // aligned stores so we never spill into or reopen the next 64-byte WC line.
    "test cl, 63",
    "jnz 200f",
    ".p2align 4",
    "1:",
    "cmp r8, 128",
    "jb 2f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "jmp 1b",
    "2:",
    "cmp r8, 64",
    "jb 21f",
    "20:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "21:",
    "cmp r8, 32",
    "jb 22f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "22:",
    "test r8, r8",
    "jz 9f",
    // Strictly non-overlapping aligned tail inside `[rcx, rcx + r8)` so we never
    // re-open an already-completed 64-byte Write-Combining line via `[rcx + r8 - 32]`.
    "test r8, 16",
    "jz 23f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "23:",
    "test r8, 8",
    "jz 24f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "24:",
    "test r8, 4",
    "jz 25f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "25:",
    "test r8, 2",
    "jz 26f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "26:",
    "test r8, 1",
    "jz 9f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "jmp 9f",
    // 32 <= len < 128: when `64 <= len < 128` and `dst` is already 64B-aligned
    // (e.g. `92 B` `drawpacket_build` WC announcements), route straight into `20:`
    // (`64B + 32B + non-overlapping aligned tail`) so we never re-open completed
    // WC line 0 or split the 64B cache-line boundary via `[rcx + r8 - 64/-32]`.
    "3:",
    "cmp r8, 64",
    "jb 4f",
    "test cl, 63",
    "jz 20b",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + r8 - 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + r8 - 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + r8 - 64], ymm2",
    "vmovdqu ymmword ptr [rcx + r8 - 32], ymm3",
    "jmp 9f",
    // 32 <= len < 64
    "4:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + r8 - 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + r8 - 32], ymm1",
    "jmp 9f",
    // len < 32: pure GPR overlapping moves (no YMM dirtying, no vzeroupper needed)
    "5:",
    "cmp r8, 16",
    "jb 6f",
    "mov rax, qword ptr [rdx]",
    "mov r9, qword ptr [rdx + 8]",
    "mov r10, qword ptr [rdx + r8 - 16]",
    "mov r11, qword ptr [rdx + r8 - 8]",
    "mov qword ptr [rcx], rax",
    "mov qword ptr [rcx + 8], r9",
    "mov qword ptr [rcx + r8 - 16], r10",
    "mov qword ptr [rcx + r8 - 8], r11",
    "xor eax, eax",
    "ret",
    "6:",
    "cmp r8, 8",
    "jb 7f",
    "mov rax, qword ptr [rdx]",
    "mov r9, qword ptr [rdx + r8 - 8]",
    "mov qword ptr [rcx], rax",
    "mov qword ptr [rcx + r8 - 8], r9",
    "xor eax, eax",
    "ret",
    "7:",
    "cmp r8, 4",
    "jb 8f",
    "mov eax, dword ptr [rdx]",
    "mov r9d, dword ptr [rdx + r8 - 4]",
    "mov dword ptr [rcx], eax",
    "mov dword ptr [rcx + r8 - 4], r9d",
    "xor eax, eax",
    "ret",
    "8:",
    "test r8, r8",
    "jz 81f",
    "mov al, byte ptr [rdx]",
    "mov r9b, byte ptr [rdx + r8 - 1]",
    "mov r10, r8",
    "shr r10, 1",
    "mov r11b, byte ptr [rdx + r10]",
    "mov byte ptr [rcx], al",
    "mov byte ptr [rcx + r10], r11b",
    "mov byte ptr [rcx + r8 - 1], r9b",
    "81:",
    "xor eax, eax",
    "ret",
    // Out-of-line non-overlapping naturally aligned head for `len >= 128 && (dst & 63) != 0`.
    "200:",
    "test cl, 15",
    "jz 204f",
    "test cl, 1",
    "jz 201f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "201:",
    "test cl, 2",
    "jz 202f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "202:",
    "test cl, 4",
    "jz 203f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "203:",
    "test cl, 8",
    "jz 204f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "204:",
    "test cl, 16",
    "jz 205f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "205:",
    "test cl, 32",
    "jz 1b",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 1b",
    ".globl larp_read_in_place_avx2_end",
    "larp_read_in_place_avx2_end:",
    "9:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_fault",
    "larp_read_in_place_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_read_in_place_avx2_guard",
    "larp_read_in_place_avx2_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // VEH-safe direct zero-bounce AVX2 64B-line diff scanner
    // (`src=rcx, shadow=rdx, full_lines=r8, out_dirty_bits=r9 -> u32`).
    // Leaf Win64 function using only volatile registers (`rax,rcx,rdx,r8..r11,ymm0..ymm5`).
    // Accumulates one 64-bit dirty word mask in `r11` across each 64-line (4 KiB) block
    // and commits once via `mov qword ptr [r9], r11` (replacing microcoded `bts [m], r`).
    // Sets bit `line_idx` in pre-zeroed `out_dirty_bits` for every 64B line where
    // `src != shadow`, streaming 256B/iter via the CPU hardware prefetcher (manual
    // `prefetchnta`/`prefetcht1` dropped Zen 4 BW from 30.8-38.1 to 25.2 GB/s warm
    // and 25.2-28.5 to 17.8 GB/s cold on 12.28 MiB scans).
    // Uses an aligned `(src | shadow) & 31 == 0` fast path with pure `vmovdqa` loads
    // split from register-register `vpxor` and cold out-of-line dirty-bit extractors
    // (`320:`), mirroring `larp_diff_scan_avx512`, with `vmovdqu` fallback (`348:`).
    // Returns `0` on success, `1` on fault, `2` on guard page (re-armed by VEH).
    ".p2align 4",
    ".globl larp_diff_scan_avx2",
    ".def larp_diff_scan_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_diff_scan_avx2",
    "larp_diff_scan_avx2:",
    ".seh_endprologue",
    ".globl larp_diff_scan_avx2_start",
    "larp_diff_scan_avx2_start:",
    "test r8, r8",
    "jz 309f",
    "mov rax, rcx",
    "or rax, rdx",
    "test al, 31",
    "jnz 348f",
    // Aligned fast path (`(src | shadow) & 31 == 0`).
    "cmp r8, 64",
    "jb 302f",
    ".p2align 4",
    "299:",
    "xor r11d, r11d",
    "mov r10d, 1",
    ".p2align 4",
    "300:",
    // Line 0 (64 B): pure 32B-aligned loads before reg-reg `vpxor`.
    "vmovdqa ymm0, ymmword ptr [rcx]",
    "vmovdqa ymm1, ymmword ptr [rcx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx]",
    "vmovdqa ymm3, ymmword ptr [rdx + 32]",
    "vpxor ymm0, ymm0, ymm2",
    "vpxor ymm1, ymm1, ymm3",
    "vpor ymm0, ymm0, ymm1",
    // Line 1 (64 B).
    "vmovdqa ymm1, ymmword ptr [rcx + 64]",
    "vmovdqa ymm2, ymmword ptr [rcx + 96]",
    "vmovdqa ymm3, ymmword ptr [rdx + 64]",
    "vmovdqa ymm4, ymmword ptr [rdx + 96]",
    "vpxor ymm1, ymm1, ymm3",
    "vpxor ymm2, ymm2, ymm4",
    "vpor ymm1, ymm1, ymm2",
    // Line 2 (64 B).
    "vmovdqa ymm2, ymmword ptr [rcx + 128]",
    "vmovdqa ymm3, ymmword ptr [rcx + 160]",
    "vmovdqa ymm4, ymmword ptr [rdx + 128]",
    "vmovdqa ymm5, ymmword ptr [rdx + 160]",
    "vpxor ymm2, ymm2, ymm4",
    "vpxor ymm3, ymm3, ymm5",
    "vpor ymm2, ymm2, ymm3",
    // Line 3 (64 B): volatile `ymm0..ymm5` only (zero callee-saved touches).
    "vmovdqa ymm3, ymmword ptr [rcx + 192]",
    "vmovdqa ymm4, ymmword ptr [rcx + 224]",
    "vmovdqa ymm5, ymmword ptr [rdx + 192]",
    "vpxor ymm3, ymm3, ymm5",
    "vmovdqa ymm5, ymmword ptr [rdx + 224]",
    "vpxor ymm4, ymm4, ymm5",
    "vpor ymm3, ymm3, ymm4",
    "vpor ymm4, ymm0, ymm1",
    "vpor ymm5, ymm2, ymm3",
    "vpor ymm4, ymm4, ymm5",
    "vptest ymm4, ymm4",
    "jnz 320f",
    "303:",
    "add rcx, 256",
    "add rdx, 256",
    "shl r10, 4",
    "jnz 300b",
    "test r11, r11",
    "jz 301f",
    "mov qword ptr [r9], r11",
    "301:",
    "add r9, 8",
    "sub r8, 64",
    "cmp r8, 64",
    "jae 299b",
    "302:",
    "test r8, r8",
    "jz 309f",
    "xor r11d, r11d",
    "mov r10d, 1",
    "308:",
    "vmovdqa ymm0, ymmword ptr [rcx]",
    "vmovdqa ymm1, ymmword ptr [rcx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx]",
    "vmovdqa ymm3, ymmword ptr [rdx + 32]",
    "vpxor ymm0, ymm0, ymm2",
    "vpxor ymm1, ymm1, ymm3",
    "vpor ymm0, ymm0, ymm1",
    "vptest ymm0, ymm0",
    "jz 307f",
    "or r11, r10",
    "307:",
    "add rcx, 64",
    "add rdx, 64",
    "shl r10, 1",
    "dec r8",
    "jnz 308b",
    "test r11, r11",
    "jz 309f",
    "mov qword ptr [r9], r11",
    "jmp 309f",
    // Cold out-of-line dirty-bit extractors for aligned `300:`.
    "320:",
    "vptest ymm0, ymm0",
    "jz 321f",
    "or r11, r10",
    "321:",
    "vptest ymm1, ymm1",
    "jz 322f",
    "lea rax, [r10 + r10]",
    "or r11, rax",
    "322:",
    "vptest ymm2, ymm2",
    "jz 323f",
    "mov rax, r10",
    "shl rax, 2",
    "or r11, rax",
    "323:",
    "vptest ymm3, ymm3",
    "jz 303b",
    "mov rax, r10",
    "shl rax, 3",
    "or r11, rax",
    "jmp 303b",
    // Unaligned fallback (`(src | shadow) & 31 != 0`).
    "348:",
    "cmp r8, 64",
    "jb 352f",
    ".p2align 4",
    "349:",
    "xor r11d, r11d",
    "mov r10d, 1",
    ".p2align 4",
    "350:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "vpxor ymm0, ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rcx + 32]",
    "vpxor ymm1, ymm1, ymmword ptr [rdx + 32]",
    "vpor ymm0, ymm0, ymm1",
    "vmovdqu ymm1, ymmword ptr [rcx + 64]",
    "vpxor ymm1, ymm1, ymmword ptr [rdx + 64]",
    "vmovdqu ymm2, ymmword ptr [rcx + 96]",
    "vpxor ymm2, ymm2, ymmword ptr [rdx + 96]",
    "vpor ymm1, ymm1, ymm2",
    "vmovdqu ymm2, ymmword ptr [rcx + 128]",
    "vpxor ymm2, ymm2, ymmword ptr [rdx + 128]",
    "vmovdqu ymm3, ymmword ptr [rcx + 160]",
    "vpxor ymm3, ymm3, ymmword ptr [rdx + 160]",
    "vpor ymm2, ymm2, ymm3",
    "vmovdqu ymm3, ymmword ptr [rcx + 192]",
    "vpxor ymm3, ymm3, ymmword ptr [rdx + 192]",
    "vmovdqu ymm4, ymmword ptr [rcx + 224]",
    "vpxor ymm4, ymm4, ymmword ptr [rdx + 224]",
    "vpor ymm3, ymm3, ymm4",
    "vpor ymm4, ymm0, ymm1",
    "vpor ymm5, ymm2, ymm3",
    "vpor ymm4, ymm4, ymm5",
    "vptest ymm4, ymm4",
    "jz 353f",
    "vptest ymm0, ymm0",
    "jz 354f",
    "or r11, r10",
    "354:",
    "vptest ymm1, ymm1",
    "jz 355f",
    "lea rax, [r10 + r10]",
    "or r11, rax",
    "355:",
    "vptest ymm2, ymm2",
    "jz 356f",
    "mov rax, r10",
    "shl rax, 2",
    "or r11, rax",
    "356:",
    "vptest ymm3, ymm3",
    "jz 353f",
    "mov rax, r10",
    "shl rax, 3",
    "or r11, rax",
    "353:",
    "add rcx, 256",
    "add rdx, 256",
    "shl r10, 4",
    "jnz 350b",
    "test r11, r11",
    "jz 351f",
    "mov qword ptr [r9], r11",
    "351:",
    "add r9, 8",
    "sub r8, 64",
    "cmp r8, 64",
    "jae 349b",
    "352:",
    "test r8, r8",
    "jz 309f",
    "xor r11d, r11d",
    "mov r10d, 1",
    "358:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "vpxor ymm0, ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rcx + 32]",
    "vpxor ymm1, ymm1, ymmword ptr [rdx + 32]",
    "vpor ymm0, ymm0, ymm1",
    "vptest ymm0, ymm0",
    "jz 357f",
    "or r11, r10",
    "357:",
    "add rcx, 64",
    "add rdx, 64",
    "shl r10, 1",
    "dec r8",
    "jnz 358b",
    "test r11, r11",
    "jz 309f",
    "mov qword ptr [r9], r11",
    ".globl larp_diff_scan_avx2_end",
    "larp_diff_scan_avx2_end:",
    "309:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_diff_scan_avx2_fault",
    "larp_diff_scan_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_diff_scan_avx2_guard",
    "larp_diff_scan_avx2_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // VEH-safe direct zero-bounce AVX-512F 512B/iter 64B-line diff scanner
    // (`src=rcx, shadow=rdx, full_lines=r8, out_dirty_bits=r9 -> u32`).
    // Leaf Win64 function using ONLY volatile registers
    // (`rax,rcx,rdx,r8..r11,zmm0..zmm5,zmm16..zmm21,k1`) — zero callee-saved
    // `xmm6..xmm15` touches and pure AVX-512F instructions (`vmovdqa64`/`vmovdqu64`,
    // `vpxorq`, `vporq`, `vptestmq`, `kortestw`; no BW/DQ/VL required).
    // Uses `vmovdqa64` when both `src` and 64B-aligned `shadow` are 64B-aligned
    // (eliminating cache-line split loads), falling back to `vmovdqu64` otherwise.
    // Accumulates one 64-bit dirty word mask in `r11` across each 64-line (4 KiB) block
    // (8 iterations x 8 lines x 64 B) and commits once via `mov qword ptr [r9], r11`.
    // In `500:`, separates pure `vmovdqa64` loads from register-register `vpxorq` in two
    // 4-line (256 B) phases with cold out-of-line dirty-bit extractors (`520:`/`525:`)
    // so FP/vec ALU entries are not fused with `src`/`shadow` DRAM-miss loads and the
    // clean hot loop stays compact in the op cache.
    // Returns `0` on success, `1` on fault, `2` on guard page (re-armed by VEH).
    ".p2align 4",
    ".globl larp_diff_scan_avx512",
    ".def larp_diff_scan_avx512; .scl 2; .type 32; .endef",
    ".seh_proc larp_diff_scan_avx512",
    "larp_diff_scan_avx512:",
    ".seh_endprologue",
    ".globl larp_diff_scan_avx512_start",
    "larp_diff_scan_avx512_start:",
    "test r8, r8",
    "jz 509f",
    "mov rax, rcx",
    "or rax, rdx",
    "test al, 63",
    "jnz 548f",
    // Aligned fast path (`(src | shadow) & 63 == 0`).
    "cmp r8, 64",
    "jb 502f",
    ".p2align 4",
    "499:",
    "xor r11d, r11d",
    "mov r10d, 1",
    ".p2align 4",
    "500:",
    // Low 4 lines (256 B): pure 64B-aligned loads before reg-reg `vpxorq`.
    "vmovdqa64 zmm0, zmmword ptr [rcx]",
    "vmovdqa64 zmm1, zmmword ptr [rcx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rcx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rcx + 192]",
    "vmovdqa64 zmm16, zmmword ptr [rdx]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm18, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm19, zmmword ptr [rdx + 192]",
    "vpxorq zmm0, zmm0, zmm16",
    "vpxorq zmm1, zmm1, zmm17",
    "vpxorq zmm2, zmm2, zmm18",
    "vpxorq zmm3, zmm3, zmm19",
    "vporq zmm4, zmm0, zmm1",
    "vporq zmm5, zmm2, zmm3",
    "vporq zmm4, zmm4, zmm5",
    "vptestmq k1, zmm4, zmm4",
    "kortestw k1, k1",
    "jnz 520f",
    "504:",
    // High 4 lines (256 B): pure 64B-aligned loads before reg-reg `vpxorq`.
    "vmovdqa64 zmm0, zmmword ptr [rcx + 256]",
    "vmovdqa64 zmm1, zmmword ptr [rcx + 320]",
    "vmovdqa64 zmm2, zmmword ptr [rcx + 384]",
    "vmovdqa64 zmm3, zmmword ptr [rcx + 448]",
    "vmovdqa64 zmm16, zmmword ptr [rdx + 256]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 320]",
    "vmovdqa64 zmm18, zmmword ptr [rdx + 384]",
    "vmovdqa64 zmm19, zmmword ptr [rdx + 448]",
    "vpxorq zmm0, zmm0, zmm16",
    "vpxorq zmm1, zmm1, zmm17",
    "vpxorq zmm2, zmm2, zmm18",
    "vpxorq zmm3, zmm3, zmm19",
    "vporq zmm4, zmm0, zmm1",
    "vporq zmm5, zmm2, zmm3",
    "vporq zmm4, zmm4, zmm5",
    "vptestmq k1, zmm4, zmm4",
    "kortestw k1, k1",
    "jnz 525f",
    "503:",
    "add rcx, 512",
    "add rdx, 512",
    "shl r10, 8",
    "jnz 500b",
    "test r11, r11",
    "jz 501f",
    "mov qword ptr [r9], r11",
    "501:",
    "add r9, 8",
    "sub r8, 64",
    "cmp r8, 64",
    "jae 499b",
    "502:",
    "test r8, r8",
    "jz 509f",
    "xor r11d, r11d",
    "mov r10d, 1",
    "508:",
    "vmovdqa64 zmm0, zmmword ptr [rcx]",
    "vpxorq zmm0, zmm0, zmmword ptr [rdx]",
    "vptestmq k1, zmm0, zmm0",
    "kortestw k1, k1",
    "jz 507f",
    "or r11, r10",
    "507:",
    "add rcx, 64",
    "add rdx, 64",
    "shl r10, 1",
    "dec r8",
    "jnz 508b",
    "test r11, r11",
    "jz 509f",
    "mov qword ptr [r9], r11",
    "jmp 509f",
    // Cold out-of-line dirty-bit extractors for aligned `500:` (keep hot loop compact).
    "520:",
    "vptestmq k1, zmm0, zmm0",
    "kortestw k1, k1",
    "jz 521f",
    "or r11, r10",
    "521:",
    "vptestmq k1, zmm1, zmm1",
    "kortestw k1, k1",
    "jz 522f",
    "lea rax, [r10 + r10]",
    "or r11, rax",
    "522:",
    "vptestmq k1, zmm2, zmm2",
    "kortestw k1, k1",
    "jz 523f",
    "mov rax, r10",
    "shl rax, 2",
    "or r11, rax",
    "523:",
    "vptestmq k1, zmm3, zmm3",
    "kortestw k1, k1",
    "jz 504b",
    "mov rax, r10",
    "shl rax, 3",
    "or r11, rax",
    "jmp 504b",
    "525:",
    "vptestmq k1, zmm0, zmm0",
    "kortestw k1, k1",
    "jz 526f",
    "mov rax, r10",
    "shl rax, 4",
    "or r11, rax",
    "526:",
    "vptestmq k1, zmm1, zmm1",
    "kortestw k1, k1",
    "jz 527f",
    "mov rax, r10",
    "shl rax, 5",
    "or r11, rax",
    "527:",
    "vptestmq k1, zmm2, zmm2",
    "kortestw k1, k1",
    "jz 528f",
    "mov rax, r10",
    "shl rax, 6",
    "or r11, rax",
    "528:",
    "vptestmq k1, zmm3, zmm3",
    "kortestw k1, k1",
    "jz 503b",
    "mov rax, r10",
    "shl rax, 7",
    "or r11, rax",
    "jmp 503b",
    // Unaligned fallback (`(src | shadow) & 63 != 0`).
    "548:",
    "cmp r8, 64",
    "jb 552f",
    ".p2align 4",
    "549:",
    "xor r11d, r11d",
    "mov r10d, 1",
    ".p2align 4",
    "550:",
    "vmovdqu64 zmm0, zmmword ptr [rcx]",
    "vpxorq zmm0, zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rcx + 64]",
    "vpxorq zmm1, zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rcx + 128]",
    "vpxorq zmm2, zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rcx + 192]",
    "vpxorq zmm3, zmm3, zmmword ptr [rdx + 192]",
    "vmovdqu64 zmm16, zmmword ptr [rcx + 256]",
    "vpxorq zmm16, zmm16, zmmword ptr [rdx + 256]",
    "vmovdqu64 zmm17, zmmword ptr [rcx + 320]",
    "vpxorq zmm17, zmm17, zmmword ptr [rdx + 320]",
    "vmovdqu64 zmm18, zmmword ptr [rcx + 384]",
    "vpxorq zmm18, zmm18, zmmword ptr [rdx + 384]",
    "vmovdqu64 zmm19, zmmword ptr [rcx + 448]",
    "vpxorq zmm19, zmm19, zmmword ptr [rdx + 448]",
    "vporq zmm4, zmm0, zmm1",
    "vporq zmm5, zmm2, zmm3",
    "vporq zmm4, zmm4, zmm5",
    "vporq zmm20, zmm16, zmm17",
    "vporq zmm21, zmm18, zmm19",
    "vporq zmm20, zmm20, zmm21",
    "vporq zmm4, zmm4, zmm20",
    "vptestmq k1, zmm4, zmm4",
    "kortestw k1, k1",
    "jz 553f",
    "vptestmq k1, zmm0, zmm0",
    "kortestw k1, k1",
    "jz 561f",
    "or r11, r10",
    "561:",
    "vptestmq k1, zmm1, zmm1",
    "kortestw k1, k1",
    "jz 562f",
    "lea rax, [r10 + r10]",
    "or r11, rax",
    "562:",
    "vptestmq k1, zmm2, zmm2",
    "kortestw k1, k1",
    "jz 563f",
    "mov rax, r10",
    "shl rax, 2",
    "or r11, rax",
    "563:",
    "vptestmq k1, zmm3, zmm3",
    "kortestw k1, k1",
    "jz 564f",
    "mov rax, r10",
    "shl rax, 3",
    "or r11, rax",
    "564:",
    "vptestmq k1, zmm20, zmm20",
    "kortestw k1, k1",
    "jz 553f",
    "vptestmq k1, zmm16, zmm16",
    "kortestw k1, k1",
    "jz 565f",
    "mov rax, r10",
    "shl rax, 4",
    "or r11, rax",
    "565:",
    "vptestmq k1, zmm17, zmm17",
    "kortestw k1, k1",
    "jz 566f",
    "mov rax, r10",
    "shl rax, 5",
    "or r11, rax",
    "566:",
    "vptestmq k1, zmm18, zmm18",
    "kortestw k1, k1",
    "jz 567f",
    "mov rax, r10",
    "shl rax, 6",
    "or r11, rax",
    "567:",
    "vptestmq k1, zmm19, zmm19",
    "kortestw k1, k1",
    "jz 553f",
    "mov rax, r10",
    "shl rax, 7",
    "or r11, rax",
    "553:",
    "add rcx, 512",
    "add rdx, 512",
    "shl r10, 8",
    "jnz 550b",
    "test r11, r11",
    "jz 551f",
    "mov qword ptr [r9], r11",
    "551:",
    "add r9, 8",
    "sub r8, 64",
    "cmp r8, 64",
    "jae 549b",
    "552:",
    "test r8, r8",
    "jz 509f",
    "xor r11d, r11d",
    "mov r10d, 1",
    "558:",
    "vmovdqu64 zmm0, zmmword ptr [rcx]",
    "vpxorq zmm0, zmm0, zmmword ptr [rdx]",
    "vptestmq k1, zmm0, zmm0",
    "kortestw k1, k1",
    "jz 557f",
    "or r11, r10",
    "557:",
    "add rcx, 64",
    "add rdx, 64",
    "shl r10, 1",
    "dec r8",
    "jnz 558b",
    "test r11, r11",
    "jz 509f",
    "mov qword ptr [r9], r11",
    ".globl larp_diff_scan_avx512_end",
    "larp_diff_scan_avx512_end:",
    "509:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_diff_scan_avx512_fault",
    "larp_diff_scan_avx512_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_diff_scan_avx512_guard",
    "larp_diff_scan_avx512_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // V3-2.8 / V4-E2 / C14-O3 / C15-O3: VEH-safe 256B/iter aligned-WC AVX2 copy (`dst=rcx, src=rdx, len=r8`).
    // Replaces 64B `vmovdqu64 zmm0..3` (which suffered 1,457 PTI misaligned 64B cache-line
    // splits + Zen 4 256-bit ZMM double-pump + 112.9 PTI DRAM latency at 0.138 IPC) with
    // 64B-aligned WC store bursts using 256-bit `ymm0..ymm3` (Win64 volatile only!).
    // Uses strictly non-overlapping aligned head & tail stores so we never spill into or
    // re-open an adjacent 64B WC line or cross a 64B source line on 16B-aligned heads.
    // For reusable copies (`193 <= r8 < 16384`), skips zero-distance `[0..512)` lines
    // and warms at most 8 L2 lines (`prefetcht1`) so cross-reader guest heap lines stay
    // warm without saturating L1D MABs or evicting L1D/competing with WB RFOs. The
    // `1280 <= r8 < 16384` loop (`100:`) streams 1024B-ahead `prefetcht1`.
    // For large single-pass streaming copies (`r8 >= 16384`), branches out-of-line to
    // `400:` to warm 8 bounded lines (`[rdx + 1024 .. rdx + 1536)`) and stream
    // 1536B-ahead `prefetchnta` (4 lines per 256B iter, staying healthy within Zen 4's
    // 22 L1D MABs while hiding DDR5 latency without polluting L2/L3).
    ".p2align 4",
    ".globl larp_read_in_place_avx2_wide",
    ".def larp_read_in_place_avx2_wide; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2_wide",
    "larp_read_in_place_avx2_wide:",
    ".seh_endprologue",
    "cmp r8, 256",
    "jb larp_read_in_place_avx2",
    ".globl larp_read_in_place_avx2_wide_start",
    "larp_read_in_place_avx2_wide_start:",
    // Fall straight through into `10:` when `dst` (`rcx`) is already 64B-aligned
    // (guaranteed for `>= 64B` staging arena cuts); unaligned `dst` branches
    // out-of-line to `300:` (strictly inside `[avx2_wide_start, avx2_wide_end)`).
    // After `300:`, `rcx` is 64B-aligned and `r8 >= 256 - 63 = 193`.
    "test cl, 63",
    "jnz 300f",
    "10:",
    // Large single-pass streaming copies (`r8 >= 16384`) use `prefetchnta`
    // out-of-line at `400:`; smaller copies (`193..1279`) branch out-of-line
    // to `311:`. For `1280 <= r8 < 16384`, fall straight through with 8 bounded
    // `prefetcht1` lines (`[512..1024)`) into the 1024B-ahead L2 loop `100:`
    // (skipping zero/near-zero-distance `[0..512)` lines).
    "cmp r8, 16384",
    "jae 400f",
    "cmp r8, 1280",
    "jb 311f",
    "prefetcht1 [rdx + 512]",
    "prefetcht1 [rdx + 576]",
    "prefetcht1 [rdx + 640]",
    "prefetcht1 [rdx + 704]",
    "prefetcht1 [rdx + 768]",
    "prefetcht1 [rdx + 832]",
    "prefetcht1 [rdx + 896]",
    "prefetcht1 [rdx + 960]",
    "sub r8, 1280",
    ".p2align 5",
    "100:",
    "prefetcht1 [rdx + 1024]",
    "prefetcht1 [rdx + 1088]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "prefetcht1 [rdx + 1152]",
    "prefetcht1 [rdx + 1216]",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 100b",
    // Restore to `(remaining - 256)` (`1024 = 1280 - 256`); at least 1024B remain,
    // so fall straight into the pre-biased 256B drain loop `11:`.
    "add r8, 1024",
    ".p2align 4",
    "11:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 11b",
    "add r8, 256",
    "12:",
    "cmp r8, 128",
    "jb 13f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "13:",
    "cmp r8, 64",
    "jb 14f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "14:",
    "cmp r8, 32",
    "jb 140f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "140:",
    "test r8, r8",
    "jz 15f",
    // Strictly non-overlapping aligned tail inside `[rcx, rcx + r8)` so we never
    // re-open an already-completed 64-byte Write-Combining line via `[rcx + r8 - 64]`.
    "test r8, 16",
    "jz 141f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "141:",
    "test r8, 8",
    "jz 142f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "142:",
    "test r8, 4",
    "jz 143f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "143:",
    "test r8, 2",
    "jz 144f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "144:",
    "test r8, 1",
    "jz 15f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "jmp 15f",
    // Out-of-line staged in-bounds `prefetcht1` warmup for `193 <= r8 < 1280`.
    // Skips zero/near-zero-distance `[0..512)` lines and caps warmup at 8 L2 lines
    // (`[512..1024)`) so short copies never saturate L1D MABs.
    "311:",
    "cmp r8, 768",
    "jb 101f",
    "prefetcht1 [rdx + 512]",
    "prefetcht1 [rdx + 576]",
    "prefetcht1 [rdx + 640]",
    "prefetcht1 [rdx + 704]",
    "cmp r8, 1024",
    "jb 101f",
    "prefetcht1 [rdx + 768]",
    "prefetcht1 [rdx + 832]",
    "prefetcht1 [rdx + 896]",
    "prefetcht1 [rdx + 960]",
    "101:",
    "sub r8, 256",
    "jae 11b",
    "add r8, 256",
    "jmp 12b",
    // Out-of-line 1536B-ahead non-temporal streaming loop for large copies (`r8 >= 16384`).
    // Leading burst is bounded to 8 lines (`[1024..1536)`), contiguous with `401:`'s
    // `[1536..1792)` prefetch window. Strictly inside `[avx2_wide_start, avx2_wide_end)`
    // with `rcx` 64B-aligned.
    "400:",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "sub r8, 1792",
    ".p2align 5",
    "401:",
    "prefetchnta [rdx + 1536]",
    "prefetchnta [rdx + 1600]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "prefetchnta [rdx + 1664]",
    "prefetchnta [rdx + 1728]",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 401b",
    "add r8, 1536",
    "jmp 11b",
    // Out-of-line non-overlapping naturally aligned head for `len >= 256 && (dst & 63) != 0`.
    "300:",
    "test cl, 15",
    "jz 304f",
    "test cl, 1",
    "jz 301f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "301:",
    "test cl, 2",
    "jz 302f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "302:",
    "test cl, 4",
    "jz 303f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "303:",
    "test cl, 8",
    "jz 304f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "304:",
    "test cl, 16",
    "jz 305f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "305:",
    "test cl, 32",
    "jz 10b",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 10b",
    ".globl larp_read_in_place_avx2_wide_end",
    "larp_read_in_place_avx2_wide_end:",
    "15:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_wide_fault",
    "larp_read_in_place_avx2_wide_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_read_in_place_avx2_wide_guard",
    "larp_read_in_place_avx2_wide_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // Cycle 1 Lane 4: VEH-safe aligned-source + aligned-WC AVX2 copy (`dst=rcx, src=rdx, len=r8`).
    // Eliminates 64B cache-line-split `vmovdqu` loads for 4B/8B/16B/32B-aligned `src`
    // (including when `300:` shifts `src` to align `dst` to 64B) via `vmovdqa` +
    // `vperm2i128` (+ `vpalignr` for 4/8/12/20/24/28B offsets), using strictly Win64
    // volatile registers (`rax,rcx,rdx,r8,ymm0..ymm5`) and leaf VEH semantics.
    // Also promotes `< 16384` copies from L2-only `prefetcht1` (which forced demand
    // L1D->L2 refills on every load) to L1D `prefetcht0` starting at `+256B` (bounded
    // to 12 lines), and warms `[256..1280)` on `>= 16384` `prefetchnta` streaming loops.
    // Note: for `k in {4,8,12,20,24,28}`, the preload reads the aligned 32B block
    // `[rdx & !31]` (always on the exact same 4 KiB page and 64B line as `rdx`; the
    // `k` leading bytes are discarded by `vpalignr` and never stored).
    ".p2align 4",
    ".globl larp_read_in_place_avx2_wide_aligned",
    ".def larp_read_in_place_avx2_wide_aligned; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2_wide_aligned",
    "larp_read_in_place_avx2_wide_aligned:",
    ".seh_endprologue",
    "cmp r8, 256",
    "jb larp_read_in_place_avx2",
    ".globl larp_read_in_place_avx2_wide_aligned_start",
    "larp_read_in_place_avx2_wide_aligned_start:",
    // Align `dst` (`rcx`) to 64B first (preserving non-overlapping WC bursts).
    "test cl, 63",
    "jnz 300f",
    "10:",
    // Hot path: `(src & 31) == 0` falls straight through with zero taken branches.
    // Any non-32B-aligned `src` routes out-of-line to `500:` (still inside the
    // VEH-guarded range) so `100:`/`401:`/`11:` use aligned `vmovdqa` loads.
    "test dl, 31",
    "jnz 500f",
    "cmp r8, 16384",
    "jae 400f",
    "cmp r8, 1280",
    "jb 311f",
    // Warm 12 L1D lines (`[256..1024)`) skipping zero-distance `[0..256)` lines;
    // 12 prefetches + 4 demand `[0..256)` misses = 16/22 Zen 4 L1D MABs.
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1280",
    ".p2align 5",
    "100:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 100b",
    "add r8, 1024",
    ".p2align 4",
    "11:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 11b",
    "add r8, 256",
    // Shared non-overlapping tail (uses `vmovdqu` on `src` so `500:`/`700:` share it).
    "12:",
    "cmp r8, 128",
    "jb 13f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    // `5049..5289` can enter `12:` with `256 <= r8 <= 283` (`256 + head - 1`);
    // loop `128B` chunks until `r8 < 128` so `140:` never drops bit `32`.
    "cmp r8, 128",
    "jae 12b",
    "13:",
    "cmp r8, 64",
    "jb 14f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "14:",
    "cmp r8, 32",
    "jb 140f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "140:",
    "test r8, r8",
    "jz 15f",
    "test r8, 16",
    "jz 141f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "141:",
    "test r8, 8",
    "jz 142f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "142:",
    "test r8, 4",
    "jz 143f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "143:",
    "test r8, 2",
    "jz 144f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "144:",
    "test r8, 1",
    "jz 15f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "jmp 15f",
    // Out-of-line staged in-bounds `prefetcht0` warmup for `193 <= r8 < 1280` (`src` 32B-aligned).
    "311:",
    "cmp r8, 512",
    "jb 101f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "cmp r8, 768",
    "jb 101f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "cmp r8, 1024",
    "jb 101f",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "101:",
    "sub r8, 256",
    "jae 11b",
    "add r8, 256",
    "jmp 12b",
    // Out-of-line 1280B-ahead non-temporal streaming loop (`r8 >= 16384`, `src` 32B-aligned).
    // Warms 16 lines `[256..1280)` (16 + 4 demand `[0..256)` = 20/22 MABs), closing the
    // former `[256..512)` unprefetched demand hole and staying contiguous with `401:`'s
    // `[1280..1536)` window.
    "400:",
    // Large streaming copies (`r8 >= 512 KiB`): let Zen 4 HW prefetcher stream
    // without manual `prefetchnta` (+23% at 1 MiB, +45% at 12 MiB warm; +11%/+7.5% cold).
    "cmp r8, 524288",
    "jae 450f",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1536",
    ".p2align 5",
    "401:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 401b",
    "add r8, 1280",
    "jmp 11b",
    ".p2align 5",
    "450:",
    "sub r8, 256",
    ".p2align 5",
    "451:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 451b",
    "add r8, 256",
    "jmp 12b",
    // Out-of-line non-overlapping naturally aligned head for `(dst & 63) != 0`.
    "300:",
    "test cl, 15",
    "jz 304f",
    "test cl, 1",
    "jz 301f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "301:",
    "test cl, 2",
    "jz 302f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "302:",
    "test cl, 4",
    "jz 303f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "303:",
    "test cl, 8",
    "jz 304f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "304:",
    "test cl, 16",
    "jz 305f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "305:",
    "test cl, 32",
    "jz 10b",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 10b",

    // Out-of-line aligned-`src` dispatcher (`dst` 64B-aligned, `(src & 31) != 0`).
    // Routes all 4B/8B/16B-aligned sources (`k in {4,8,12,16,20,24,28}`) to zero-split
    // `vmovdqa` + `vperm2i128` (+ `vpalignr`) loops; odd 1B/2B offsets fall through to `700:`.
    "500:",
    "test dl, 3",
    "jnz 700f",
    "mov eax, edx",
    "and eax, 31",
    "cmp eax, 16",
    "je 5160f",
    "cmp eax, 8",
    "je 5080f",
    "cmp eax, 24",
    "je 5240f",
    "cmp eax, 4",
    "je 5040f",
    "cmp eax, 12",
    "je 5120f",
    "cmp eax, 20",
    "je 5200f",
    "jmp 5280f",

    // `src & 31 == 16` (`head = 16`): `vmovdqa` + `vperm2i128` (zero splits, 1 perm/32B),
    // with dedicated `prefetcht0` (`< 16384`) and `prefetchnta` (`>= 16384`) loops.
    "5160:",
    "sub r8, 272",
    "jb 5169f",
    "vmovdqa xmm4, xmmword ptr [rdx]",
    "vperm2i128 ymm4, ymm4, ymm4, 0x01",
    "add rdx, 16",
    "cmp r8, 16112",
    "jae 5164f",
    "cmp r8, 1024",
    "jb 5162f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1024",
    ".p2align 5",
    "5161:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5161b",
    "add r8, 1024",
    ".p2align 4",
    "5162:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5162b",
    "sub rdx, 16",
    "5169:",
    "add r8, 272",
    "jmp 12b",
    "5164:",
    // Large streaming copies (`>= 512 KiB`, `524288 - 272 = 524016`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524016",
    "jae 5162b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1280",
    ".p2align 5",
    "5165:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5165b",
    "add r8, 1280",
    "jmp 5162b",

    // Case A (`src & 31 = k in {4,8,12}`, `head = 32 - k`): preload `[rdx & !31]`,
    // then `vmovdqa` + `vperm2i128(prev, curr, 0x21)` + `vpalignr(T, prev, k)`,
    // with dedicated `prefetcht0` (`< 16384`), branch-free drain, and `prefetchnta` (`>= 16384`) loops.
    // `src & 31 == 4` (`head = 28`, `sub = 284`, `stream = 16384 - 284 = 16100`).
    "5040:",
    "sub r8, 284",
    "jb 5049f",
    "mov rax, rdx",
    "and rax, -32",
    "vmovdqa ymm4, ymmword ptr [rax]",
    "lea rdx, [rax + 32]",
    "cmp r8, 16100",
    "jae 5044f",
    "cmp r8, 1024",
    "jb 5042f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1024",
    ".p2align 5",
    "5041:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 4",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 4",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 4",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 4",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 4",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 4",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 4",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5041b",
    "add r8, 1024",
    ".p2align 4",
    "5042:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 4",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 4",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 4",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 4",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 4",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 4",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 4",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5042b",
    "sub rdx, 28",
    "5049:",
    "add r8, 284",
    "jmp 12b",
    "5044:",
    // Large streaming copies (`>= 512 KiB`, `524288 - 284 = 524004`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524004",
    "jae 5042b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1280",
    ".p2align 5",
    "5045:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 4",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 4",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 4",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 4",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 4",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 4",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 4",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5045b",
    "add r8, 1280",
    "jmp 5042b",

    // `src & 31 == 8` (`head = 24`, `sub = 280`, `stream = 16384 - 280 = 16104`).
    "5080:",
    "sub r8, 280",
    "jb 5089f",
    "mov rax, rdx",
    "and rax, -32",
    "vmovdqa ymm4, ymmword ptr [rax]",
    "lea rdx, [rax + 32]",
    "cmp r8, 16104",
    "jae 5084f",
    "cmp r8, 1024",
    "jb 5082f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1024",
    ".p2align 5",
    "5081:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 8",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 8",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 8",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 8",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 8",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 8",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 8",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5081b",
    "add r8, 1024",
    ".p2align 4",
    "5082:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 8",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 8",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 8",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 8",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 8",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 8",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 8",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5082b",
    "sub rdx, 24",
    "5089:",
    "add r8, 280",
    "jmp 12b",
    "5084:",
    // Large streaming copies (`>= 512 KiB`, `524288 - 280 = 524008`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524008",
    "jae 5082b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1280",
    ".p2align 5",
    "5085:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 8",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 8",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 8",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 8",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 8",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 8",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 8",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5085b",
    "add r8, 1280",
    "jmp 5082b",

    // `src & 31 == 12` (`head = 20`, `sub = 276`, `stream = 16384 - 276 = 16108`).
    "5120:",
    "sub r8, 276",
    "jb 5129f",
    "mov rax, rdx",
    "and rax, -32",
    "vmovdqa ymm4, ymmword ptr [rax]",
    "lea rdx, [rax + 32]",
    "cmp r8, 16108",
    "jae 5124f",
    "cmp r8, 1024",
    "jb 5122f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1024",
    ".p2align 5",
    "5121:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 12",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 12",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 12",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 12",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 12",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 12",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 12",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5121b",
    "add r8, 1024",
    ".p2align 4",
    "5122:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 12",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 12",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 12",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 12",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 12",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 12",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 12",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5122b",
    "sub rdx, 20",
    "5129:",
    "add r8, 276",
    "jmp 12b",
    "5124:",
    // Large streaming copies (`>= 512 KiB`, `524288 - 276 = 524012`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524012",
    "jae 5122b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1280",
    ".p2align 5",
    "5125:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm4, 12",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm4, ymm0, 12",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 12",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm4, ymm2, 12",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm5, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm3, ymm0, 12",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm5, ymm1, 12",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm3, ymm2, 12",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5125b",
    "add r8, 1280",
    "jmp 5122b",

    // Case B (`src & 31 = k in {20,24,28}`, `r = k - 16`, `head = 32 - k`): preload `[rdx & !31]`,
    // then `vmovdqa` + `vperm2i128(prev, curr, 0x21)` + `vpalignr(curr, T, r)`,
    // with dedicated `prefetcht0` (`< 16384`), branch-free drain, and `prefetchnta` (`>= 16384`) loops.
    // `src & 31 == 20` (`r = 4`, `head = 12`, `sub = 268`, `stream = 16384 - 268 = 16116`).
    "5200:",
    "sub r8, 268",
    "jb 5209f",
    "mov rax, rdx",
    "and rax, -32",
    "vmovdqa ymm4, ymmword ptr [rax]",
    "lea rdx, [rax + 32]",
    "cmp r8, 16116",
    "jae 5204f",
    "cmp r8, 1024",
    "jb 5202f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1024",
    ".p2align 5",
    "5201:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 4",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 4",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 4",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5201b",
    "add r8, 1024",
    ".p2align 4",
    "5202:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 4",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 4",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 4",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5202b",
    "sub rdx, 12",
    "5209:",
    "add r8, 268",
    "jmp 12b",
    "5204:",
    // Large streaming copies (`>= 512 KiB`, `524288 - 268 = 524020`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524020",
    "jae 5202b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1280",
    ".p2align 5",
    "5205:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 4",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 4",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 4",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 4",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 4",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5205b",
    "add r8, 1280",
    "jmp 5202b",

    // `src & 31 == 24` (`r = 8`, `head = 8`, `sub = 264`, `stream = 16384 - 264 = 16120`).
    "5240:",
    "sub r8, 264",
    "jb 5249f",
    "mov rax, rdx",
    "and rax, -32",
    "vmovdqa ymm4, ymmword ptr [rax]",
    "lea rdx, [rax + 32]",
    "cmp r8, 16120",
    "jae 5244f",
    "cmp r8, 1024",
    "jb 5242f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1024",
    ".p2align 5",
    "5241:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 8",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 8",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 8",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5241b",
    "add r8, 1024",
    ".p2align 4",
    "5242:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 8",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 8",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 8",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5242b",
    "sub rdx, 8",
    "5249:",
    "add r8, 264",
    "jmp 12b",
    "5244:",
    // Large streaming copies (`>= 512 KiB`, `524288 - 264 = 524024`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524024",
    "jae 5242b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1280",
    ".p2align 5",
    "5245:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 8",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 8",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 8",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 8",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 8",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5245b",
    "add r8, 1280",
    "jmp 5242b",

    // `src & 31 == 28` (`r = 12`, `head = 4`, `sub = 260`, `stream = 16384 - 260 = 16124`).
    "5280:",
    "sub r8, 260",
    "jb 5289f",
    "mov rax, rdx",
    "and rax, -32",
    "vmovdqa ymm4, ymmword ptr [rax]",
    "lea rdx, [rax + 32]",
    "cmp r8, 16124",
    "jae 5284f",
    "cmp r8, 1024",
    "jb 5282f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1024",
    ".p2align 5",
    "5281:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 12",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 12",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 12",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5281b",
    "add r8, 1024",
    ".p2align 4",
    "5282:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 12",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 12",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 12",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5282b",
    "sub rdx, 4",
    "5289:",
    "add r8, 260",
    "jmp 12b",
    "5284:",
    // Large streaming copies (`>= 512 KiB`, `524288 - 260 = 524028`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524028",
    "jae 5282b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1280",
    ".p2align 5",
    "5285:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vperm2i128 ymm5, ymm4, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 12",
    "vmovdqa ymmword ptr [rcx], ymm5",
    "vperm2i128 ymm4, ymm0, ymm1, 0x21",
    "vpalignr ymm4, ymm1, ymm4, 12",
    "vmovdqa ymmword ptr [rcx + 32], ymm4",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 64], ymm5",
    "vperm2i128 ymm4, ymm2, ymm3, 0x21",
    "vpalignr ymm4, ymm3, ymm4, 12",
    "vmovdqa ymmword ptr [rcx + 96], ymm4",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm4, ymmword ptr [rdx + 224]",
    "vperm2i128 ymm5, ymm3, ymm0, 0x21",
    "vpalignr ymm5, ymm0, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 128], ymm5",
    "vperm2i128 ymm3, ymm0, ymm1, 0x21",
    "vpalignr ymm3, ymm1, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 160], ymm3",
    "vperm2i128 ymm5, ymm1, ymm2, 0x21",
    "vpalignr ymm5, ymm2, ymm5, 12",
    "vmovdqa ymmword ptr [rcx + 192], ymm5",
    "vperm2i128 ymm3, ymm2, ymm4, 0x21",
    "vpalignr ymm3, ymm4, ymm3, 12",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 5285b",
    "add r8, 1280",
    "jmp 5282b",

    // Out-of-line fallback for odd 1B/2B-aligned `src` (`(src & 3) != 0`), keeping
    // 64B-aligned `vmovdqa` WC stores and tuned `prefetcht0`/`prefetchnta` windows.
    "700:",
    "cmp r8, 16384",
    "jae 740f",
    "cmp r8, 1280",
    "jb 731f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1280",
    ".p2align 5",
    "710:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 710b",
    "add r8, 1024",
    ".p2align 4",
    "711:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 711b",
    "add r8, 256",
    "jmp 12b",
    "731:",
    "cmp r8, 512",
    "jb 732f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "cmp r8, 768",
    "jb 732f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "cmp r8, 1024",
    "jb 732f",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "732:",
    "sub r8, 256",
    "jae 711b",
    "add r8, 256",
    "jmp 12b",
    "740:",
    // Large streaming copies (`>= 512 KiB`): let HW prefetcher stream (`b68e1779`).
    "cmp r8, 524288",
    "jae 732b",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1536",
    ".p2align 5",
    "741:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm1",
    "vmovdqa ymmword ptr [rcx + 192], ymm2",
    "vmovdqa ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 741b",
    "add r8, 1280",
    "jmp 711b",
    ".globl larp_read_in_place_avx2_wide_aligned_end",
    "larp_read_in_place_avx2_wide_aligned_end:",
    "15:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_wide_aligned_fault",
    "larp_read_in_place_avx2_wide_aligned_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_read_in_place_avx2_wide_aligned_guard",
    "larp_read_in_place_avx2_wide_aligned_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // Wave 8.6A: VEH-safe runtime-dispatched AVX-512F 512B/iter copy (`dst=rcx, src=rdx, len=r8`).
    // Leaf Win64 function using ONLY volatile registers
    // (`rax,rcx,rdx,r8,zmm0..zmm5,zmm16,zmm17`) — zero callee-saved `xmm6..xmm15`
    // touches (note: `zmm6..zmm7` would clobber Win64 callee-saved `xmm6..xmm7`!)
    // and pure AVX-512F + AVX2 instructions (`vmovdqa64`/`vmovdqu64` on `zmm`,
    // `vmovdqa`/`vmovdqu` on `ymm`/`xmm`; zero BW/DQ/VL required).
    // Aligns `dst` to 64B via non-overlapping naturally aligned head (`880:`), then:
    // - `(src & 63) == 0`: `vmovdqa64` loads + `vmovdqa64` stores (512B/iter)
    // - `(src & 63) != 0`: `vmovdqu64` loads + `vmovdqa64` stores (512B/iter)
    // Prefetch policy (preserving `b68e1779`):
    // - `r8 < 16384`: `prefetcht0` (warm `[512..1280)` = 12 lines + 8 demand = 20/22 MABs)
    // - `16384 <= r8 < 524288`: `prefetchnta` (warm `[512..1280)`, stream `[1280..1792)`)
    // - `r8 >= 524288` (`512 KiB`): NO manual prefetch (let HW prefetcher stream)
    // `< 256B` tail-jumps directly to `larp_read_in_place_avx2` (own VEH span).
    // Returns `0` on success, `1` on fault, `2` on guard page (re-armed by VEH).
    ".p2align 4",
    ".globl larp_read_in_place_avx512_wide_aligned",
    ".def larp_read_in_place_avx512_wide_aligned; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx512_wide_aligned",
    "larp_read_in_place_avx512_wide_aligned:",
    ".seh_endprologue",
    "cmp r8, 256",
    "jb larp_read_in_place_avx2",
    ".globl larp_read_in_place_avx512_wide_aligned_start",
    "larp_read_in_place_avx512_wide_aligned_start:",
    // Align `dst` (`rcx`) to 64B first (preserving non-overlapping WC bursts).
    "test cl, 63",
    "jnz 880f",
    "800:",
    // Aligned-`src` hot path (`(src & 63) == 0`) falls straight through to `vmovdqa64`;
    // unaligned `src` routes out-of-line to `850:` (`vmovdqu64`) inside the same VEH span.
    "test dl, 63",
    "jnz 850f",
    "cmp r8, 16384",
    "jae 820f",
    "cmp r8, 1792",
    "jb 805f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "sub r8, 1792",
    ".p2align 5",
    "801:",
    "prefetcht0 [rdx + 1280]",
    "prefetcht0 [rdx + 1344]",
    "prefetcht0 [rdx + 1408]",
    "prefetcht0 [rdx + 1472]",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "prefetcht0 [rdx + 1536]",
    "prefetcht0 [rdx + 1600]",
    "prefetcht0 [rdx + 1664]",
    "prefetcht0 [rdx + 1728]",
    "vmovdqa64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqa64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqa64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 801b",
    "add r8, 1280",
    "jmp 810f",
    "805:",
    "cmp r8, 512",
    "jb 840f",
    "cmp r8, 768",
    "jb 806f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "cmp r8, 1024",
    "jb 806f",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "cmp r8, 1280",
    "jb 806f",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "806:",
    "sub r8, 512",
    ".p2align 4",
    "810:",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "vmovdqa64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqa64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqa64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 810b",
    "add r8, 512",
    "jmp 840f",
    "820:",
    // Large streaming copies (`r8 >= 512 KiB`): skip manual `prefetchnta` (`b68e1779`).
    "cmp r8, 524288",
    "jae 830f",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1792",
    ".p2align 5",
    "821:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "prefetchnta [rdx + 1536]",
    "prefetchnta [rdx + 1600]",
    "prefetchnta [rdx + 1664]",
    "prefetchnta [rdx + 1728]",
    "vmovdqa64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqa64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqa64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 821b",
    "add r8, 1280",
    "jmp 810b",
    ".p2align 5",
    "830:",
    "sub r8, 512",
    ".p2align 5",
    "831:",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "vmovdqa64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqa64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqa64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 831b",
    "add r8, 512",
    "jmp 840f",
    // -------- Unaligned `src` (`(src & 63) != 0`, `dst` 64B-aligned) --------
    "850:",
    "cmp r8, 16384",
    "jae 870f",
    "cmp r8, 1792",
    "jb 855f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "sub r8, 1792",
    ".p2align 5",
    "851:",
    "prefetcht0 [rdx + 1280]",
    "prefetcht0 [rdx + 1344]",
    "prefetcht0 [rdx + 1408]",
    "prefetcht0 [rdx + 1472]",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "prefetcht0 [rdx + 1536]",
    "prefetcht0 [rdx + 1600]",
    "prefetcht0 [rdx + 1664]",
    "prefetcht0 [rdx + 1728]",
    "vmovdqu64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqu64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqu64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqu64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 851b",
    "add r8, 1280",
    "jmp 860f",
    "855:",
    "cmp r8, 512",
    "jb 840f",
    "cmp r8, 768",
    "jb 856f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "cmp r8, 1024",
    "jb 856f",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "cmp r8, 1280",
    "jb 856f",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "856:",
    "sub r8, 512",
    ".p2align 4",
    "860:",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "vmovdqu64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqu64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqu64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqu64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 860b",
    "add r8, 512",
    "jmp 840f",
    "870:",
    // Large unaligned streaming copies (`r8 >= 512 KiB`): skip manual `prefetchnta` (`b68e1779`).
    "cmp r8, 524288",
    "jae 875f",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1792",
    ".p2align 5",
    "871:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "prefetchnta [rdx + 1536]",
    "prefetchnta [rdx + 1600]",
    "prefetchnta [rdx + 1664]",
    "prefetchnta [rdx + 1728]",
    "vmovdqu64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqu64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqu64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqu64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 871b",
    "add r8, 1280",
    "jmp 860b",
    ".p2align 5",
    "875:",
    "sub r8, 512",
    ".p2align 5",
    "876:",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "vmovdqu64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqu64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqu64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqu64 zmm17, zmmword ptr [rdx + 448]",
    "vmovdqa64 zmmword ptr [rcx + 256], zmm4",
    "vmovdqa64 zmmword ptr [rcx + 320], zmm5",
    "vmovdqa64 zmmword ptr [rcx + 384], zmm16",
    "vmovdqa64 zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 876b",
    "add r8, 512",
    "jmp 840f",
    // Shared non-overlapping tail (`0 <= r8 <= 511`, `rcx` 64B-aligned).
    "840:",
    "cmp r8, 256",
    "jb 841f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "841:",
    "cmp r8, 128",
    "jb 842f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "842:",
    "cmp r8, 64",
    "jb 843f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "843:",
    "cmp r8, 32",
    "jb 844f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "844:",
    "test r8, r8",
    "jz 849f",
    "test r8, 16",
    "jz 845f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "845:",
    "test r8, 8",
    "jz 846f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "846:",
    "test r8, 4",
    "jz 847f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "847:",
    "test r8, 2",
    "jz 848f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "848:",
    "test r8, 1",
    "jz 849f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "jmp 849f",
    // Out-of-line non-overlapping naturally aligned head for `(dst & 63) != 0`.
    "880:",
    "test cl, 15",
    "jz 884f",
    "test cl, 1",
    "jz 881f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "881:",
    "test cl, 2",
    "jz 882f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "882:",
    "test cl, 4",
    "jz 883f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "883:",
    "test cl, 8",
    "jz 884f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "884:",
    "test cl, 16",
    "jz 885f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "885:",
    "test cl, 32",
    "jz 800b",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 800b",
    ".globl larp_read_in_place_avx512_wide_aligned_end",
    "larp_read_in_place_avx512_wide_aligned_end:",
    "849:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx512_wide_aligned_fault",
    "larp_read_in_place_avx512_wide_aligned_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_read_in_place_avx512_wide_aligned_guard",
    "larp_read_in_place_avx512_wide_aligned_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // Wave 8.7C / W17: VEH-safe runtime-dispatched AVX-512F 512B/iter WC streaming copy
    // (`dst=rcx, src=rdx, len=r8`).
    // Uses 64B-aligned `vmovdqa64` loads + non-temporal `vmovntdq` stores (pure AVX-512F;
    // zero BW/DQ/VL required). For `1792 <= r8 < 524288`, issues strictly bounded
    // 1280B-ahead `prefetchnta` inside `[src, src + len)` (never 1 byte past the last
    // 64B cache line of `[src, src + len)`). For `r8 >= 524288`, skips manual prefetches
    // so the Zen 4 HW prefetcher streams cleanly (`safecopy.rs:324`, `safecopy.rs:1259`).
    // For unaligned `src` (`(src & 63) != 0`), loads strictly 64B-aligned cache lines
    // `[src & !63 + k*64]` and recombines via pure AVX-512F `vpermt2q` (plus `vpsrlq`/
    // `vpsllq`/`vporq` when `(src & 7) != 0`) so zero split loads execute and no byte
    // past the last line containing `[src, src + len)` is ever read.
    // Strictly volatile Win64 registers ONLY (`rax,rcx,rdx,r8..r10,zmm0..5,zmm16,zmm17,zmm20..25,k1`).
    // Callers issue a single trailing `_mm_sfence()` after all spans.
    // `< 256B` tail-jumps directly to `larp_read_in_place_avx2` (own VEH span).
    ".p2align 4",
    ".globl larp_read_in_place_avx512_wc",
    ".def larp_read_in_place_avx512_wc; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx512_wc",
    "larp_read_in_place_avx512_wc:",
    ".seh_endprologue",
    "cmp r8, 256",
    "jb larp_read_in_place_avx2",
    ".globl larp_read_in_place_avx512_wc_start",
    "larp_read_in_place_avx512_wc_start:",
    // Align `dst` (`rcx`) to 64B first (required for `vmovntdq zmm` and WC bursts).
    "test cl, 63",
    "jnz 980f",
    "900:",
    "test dl, 63",
    "jnz 950f",
    // -------- Aligned `src` & `dst` (`(src | dst) & 63 == 0`) --------
    "cmp r8, 524288",
    "jae 909f",
    "cmp r8, 1792",
    "jb 909f",
    // Bounded warmup `[rdx + 512 .. rdx + 1280)` (12 lines, strictly `< src + len`).
    "920:",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1792",
    ".p2align 5",
    "921:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rdx + 192]",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "prefetchnta [rdx + 1536]",
    "prefetchnta [rdx + 1600]",
    "prefetchnta [rdx + 1664]",
    "prefetchnta [rdx + 1728]",
    "vmovdqa64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqa64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqa64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 448]",
    "vmovntdq zmmword ptr [rcx + 256], zmm4",
    "vmovntdq zmmword ptr [rcx + 320], zmm5",
    "vmovntdq zmmword ptr [rcx + 384], zmm16",
    "vmovntdq zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 921b",
    // Restore to `(remaining - 512)` (`1280 = 1792 - 512`); drain tail via `901:`.
    "add r8, 1280",
    "jmp 901f",
    "909:",
    "sub r8, 512",
    "jb 902f",
    ".p2align 5",
    "901:",
    // Interleave 4-line (256 B) load/NT-store bursts (matching `stream_lines_avx512`
    // and `951:`) to halve peak Load-MAB / WC fill-buffer occupancy vs 8-then-8.
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rdx + 192]",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "vmovdqa64 zmm4, zmmword ptr [rdx + 256]",
    "vmovdqa64 zmm5, zmmword ptr [rdx + 320]",
    "vmovdqa64 zmm16, zmmword ptr [rdx + 384]",
    "vmovdqa64 zmm17, zmmword ptr [rdx + 448]",
    "vmovntdq zmmword ptr [rcx + 256], zmm4",
    "vmovntdq zmmword ptr [rcx + 320], zmm5",
    "vmovntdq zmmword ptr [rcx + 384], zmm16",
    "vmovntdq zmmword ptr [rcx + 448], zmm17",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 901b",
    "902:",
    "add r8, 512",
    // Aligned non-overlapping tail (`0 <= r8 <= 511`, both `rcx` and `rdx` 64B-aligned).
    "cmp r8, 256",
    "jb 903f",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqa64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqa64 zmm3, zmmword ptr [rdx + 192]",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "903:",
    "cmp r8, 128",
    "jb 904f",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovdqa64 zmm1, zmmword ptr [rdx + 64]",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "904:",
    "cmp r8, 64",
    "jb 943f",
    "vmovdqa64 zmm0, zmmword ptr [rdx]",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "jmp 943f",
    // -------- Unaligned `src` (`(src & 63) != 0`, `dst` 64B-aligned, `r8 >= 193`) --------
    // Build pure AVX-512F qword index vector `zmm16 = [q .. q+7]` where `q = (rdx >> 3) & 7`.
    "950:",
    "vpxorq zmm16, zmm16, zmm16",
    "mov eax, 1",
    "vpbroadcastq zmm21, rax",
    "mov r9d, 0xAA",
    "kmovw k1, r9d",
    "vpaddq zmm16 {{k1}}, zmm16, zmm21",
    "mov eax, 2",
    "vpbroadcastq zmm21, rax",
    "mov r9d, 0xCC",
    "kmovw k1, r9d",
    "vpaddq zmm16 {{k1}}, zmm16, zmm21",
    "mov eax, 4",
    "vpbroadcastq zmm21, rax",
    "mov r9d, 0xF0",
    "kmovw k1, r9d",
    "vpaddq zmm16 {{k1}}, zmm16, zmm21",
    "mov eax, edx",
    "shr eax, 3",
    "and eax, 7",
    "vpbroadcastq zmm21, rax",
    "vpaddq zmm16, zmm16, zmm21",
    // Align `rax = rdx & !63` (same 64B line & 4 KiB page as `rdx`) and preload `L_0`.
    "mov rax, rdx",
    "and rax, -64",
    "vmovdqa64 zmm20, zmmword ptr [rax]",
    // `r10d = rdx & 7`: `0` -> qword-aligned `vpermt2q` loop, `1..7` -> byte-shift loop.
    "mov r10d, edx",
    "and r10d, 7",
    "jnz 960f",
    "cmp r8, 524288",
    "jae 957f",
    "cmp r8, 1792",
    "jb 957f",
    // Bounded warmup `[rax + 576 .. rax + 1280)` (11 lines; since `rax < rdx`,
    // `rax + 1792 < rdx + 1792 <= src + len`, strictly zero bytes past end).
    "955:",
    "prefetchnta [rax + 576]",
    "prefetchnta [rax + 640]",
    "prefetchnta [rax + 704]",
    "prefetchnta [rax + 768]",
    "prefetchnta [rax + 832]",
    "prefetchnta [rax + 896]",
    "prefetchnta [rax + 960]",
    "prefetchnta [rax + 1024]",
    "prefetchnta [rax + 1088]",
    "prefetchnta [rax + 1152]",
    "prefetchnta [rax + 1216]",
    "sub r8, 1792",
    ".p2align 5",
    "956:",
    "prefetchnta [rax + 1280]",
    "prefetchnta [rax + 1344]",
    "prefetchnta [rax + 1408]",
    "prefetchnta [rax + 1472]",
    "vmovdqa64 zmm21, zmmword ptr [rax + 64]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 128]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 192]",
    "vmovdqa64 zmm24, zmmword ptr [rax + 256]",
    "vmovdqa64 zmm0, zmm20",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm24",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "prefetchnta [rax + 1536]",
    "prefetchnta [rax + 1600]",
    "prefetchnta [rax + 1664]",
    "prefetchnta [rax + 1728]",
    "vmovdqa64 zmm21, zmmword ptr [rax + 320]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 384]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 448]",
    "vmovdqa64 zmm20, zmmword ptr [rax + 512]",
    "vmovdqa64 zmm0, zmm24",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm20",
    "vmovntdq zmmword ptr [rcx + 256], zmm0",
    "vmovntdq zmmword ptr [rcx + 320], zmm1",
    "vmovntdq zmmword ptr [rcx + 384], zmm2",
    "vmovntdq zmmword ptr [rcx + 448], zmm3",
    "add rax, 512",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 956b",
    "add r8, 1280",
    "jmp 951f",
    "957:",
    "sub r8, 512",
    "jb 952f",
    ".p2align 5",
    "951:",
    "vmovdqa64 zmm21, zmmword ptr [rax + 64]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 128]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 192]",
    "vmovdqa64 zmm24, zmmword ptr [rax + 256]",
    "vmovdqa64 zmm0, zmm20",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm24",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "vmovdqa64 zmm21, zmmword ptr [rax + 320]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 384]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 448]",
    "vmovdqa64 zmm20, zmmword ptr [rax + 512]",
    "vmovdqa64 zmm0, zmm24",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm20",
    "vmovntdq zmmword ptr [rcx + 256], zmm0",
    "vmovntdq zmmword ptr [rcx + 320], zmm1",
    "vmovntdq zmmword ptr [rcx + 384], zmm2",
    "vmovntdq zmmword ptr [rcx + 448], zmm3",
    "add rax, 512",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 951b",
    "952:",
    "add r8, 512",
    "953:",
    "cmp r8, 64",
    "jb 943f",
    "vmovdqa64 zmm21, zmmword ptr [rax + 64]",
    "vmovdqa64 zmm0, zmm20",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmm20, zmm21",
    "add rax, 64",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "jmp 953b",
    // Intra-qword byte shift (`b = src & 7` in `1..=7`, `q` in `0..=7`).
    // `zmm17 = [q+1 .. q+8]` (all in `1..=15`); VEX `xmm4`/`xmm5` keep pure AVX-512F (zero VL).
    // Uses `r9`/`r9d` scratch so `rax` (`src_a = rdx & !63`) stays intact for `961:`/`963:`.
    "960:",
    "mov r9d, 1",
    "vpbroadcastq zmm21, r9",
    "vpaddq zmm17, zmm16, zmm21",
    "shl r10d, 3",
    "mov r9d, r10d",
    "vmovq xmm4, r9",
    "mov r9d, 64",
    "sub r9d, r10d",
    "vmovq xmm5, r9",
    "cmp r8, 524288",
    "jae 967f",
    "cmp r8, 1792",
    "jb 967f",
    // Bounded warmup `[rax + 576 .. rax + 1280)` (11 lines; `rax < rdx` guarantees
    // `rax + 1792 < rdx + 1792 <= src + len`, strictly zero bytes past end).
    "965:",
    "prefetchnta [rax + 576]",
    "prefetchnta [rax + 640]",
    "prefetchnta [rax + 704]",
    "prefetchnta [rax + 768]",
    "prefetchnta [rax + 832]",
    "prefetchnta [rax + 896]",
    "prefetchnta [rax + 960]",
    "prefetchnta [rax + 1024]",
    "prefetchnta [rax + 1088]",
    "prefetchnta [rax + 1152]",
    "prefetchnta [rax + 1216]",
    "sub r8, 1792",
    ".p2align 5",
    "966:",
    "prefetchnta [rax + 1280]",
    "prefetchnta [rax + 1344]",
    "prefetchnta [rax + 1408]",
    "prefetchnta [rax + 1472]",
    "vmovdqa64 zmm21, zmmword ptr [rax + 64]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 128]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 192]",
    "vmovdqa64 zmm24, zmmword ptr [rax + 256]",
    "vmovdqa64 zmm0, zmm20",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm25, zmm20",
    "vpermt2q zmm25, zmm17, zmm21",
    "vpsrlq zmm0, zmm0, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm0, zmm0, zmm25",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm25, zmm21",
    "vpermt2q zmm25, zmm17, zmm22",
    "vpsrlq zmm1, zmm1, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm1, zmm1, zmm25",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm25, zmm22",
    "vpermt2q zmm25, zmm17, zmm23",
    "vpsrlq zmm2, zmm2, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm2, zmm2, zmm25",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm24",
    "vmovdqa64 zmm25, zmm23",
    "vpermt2q zmm25, zmm17, zmm24",
    "vpsrlq zmm3, zmm3, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm3, zmm3, zmm25",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "prefetchnta [rax + 1536]",
    "prefetchnta [rax + 1600]",
    "prefetchnta [rax + 1664]",
    "prefetchnta [rax + 1728]",
    "vmovdqa64 zmm21, zmmword ptr [rax + 320]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 384]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 448]",
    "vmovdqa64 zmm20, zmmword ptr [rax + 512]",
    "vmovdqa64 zmm0, zmm24",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm25, zmm24",
    "vpermt2q zmm25, zmm17, zmm21",
    "vpsrlq zmm0, zmm0, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm0, zmm0, zmm25",
    "vmovntdq zmmword ptr [rcx + 256], zmm0",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm25, zmm21",
    "vpermt2q zmm25, zmm17, zmm22",
    "vpsrlq zmm1, zmm1, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm1, zmm1, zmm25",
    "vmovntdq zmmword ptr [rcx + 320], zmm1",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm25, zmm22",
    "vpermt2q zmm25, zmm17, zmm23",
    "vpsrlq zmm2, zmm2, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm2, zmm2, zmm25",
    "vmovntdq zmmword ptr [rcx + 384], zmm2",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm20",
    "vmovdqa64 zmm25, zmm23",
    "vpermt2q zmm25, zmm17, zmm20",
    "vpsrlq zmm3, zmm3, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm3, zmm3, zmm25",
    "vmovntdq zmmword ptr [rcx + 448], zmm3",
    "add rax, 512",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 966b",
    "add r8, 1280",
    "jmp 961f",
    "967:",
    "sub r8, 512",
    "jb 962f",
    ".p2align 5",
    "961:",
    "vmovdqa64 zmm21, zmmword ptr [rax + 64]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 128]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 192]",
    "vmovdqa64 zmm24, zmmword ptr [rax + 256]",
    "vmovdqa64 zmm0, zmm20",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm25, zmm20",
    "vpermt2q zmm25, zmm17, zmm21",
    "vpsrlq zmm0, zmm0, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm0, zmm0, zmm25",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm25, zmm21",
    "vpermt2q zmm25, zmm17, zmm22",
    "vpsrlq zmm1, zmm1, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm1, zmm1, zmm25",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm25, zmm22",
    "vpermt2q zmm25, zmm17, zmm23",
    "vpsrlq zmm2, zmm2, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm2, zmm2, zmm25",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm24",
    "vmovdqa64 zmm25, zmm23",
    "vpermt2q zmm25, zmm17, zmm24",
    "vpsrlq zmm3, zmm3, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm3, zmm3, zmm25",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "vmovdqa64 zmm21, zmmword ptr [rax + 320]",
    "vmovdqa64 zmm22, zmmword ptr [rax + 384]",
    "vmovdqa64 zmm23, zmmword ptr [rax + 448]",
    "vmovdqa64 zmm20, zmmword ptr [rax + 512]",
    "vmovdqa64 zmm0, zmm24",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm25, zmm24",
    "vpermt2q zmm25, zmm17, zmm21",
    "vpsrlq zmm0, zmm0, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm0, zmm0, zmm25",
    "vmovntdq zmmword ptr [rcx + 256], zmm0",
    "vmovdqa64 zmm1, zmm21",
    "vpermt2q zmm1, zmm16, zmm22",
    "vmovdqa64 zmm25, zmm21",
    "vpermt2q zmm25, zmm17, zmm22",
    "vpsrlq zmm1, zmm1, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm1, zmm1, zmm25",
    "vmovntdq zmmword ptr [rcx + 320], zmm1",
    "vmovdqa64 zmm2, zmm22",
    "vpermt2q zmm2, zmm16, zmm23",
    "vmovdqa64 zmm25, zmm22",
    "vpermt2q zmm25, zmm17, zmm23",
    "vpsrlq zmm2, zmm2, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm2, zmm2, zmm25",
    "vmovntdq zmmword ptr [rcx + 384], zmm2",
    "vmovdqa64 zmm3, zmm23",
    "vpermt2q zmm3, zmm16, zmm20",
    "vmovdqa64 zmm25, zmm23",
    "vpermt2q zmm25, zmm17, zmm20",
    "vpsrlq zmm3, zmm3, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm3, zmm3, zmm25",
    "vmovntdq zmmword ptr [rcx + 448], zmm3",
    "add rax, 512",
    "add rdx, 512",
    "add rcx, 512",
    "sub r8, 512",
    "jae 961b",
    "962:",
    "add r8, 512",
    "963:",
    "cmp r8, 64",
    "jb 943f",
    "vmovdqa64 zmm21, zmmword ptr [rax + 64]",
    "vmovdqa64 zmm0, zmm20",
    "vpermt2q zmm0, zmm16, zmm21",
    "vmovdqa64 zmm25, zmm20",
    "vpermt2q zmm25, zmm17, zmm21",
    "vpsrlq zmm0, zmm0, xmm4",
    "vpsllq zmm25, zmm25, xmm5",
    "vporq zmm0, zmm0, zmm25",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmm20, zmm21",
    "add rax, 64",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "jmp 963b",
    // Shared non-overlapping `< 64B` tail (`0 <= r8 <= 63`, `rcx` 64B-aligned).
    "943:",
    "cmp r8, 32",
    "jb 944f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "944:",
    "test r8, r8",
    "jz 949f",
    "test r8, 16",
    "jz 945f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "945:",
    "test r8, 8",
    "jz 946f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "946:",
    "test r8, 4",
    "jz 947f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "947:",
    "test r8, 2",
    "jz 948f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "948:",
    "test r8, 1",
    "jz 949f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "jmp 949f",
    // Out-of-line non-overlapping naturally aligned head for `(dst & 63) != 0`.
    "980:",
    "test cl, 15",
    "jz 984f",
    "test cl, 1",
    "jz 981f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "981:",
    "test cl, 2",
    "jz 982f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "982:",
    "test cl, 4",
    "jz 983f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "983:",
    "test cl, 8",
    "jz 984f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "984:",
    "test cl, 16",
    "jz 985f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "985:",
    "test cl, 32",
    "jz 900b",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 900b",
    ".globl larp_read_in_place_avx512_wc_end",
    "larp_read_in_place_avx512_wc_end:",
    "949:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx512_wc_fault",
    "larp_read_in_place_avx512_wc_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_read_in_place_avx512_wc_guard",
    "larp_read_in_place_avx512_wc_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // Wave 8.7C: VEH-safe AVX2 256B/iter WC streaming fallback (`vmovntdq ymm`).
    // Clean fallback for AVX2-only CPUs (Skylake/Comet Lake/Zen 1-3).
    // Strictly volatile Win64 registers ONLY (`rax,rcx,rdx,r8,ymm0..5`).
    // Aligns `dst` to 64B (satisfying both 64B WC burst and 32B `vmovntdq ymm` alignment).
    // Callers issue a single trailing `_mm_sfence()` after all spans.
    // `< 256B` tail-jumps directly to `larp_read_in_place_avx2` (own VEH span).
    ".p2align 4",
    ".globl larp_read_in_place_avx2_wc",
    ".def larp_read_in_place_avx2_wc; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2_wc",
    "larp_read_in_place_avx2_wc:",
    ".seh_endprologue",
    "cmp r8, 256",
    "jb larp_read_in_place_avx2",
    ".globl larp_read_in_place_avx2_wc_start",
    "larp_read_in_place_avx2_wc_start:",
    "test cl, 63",
    "jnz 1080f",
    "1000:",
    "test dl, 31",
    "jnz 1050f",
    "cmp r8, 16384",
    "jae 1020f",
    "cmp r8, 1280",
    "jb 1005f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1280",
    ".p2align 5",
    "1001:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1001b",
    "add r8, 1024",
    "jmp 1010f",
    "1005:",
    "cmp r8, 256",
    "jb 1040f",
    "cmp r8, 512",
    "jb 1006f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "cmp r8, 768",
    "jb 1006f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "cmp r8, 1024",
    "jb 1006f",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "1006:",
    "sub r8, 256",
    ".p2align 4",
    "1010:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1010b",
    "add r8, 256",
    "jmp 1040f",
    "1020:",
    "cmp r8, 524288",
    "jae 1030f",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1536",
    ".p2align 5",
    "1021:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqa ymm0, ymmword ptr [rdx + 128]",
    "vmovdqa ymm1, ymmword ptr [rdx + 160]",
    "vmovdqa ymm2, ymmword ptr [rdx + 192]",
    "vmovdqa ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1021b",
    "add r8, 1280",
    "jmp 1010b",
    ".p2align 5",
    "1030:",
    "sub r8, 256",
    ".p2align 5",
    "1031:",
    "vmovdqa ymm0, ymmword ptr [rdx]",
    "vmovdqa ymm1, ymmword ptr [rdx + 32]",
    "vmovdqa ymm2, ymmword ptr [rdx + 64]",
    "vmovdqa ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymm4, ymmword ptr [rdx + 128]",
    "vmovdqa ymm5, ymmword ptr [rdx + 160]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "vmovntdq ymmword ptr [rcx + 128], ymm4",
    "vmovntdq ymmword ptr [rcx + 160], ymm5",
    "vmovdqa ymm0, ymmword ptr [rdx + 192]",
    "vmovdqa ymm1, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 192], ymm0",
    "vmovntdq ymmword ptr [rcx + 224], ymm1",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1031b",
    "add r8, 256",
    "jmp 1040f",
    // -------- Unaligned `src` (`(src & 31) != 0`, `dst` 64B-aligned) --------
    "1050:",
    "cmp r8, 16384",
    "jae 1070f",
    "cmp r8, 1280",
    "jb 1055f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "sub r8, 1280",
    ".p2align 5",
    "1051:",
    "prefetcht0 [rdx + 1024]",
    "prefetcht0 [rdx + 1088]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "prefetcht0 [rdx + 1152]",
    "prefetcht0 [rdx + 1216]",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1051b",
    "add r8, 1024",
    "jmp 1060f",
    "1055:",
    "cmp r8, 256",
    "jb 1040f",
    "cmp r8, 512",
    "jb 1056f",
    "prefetcht0 [rdx + 256]",
    "prefetcht0 [rdx + 320]",
    "prefetcht0 [rdx + 384]",
    "prefetcht0 [rdx + 448]",
    "cmp r8, 768",
    "jb 1056f",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "prefetcht0 [rdx + 640]",
    "prefetcht0 [rdx + 704]",
    "cmp r8, 1024",
    "jb 1056f",
    "prefetcht0 [rdx + 768]",
    "prefetcht0 [rdx + 832]",
    "prefetcht0 [rdx + 896]",
    "prefetcht0 [rdx + 960]",
    "1056:",
    "sub r8, 256",
    ".p2align 4",
    "1060:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1060b",
    "add r8, 256",
    "jmp 1040f",
    "1070:",
    "cmp r8, 524288",
    "jae 1075f",
    "prefetchnta [rdx + 256]",
    "prefetchnta [rdx + 320]",
    "prefetchnta [rdx + 384]",
    "prefetchnta [rdx + 448]",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "prefetchnta [rdx + 768]",
    "prefetchnta [rdx + 832]",
    "prefetchnta [rdx + 896]",
    "prefetchnta [rdx + 960]",
    "prefetchnta [rdx + 1024]",
    "prefetchnta [rdx + 1088]",
    "prefetchnta [rdx + 1152]",
    "prefetchnta [rdx + 1216]",
    "sub r8, 1536",
    ".p2align 5",
    "1071:",
    "prefetchnta [rdx + 1280]",
    "prefetchnta [rdx + 1344]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "prefetchnta [rdx + 1408]",
    "prefetchnta [rdx + 1472]",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1071b",
    "add r8, 1280",
    "jmp 1060b",
    ".p2align 5",
    "1075:",
    "sub r8, 256",
    ".p2align 5",
    "1076:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqu ymm4, ymmword ptr [rdx + 128]",
    "vmovdqu ymm5, ymmword ptr [rdx + 160]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "vmovntdq ymmword ptr [rcx + 128], ymm4",
    "vmovntdq ymmword ptr [rcx + 160], ymm5",
    "vmovdqu ymm0, ymmword ptr [rdx + 192]",
    "vmovdqu ymm1, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 192], ymm0",
    "vmovntdq ymmword ptr [rcx + 224], ymm1",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "jae 1076b",
    "add r8, 256",
    "jmp 1040f",
    // Shared non-overlapping tail (`0 <= r8 <= 255`, `rcx` 64B-aligned).
    "1040:",
    "cmp r8, 128",
    "jb 1041f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "1041:",
    "cmp r8, 64",
    "jb 1042f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "1042:",
    "cmp r8, 32",
    "jb 1043f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "1043:",
    "test r8, r8",
    "jz 1049f",
    "test r8, 16",
    "jz 1044f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "1044:",
    "test r8, 8",
    "jz 1045f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "1045:",
    "test r8, 4",
    "jz 1046f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "1046:",
    "test r8, 2",
    "jz 1047f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "1047:",
    "test r8, 1",
    "jz 1049f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "jmp 1049f",
    // Out-of-line non-overlapping naturally aligned head for `(dst & 63) != 0`.
    "1080:",
    "test cl, 15",
    "jz 1084f",
    "test cl, 1",
    "jz 1081f",
    "movzx eax, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "1081:",
    "test cl, 2",
    "jz 1082f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "1082:",
    "test cl, 4",
    "jz 1083f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "1083:",
    "test cl, 8",
    "jz 1084f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "1084:",
    "test cl, 16",
    "jz 1085f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqa xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "1085:",
    "test cl, 32",
    "jz 1000b",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 1000b",
    ".globl larp_read_in_place_avx2_wc_end",
    "larp_read_in_place_avx2_wc_end:",
    "1049:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_wc_fault",
    "larp_read_in_place_avx2_wc_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".globl larp_read_in_place_avx2_wc_guard",
    "larp_read_in_place_avx2_wc_guard:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    // W14C-3 (46-ravana 36b8d888, GPL-3.0-or-later): 1-instruction VEH-guarded
    // loads (`src=rcx, out=rdx`) returning 1 on success, 0 on fault, and 2 on
    // `PAGE_GUARD` (after `rearm_guard`), avoiding `rep movsb` startup overhead
    // on 1..8 B reads. Strictly outside `avx2` and `avx2_wide` IP ranges.
    ".p2align 4",
    ".globl larp_safe_load8",
    ".def larp_safe_load8; .scl 2; .type 32; .endef",
    ".seh_proc larp_safe_load8",
    "larp_safe_load8:",
    ".seh_endprologue",
    "movzx eax, byte ptr [rcx]",
    ".globl larp_safe_load8_end",
    "larp_safe_load8_end:",
    "mov qword ptr [rdx], rax",
    "mov eax, 1",
    "ret",
    ".globl larp_safe_load8_out",
    "larp_safe_load8_out:",
    "xor eax, eax",
    "ret",
    ".globl larp_safe_load8_guard",
    "larp_safe_load8_guard:",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    ".p2align 4",
    ".globl larp_safe_load16",
    ".def larp_safe_load16; .scl 2; .type 32; .endef",
    ".seh_proc larp_safe_load16",
    "larp_safe_load16:",
    ".seh_endprologue",
    "movzx eax, word ptr [rcx]",
    ".globl larp_safe_load16_end",
    "larp_safe_load16_end:",
    "mov qword ptr [rdx], rax",
    "mov eax, 1",
    "ret",
    ".globl larp_safe_load16_out",
    "larp_safe_load16_out:",
    "xor eax, eax",
    "ret",
    ".globl larp_safe_load16_guard",
    "larp_safe_load16_guard:",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    ".p2align 4",
    ".globl larp_safe_load32",
    ".def larp_safe_load32; .scl 2; .type 32; .endef",
    ".seh_proc larp_safe_load32",
    "larp_safe_load32:",
    ".seh_endprologue",
    "mov eax, dword ptr [rcx]",
    ".globl larp_safe_load32_end",
    "larp_safe_load32_end:",
    "mov qword ptr [rdx], rax",
    "mov eax, 1",
    "ret",
    ".globl larp_safe_load32_out",
    "larp_safe_load32_out:",
    "xor eax, eax",
    "ret",
    ".globl larp_safe_load32_guard",
    "larp_safe_load32_guard:",
    "mov eax, 2",
    "ret",
    ".seh_endproc",

    ".p2align 4",
    ".globl larp_safe_load64",
    ".def larp_safe_load64; .scl 2; .type 32; .endef",
    ".seh_proc larp_safe_load64",
    "larp_safe_load64:",
    ".seh_endprologue",
    "mov rax, qword ptr [rcx]",
    ".globl larp_safe_load64_end",
    "larp_safe_load64_end:",
    "mov qword ptr [rdx], rax",
    "mov eax, 1",
    "ret",
    ".globl larp_safe_load64_out",
    "larp_safe_load64_out:",
    "xor eax, eax",
    "ret",
    ".globl larp_safe_load64_guard",
    "larp_safe_load64_guard:",
    "mov eax, 2",
    "ret",
    ".seh_endproc",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// Copies `len` bytes from `src` to `dst`; 0 if done, 1 if a page
    /// faulted, 2 if a guard page was hit (part of `dst` may be written).
    fn larp_read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// AVX2 + branchless-small 128B/iter variant of [`larp_read_in_place`].
    fn larp_read_in_place_avx2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// AVX2 256B/iter aligned-WC + bounded-prefetch variant of [`larp_read_in_place`].
    fn larp_read_in_place_avx2_wide(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Aligned-source + L1D `prefetcht0` / warmed `prefetchnta` variant of [`larp_read_in_place_avx2_wide`].
    fn larp_read_in_place_avx2_wide_aligned(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Runtime-dispatched AVX-512F 512B/iter aligned-WC variant (`b68e1779` `>=512 KiB` no-prefetch).
    fn larp_read_in_place_avx512_wide_aligned(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Wave 8.7C: AVX-512F 512B/iter non-temporal WC streaming variant (`vmovntdq zmm`).
    fn larp_read_in_place_avx512_wc(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Wave 8.7C: AVX2 256B/iter non-temporal WC streaming fallback (`vmovntdq ymm`).
    fn larp_read_in_place_avx2_wc(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Direct zero-bounce AVX2 64B-line diff scanner (`0=done, 1=fault, 2=guard`).
    fn larp_diff_scan_avx2(src: *const u8, shadow: *const u8, full_lines: usize, out_dirty_bits: *mut u64) -> u32;
    /// Direct zero-bounce AVX-512F 512B/iter 64B-line diff scanner (`0=done, 1=fault, 2=guard`).
    fn larp_diff_scan_avx512(src: *const u8, shadow: *const u8, full_lines: usize, out_dirty_bits: *mut u64) -> u32;
    /// 1-instruction guarded loads: 1 if read into `*out`, 0 on fault, 2 on `PAGE_GUARD`.
    fn larp_safe_load8(src: usize, out: *mut u64) -> u32;
    fn larp_safe_load16(src: usize, out: *mut u64) -> u32;
    fn larp_safe_load32(src: usize, out: *mut u64) -> u32;
    fn larp_safe_load64(src: usize, out: *mut u64) -> u32;
    /// The copy instruction(s), and where a fault or guard page goes on.
    static larp_read_in_place_at: u8;
    static larp_read_in_place_fault: u8;
    static larp_read_in_place_guard: u8;
    static larp_read_in_place_avx2_start: u8;
    static larp_read_in_place_avx2_end: u8;
    static larp_read_in_place_avx2_fault: u8;
    static larp_read_in_place_avx2_guard: u8;
    static larp_diff_scan_avx2_start: u8;
    static larp_diff_scan_avx2_end: u8;
    static larp_diff_scan_avx2_fault: u8;
    static larp_diff_scan_avx2_guard: u8;
    static larp_diff_scan_avx512_start: u8;
    static larp_diff_scan_avx512_end: u8;
    static larp_diff_scan_avx512_fault: u8;
    static larp_diff_scan_avx512_guard: u8;
    static larp_read_in_place_avx2_wide_start: u8;
    static larp_read_in_place_avx2_wide_end: u8;
    static larp_read_in_place_avx2_wide_fault: u8;
    static larp_read_in_place_avx2_wide_guard: u8;
    static larp_read_in_place_avx2_wide_aligned_start: u8;
    static larp_read_in_place_avx2_wide_aligned_end: u8;
    static larp_read_in_place_avx2_wide_aligned_fault: u8;
    static larp_read_in_place_avx2_wide_aligned_guard: u8;
    static larp_read_in_place_avx512_wide_aligned_start: u8;
    static larp_read_in_place_avx512_wide_aligned_end: u8;
    static larp_read_in_place_avx512_wide_aligned_fault: u8;
    static larp_read_in_place_avx512_wide_aligned_guard: u8;
    static larp_read_in_place_avx512_wc_start: u8;
    static larp_read_in_place_avx512_wc_end: u8;
    static larp_read_in_place_avx512_wc_fault: u8;
    static larp_read_in_place_avx512_wc_guard: u8;
    static larp_read_in_place_avx2_wc_start: u8;
    static larp_read_in_place_avx2_wc_end: u8;
    static larp_read_in_place_avx2_wc_fault: u8;
    static larp_read_in_place_avx2_wc_guard: u8;
    static larp_safe_load8_end: u8;
    static larp_safe_load8_out: u8;
    static larp_safe_load8_guard: u8;
    static larp_safe_load16_end: u8;
    static larp_safe_load16_out: u8;
    static larp_safe_load16_guard: u8;
    static larp_safe_load32_end: u8;
    static larp_safe_load32_out: u8;
    static larp_safe_load32_guard: u8;
    static larp_safe_load64_end: u8;
    static larp_safe_load64_out: u8;
    static larp_safe_load64_guard: u8;
}

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct AlignedCopyMode(std::sync::atomic::AtomicU8);

/// Combined VEH-installed + copy ISA mode: `0` = uninitialized, `1` = `rep movsb`,
/// `2` = AVX2 128B/iter (`larp_read_in_place_avx2`), `3` = AVX2 256B/iter wide-WC
/// legacy (`larp_read_in_place_avx2_wide`, `LARP_SAFECOPY_ALIGNED=0`), `4` = AVX2
/// 256B/iter aligned-src + tuned `prefetcht0`/`prefetchnta` (`larp_read_in_place_avx2_wide_aligned`),
/// `5` = AVX-512F 512B/iter aligned-WC (`larp_read_in_place_avx512_wide_aligned`).
/// Write-once (`0 -> {1..5}`) after `install()`.
/// Eliminates separate `Once::call_once` + `OnceLock::get_or_init` checks on `136M` calls.
/// 64-byte aligned to avoid false sharing with mutable `NOT_IN_PLACE` counters.
#[cfg(target_arch = "x86_64")]
static COPY_MODE: AlignedCopyMode = AlignedCopyMode(std::sync::atomic::AtomicU8::new(0));

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn init_copy_mode() -> u8 {
    install();
    let avx2 = std::is_x86_feature_detected!("avx2")
        && !matches!(std::env::var("LARP_SAFECOPY_AVX2").ok().as_deref(), Some("0" | "false" | "off"));
    let wide_wc = avx2;
    let aligned_src = wide_wc
        && !matches!(
            std::env::var("LARP_SAFECOPY_ALIGNED").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        );
    let mode = if aligned_src && std::is_x86_feature_detected!("avx512f") {
        5
    } else if aligned_src {
        4
    } else if wide_wc {
        3
    } else if avx2 {
        2
    } else {
        1
    };
    COPY_MODE.0.store(mode, std::sync::atomic::Ordering::Release);
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        let name = match mode {
            5 => "avx512_wide_aligned",
            4 => "avx2_wide_aligned",
            3 => "avx2_wide_legacy",
            2 => "avx2_128",
            _ => "rep_movsb",
        };
        tracing::info!(
            "safecopy: copy_mode={mode} ({name}) LARP_SAFECOPY_ALIGNED={}",
            u8::from(mode >= 4)
        );
    }
    mode
}

/// Write-once WC streaming copy ISA mode (`LARP_SAFECOPY_WC`, default ON):
/// `0` = uninitialized, `1` = fallback (`read_in_place_raw`),
/// `2` = AVX2 256B/iter `vmovntdq ymm` (`larp_read_in_place_avx2_wc`),
/// `3` = AVX-512F 512B/iter `vmovntdq zmm` (`larp_read_in_place_avx512_wc`).
#[cfg(target_arch = "x86_64")]
static WC_MODE: AlignedCopyMode = AlignedCopyMode(std::sync::atomic::AtomicU8::new(0));

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn init_wc_mode() -> u8 {
    install();
    let avx2 = std::is_x86_feature_detected!("avx2")
        && !matches!(std::env::var("LARP_SAFECOPY_AVX2").ok().as_deref(), Some("0" | "false" | "off"));
    let wc_on = avx2
        && !matches!(
            std::env::var("LARP_SAFECOPY_WC").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        );
    let mode = if wc_on && std::is_x86_feature_detected!("avx512f") {
        3
    } else if wc_on {
        2
    } else {
        1
    };
    WC_MODE.0.store(mode, std::sync::atomic::Ordering::Release);
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        let name = match mode {
            3 => "avx512_wc_nt",
            2 => "avx2_wc_nt",
            _ => "fallback_read_in_place",
        };
        tracing::info!(
            "safecopy: wc_mode={mode} ({name}) LARP_SAFECOPY_WC={}",
            u8::from(mode >= 2)
        );
    }
    mode
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_to_wc_raw(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    let mut mode = WC_MODE.0.load(std::sync::atomic::Ordering::Relaxed);
    if mode == 0 {
        mode = init_wc_mode();
    }
    if mode >= 2 {
        if len < 256 {
            // SAFETY: VEH installed & AVX2 detected in `init_wc_mode`.
            return unsafe { larp_read_in_place_avx2(dst, src, len) };
        }
        if mode == 3 {
            // SAFETY: VEH installed & AVX-512F detected in `init_wc_mode`; caller
            // upholds `dst`/`len` and issues trailing `wc_sfence()` after all spans.
            return unsafe { larp_read_in_place_avx512_wc(dst, src, len) };
        }
        // SAFETY: VEH installed & AVX2 detected in `init_wc_mode`; caller
        // upholds `dst`/`len` and issues trailing `wc_sfence()` after all spans.
        return unsafe { larp_read_in_place_avx2_wc(dst, src, len) };
    }
    // SAFETY: fallback to temporal `read_in_place_raw` (`LARP_SAFECOPY_WC=0` or `< AVX2`).
    unsafe { read_in_place_raw(dst, src, len) }
}

/// `LARP_SAFE_LOADS` (default ON; `0|off|false|no` disables): uses 1-instruction
/// guarded loads (`load_u8..load_u64`) instead of `rep movsb` on the scalar
/// fallback path for 1, 2, 4, and 8 byte reads (`46-ravana 36b8d888`).
#[cfg(target_arch = "x86_64")]
static SAFE_LOADS_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn safe_loads_enabled() -> bool {
    match SAFE_LOADS_ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = !matches!(
                std::env::var("LARP_SAFE_LOADS").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
            );
            SAFE_LOADS_ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_in_place_scalar_small(dst: *mut u8, src: *const u8, len: usize) -> Option<u32> {
    if !safe_loads_enabled() {
        return None;
    }
    let mut val = 0u64;
    let rc = match len {
        1 => unsafe { larp_safe_load8(src as usize, &raw mut val) },
        2 => unsafe { larp_safe_load16(src as usize, &raw mut val) },
        4 => unsafe { larp_safe_load32(src as usize, &raw mut val) },
        8 => unsafe { larp_safe_load64(src as usize, &raw mut val) },
        _ => return None,
    };
    match rc {
        1 => {
            // SAFETY: caller guarantees `dst` holds `len` writable bytes.
            unsafe {
                match len {
                    1 => dst.write(val as u8),
                    2 => dst.cast::<u16>().write_unaligned(val as u16),
                    4 => dst.cast::<u32>().write_unaligned(val as u32),
                    _ => dst.cast::<u64>().write_unaligned(val),
                }
            }
            Some(0)
        }
        2 => Some(2),
        _ => Some(1),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_in_place_raw(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    // Write-once after `install()` registers the VEH via `Once::call_once` + ntdll's
    // locked handler list and publishes with `Release`; on x86_64 TSO, `Relaxed`
    // avoids pinning a compiler acquire barrier on the hot copy path while preserving
    // load-load order and `0 -> init_copy_mode()` once-initialization.
    let mut mode = COPY_MODE.0.load(std::sync::atomic::Ordering::Relaxed);
    if mode == 0 {
        mode = init_copy_mode();
    }
    if mode == 5 {
        // SAFETY: VEH installed & CPU supports AVX-512F (checked in `init_copy_mode`),
        // caller upholds `dst`/`len`, VEH catches AV/in-page/guard errors in
        // `[avx512_wide_aligned_start, avx512_wide_aligned_end)` and `[avx2_start, avx2_end)` (`< 256`).
        unsafe { larp_read_in_place_avx512_wide_aligned(dst, src, len) }
    } else if mode == 4 {
        // SAFETY: VEH installed & CPU supports AVX2 (checked in `init_copy_mode`),
        // caller upholds `dst`/`len`, VEH catches AV/in-page/guard errors in
        // `[avx2_wide_aligned_start, avx2_wide_aligned_end)` and `[avx2_start, avx2_end)` (`< 256`).
        unsafe { larp_read_in_place_avx2_wide_aligned(dst, src, len) }
    } else if mode == 3 {
        // SAFETY: VEH installed & CPU supports AVX2 (checked in `init_copy_mode`),
        // caller upholds `dst`/`len`, VEH catches AV/in-page errors in `[avx2_wide_start, avx2_wide_end)`
        // and `[avx2_start, avx2_end)` (for `< 256` tail-jump).
        unsafe { larp_read_in_place_avx2_wide(dst, src, len) }
    } else if mode == 2 {
        // SAFETY: VEH installed & CPU supports AVX2 (checked in `init_copy_mode`),
        // caller upholds `dst`/`len`, VEH catches AV/in-page errors in `[avx2_start, avx2_end)`.
        unsafe { larp_read_in_place_avx2(dst, src, len) }
    } else if let Some(rc) = unsafe { read_in_place_scalar_small(dst, src, len) } {
        rc
    } else {
        // SAFETY: fallback `rep movsb` protected by the same VEH handler.
        unsafe { larp_read_in_place(dst, src, len) }
    }
}

#[cfg(target_arch = "x86_64")]
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    /// `STATUS_GUARD_PAGE_VIOLATION`.
    const STATUS_GUARD_PAGE_VIOLATION: NTSTATUS = 0x8000_0001_u32 as NTSTATUS;
    /// Restores `PAGE_GUARD` on the page holding `at` (`26-mandy` `3ffa191a6`).
    /// Strictly lock-free and allocation-free: two kernel calls only.
    unsafe fn rearm_guard(at: usize) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualProtect, VirtualQuery,
        };
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.State != MEM_COMMIT || info.Protect & PAGE_GUARD != 0 {
            return;
        }
        let mut old = 0u32;
        unsafe { VirtualProtect(at as *const _, 1, info.Protect | PAGE_GUARD, &mut old) };
    }
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            let guard = code == STATUS_GUARD_PAGE_VIOLATION;
            if !guard && code != EXCEPTION_ACCESS_VIOLATION as NTSTATUS && code != EXCEPTION_IN_PAGE_ERROR as NTSTATUS {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            if rip == std::ptr::addr_of!(larp_read_in_place_at) as usize {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_guard) as u64;
                } else {
                    // Not expected (the source is known readable, the destination
                    // is ours): the kernel reads the range, as it would have.
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let wa512_start = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_start) as usize;
            let wa512_end = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_end) as usize;
            if rip >= wa512_start && rip < wa512_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let wc512_start = std::ptr::addr_of!(larp_read_in_place_avx512_wc_start) as usize;
            let wc512_end = std::ptr::addr_of!(larp_read_in_place_avx512_wc_end) as usize;
            if rip >= wc512_start && rip < wc512_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx512_wc_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx512_wc_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let wc2_start = std::ptr::addr_of!(larp_read_in_place_avx2_wc_start) as usize;
            let wc2_end = std::ptr::addr_of!(larp_read_in_place_avx2_wc_end) as usize;
            if rip >= wc2_start && rip < wc2_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_wc_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_wc_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let wide_aligned_start = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_start) as usize;
            let wide_aligned_end = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_end) as usize;
            if rip >= wide_aligned_start && rip < wide_aligned_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let avx_start = std::ptr::addr_of!(larp_read_in_place_avx2_start) as usize;
            let avx_end = std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize;
            if rip >= avx_start && rip < avx_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let diff_start = std::ptr::addr_of!(larp_diff_scan_avx2_start) as usize;
            let diff_end = std::ptr::addr_of!(larp_diff_scan_avx2_end) as usize;
            if rip >= diff_start && rip < diff_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_diff_scan_avx2_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_diff_scan_avx2_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let diff512_start = std::ptr::addr_of!(larp_diff_scan_avx512_start) as usize;
            let diff512_end = std::ptr::addr_of!(larp_diff_scan_avx512_end) as usize;
            if rip >= diff512_start && rip < diff512_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_diff_scan_avx512_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_diff_scan_avx512_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let wide_start = std::ptr::addr_of!(larp_read_in_place_avx2_wide_start) as usize;
            let wide_end = std::ptr::addr_of!(larp_read_in_place_avx2_wide_end) as usize;
            if rip >= wide_start && rip < wide_end {
                if guard {
                    if r.NumberParameters >= 2 {
                        rearm_guard(r.ExceptionInformation[1]);
                    }
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_wide_guard) as u64;
                } else {
                    context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_wide_fault) as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let loads = [
                (
                    larp_safe_load8 as *const () as usize,
                    std::ptr::addr_of!(larp_safe_load8_end) as usize,
                    std::ptr::addr_of!(larp_safe_load8_out) as u64,
                    std::ptr::addr_of!(larp_safe_load8_guard) as u64,
                ),
                (
                    larp_safe_load16 as *const () as usize,
                    std::ptr::addr_of!(larp_safe_load16_end) as usize,
                    std::ptr::addr_of!(larp_safe_load16_out) as u64,
                    std::ptr::addr_of!(larp_safe_load16_guard) as u64,
                ),
                (
                    larp_safe_load32 as *const () as usize,
                    std::ptr::addr_of!(larp_safe_load32_end) as usize,
                    std::ptr::addr_of!(larp_safe_load32_out) as u64,
                    std::ptr::addr_of!(larp_safe_load32_guard) as u64,
                ),
                (
                    larp_safe_load64 as *const () as usize,
                    std::ptr::addr_of!(larp_safe_load64_end) as usize,
                    std::ptr::addr_of!(larp_safe_load64_out) as u64,
                    std::ptr::addr_of!(larp_safe_load64_guard) as u64,
                ),
            ];
            for (start, end, out_rip, guard_rip) in loads {
                if rip >= start && rip < end {
                    if guard {
                        if r.NumberParameters >= 2 {
                            rearm_guard(r.ExceptionInformation[1]);
                        }
                        context.Rip = guard_rip;
                    } else {
                        context.Rip = out_rip;
                    }
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted inside our copy routines to that routine's failure return.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    #[cfg(feature = "diagnostics")]
    pub(crate) const NONE: u8 = 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 9;
}

/// Outside a step.
#[cfg(feature = "diagnostics")]
const NOT_STEP: u8 = u8::MAX;

#[cfg(feature = "diagnostics")]
thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// While it lives, reads of title memory on this thread are a copy or
/// fill step's ([`step`]). In release builds (`!diagnostics`), elided to a
/// zero-cost no-op (`02-larpcity #1260`).
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Step {
    fn drop(&mut self) {
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
#[inline(always)]
pub(crate) fn step() -> Step {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
#[inline(always)]
pub(crate) fn step_read(how: u8) {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = how;
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

/// Issues strictly-in-bounds non-temporal read prefetches for up to the first
/// 256 bytes of `[src, src + len)` to overlap L3/DRAM latency with lock,
/// Dekker, or dispatch work right before [`copy_known`] / [`read`]. On x86-64,
/// `prefetchnta` is architecturally non-faulting (no `#PF` on unmapped or guard
/// pages) and leaves L2/L3 unpolluted for single-pass streaming copies.
#[inline(always)]
pub(crate) fn prefetch_read_nta(src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if len != 0 {
        let p = src.cast::<i8>();
        // SAFETY: `prefetchnta` is a non-faulting architectural hint, `wrapping_add`
        // avoids `inbounds` provenance requirements on speculative/unmapped guest
        // pointers, and every offset stays strictly in `[0, len)`.
        unsafe {
            std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_NTA);
            if len > 64 {
                let last = len - 1;
                std::arch::x86_64::_mm_prefetch(p.wrapping_add(64), std::arch::x86_64::_MM_HINT_NTA);
                std::arch::x86_64::_mm_prefetch(p.wrapping_add(last.min(128)), std::arch::x86_64::_MM_HINT_NTA);
                std::arch::x86_64::_mm_prefetch(p.wrapping_add(last.min(192)), std::arch::x86_64::_MM_HINT_NTA);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (src, len);
}

/// Issues strictly-in-bounds temporal (`prefetcht0`) read prefetches for up to
/// the first 256 bytes of `[src, src + len)` so small reusable shared structures
/// stay warm in L1/L2/L3 instead of evicting straight to DRAM.
#[inline(always)]
pub(crate) fn prefetch_read_t0(src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if len != 0 {
        let p = src.cast::<i8>();
        // SAFETY: `prefetcht0` is a non-faulting architectural hint, `wrapping_add`
        // avoids `inbounds` provenance requirements on speculative/unmapped guest
        // pointers, and every offset stays strictly in `[0, len)`.
        unsafe {
            std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0);
            if len > 64 {
                let last = len - 1;
                std::arch::x86_64::_mm_prefetch(p.wrapping_add(64), std::arch::x86_64::_MM_HINT_T0);
                std::arch::x86_64::_mm_prefetch(p.wrapping_add(last.min(128)), std::arch::x86_64::_MM_HINT_T0);
                std::arch::x86_64::_mm_prefetch(p.wrapping_add(last.min(192)), std::arch::x86_64::_MM_HINT_T0);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (src, len);
}

/// Copies `len` bytes of title memory at `src` to `dst` with the routine's
/// one instruction and nothing asked first: for a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written): the caller then reads through the kernel or gives up. `dst`
/// is mapped writable memory of ours of `len` bytes.
/// How an in-place read without pre-checks completed (`26-mandy` `3ffa191a6`/`81d83c981`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InPlace {
    /// Every byte was copied.
    Done,
    /// A page faulted (unmapped, unreadable, or in-page error).
    Faulted,
    /// Hit a `PAGE_GUARD` page (re-armed in the VEH); caller must fail without
    /// touching the range via the kernel.
    Guard,
}

/// Copies `len` bytes of title memory at `src` to `dst` in place, distinguishing
/// a guard page ([`InPlace::Guard`]) from a regular fault ([`InPlace::Faulted`]).
#[inline(always)]
pub(crate) fn copy_in_place(src: *const u8, dst: *mut u8, len: usize) -> InPlace {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `read_in_place_raw` ensures VEH is installed once via `COPY_MODE`;
        // `dst` is the caller's mapped writable memory of `len` bytes.
        match unsafe { read_in_place_raw(dst, src, len) } {
            0 => InPlace::Done,
            2 => InPlace::Guard,
            _ => InPlace::Faulted,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        InPlace::Faulted
    }
}

#[inline(always)]
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    copy_in_place(src, dst, len) == InPlace::Done
}

/// Runtime ISA selection cache for [`diff_scan_avx2`]:
/// `0` = uninitialized, `1` = AVX2, `2` = AVX-512F, `3` = unsupported (< AVX2).
#[cfg(target_arch = "x86_64")]
static DIFF_SCAN_ISA: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn init_diff_scan_isa() -> u8 {
    let isa = if std::is_x86_feature_detected!("avx512f") {
        2
    } else if std::is_x86_feature_detected!("avx2") {
        1
    } else {
        3
    };
    if DIFF_SCAN_ISA
        .compare_exchange(
            0,
            isa,
            std::sync::atomic::Ordering::Release,
            std::sync::atomic::Ordering::Relaxed,
        )
        .is_ok()
    {
        let active = isa == 2;
        tracing::info!(
            diff_scan_avx512_active = active,
            "safecopy: diff_scan_avx512_active={active} (isa={})",
            match isa {
                2 => "avx512f",
                1 => "avx2",
                _ => "none",
            }
        );
    }
    isa
}

/// Scans `full_lines` 64-byte lines directly from `src` against `shadow` with
/// zero bounce copy, setting bit `i` in `out_dirty_bits` (must be pre-zeroed and
/// hold at least `full_lines.div_ceil(64)` words) whenever line `i` differs.
/// Runtime-dispatches AVX-512F (512 B/iter) when available, else AVX2 (256 B/iter).
/// Returns `InPlace::Guard` (re-armed) or `InPlace::Faulted` on any memory fault.
#[inline]
pub(crate) fn diff_scan_avx2(
    src: *const u8,
    shadow: *const u8,
    full_lines: usize,
    out_dirty_bits: &mut [u64],
) -> InPlace {
    #[cfg(target_arch = "x86_64")]
    {
        if full_lines == 0 {
            return InPlace::Done;
        }
        if out_dirty_bits.len() < full_lines.div_ceil(64) {
            return InPlace::Faulted;
        }
        let mut isa = DIFF_SCAN_ISA.load(std::sync::atomic::Ordering::Relaxed);
        if isa == 0 {
            isa = init_diff_scan_isa();
        }
        if isa == 3 {
            return InPlace::Faulted;
        }
        ensure_veh_installed();
        // SAFETY: VEH is installed; caller guarantees `shadow` covers `full_lines * 64` bytes
        // and `out_dirty_bits` covers `full_lines.div_ceil(64)` words. Faults/guards on `src`
        // redirect cleanly to `larp_diff_scan_avx{2,512}_{fault,guard}`.
        let rc = if isa == 2 {
            unsafe { larp_diff_scan_avx512(src, shadow, full_lines, out_dirty_bits.as_mut_ptr()) }
        } else {
            unsafe { larp_diff_scan_avx2(src, shadow, full_lines, out_dirty_bits.as_mut_ptr()) }
        };
        match rc {
            0 => InPlace::Done,
            2 => InPlace::Guard,
            _ => InPlace::Faulted,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, shadow, full_lines, out_dirty_bits);
        InPlace::Faulted
    }
}

/// Ensures the VEH handler is installed before invoking a guarded load.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn ensure_veh_installed() {
    if COPY_MODE.0.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        init_copy_mode();
    }
}

/// Reads 1 byte at `src` with a single VEH-guarded load (`46-ravana 36b8d888`).
/// Returns `None` on fault or `PAGE_GUARD` (re-arming `PAGE_GUARD`).
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn load_u8(src: usize) -> Option<u8> {
    #[cfg(target_arch = "x86_64")]
    {
        ensure_veh_installed();
        let mut value = 0u64;
        (unsafe { larp_safe_load8(src, &raw mut value) } == 1).then_some(value as u8)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = src;
        None
    }
}

/// Reads 2 little-endian bytes at `src` with a single VEH-guarded load.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn load_u16(src: usize) -> Option<u16> {
    #[cfg(target_arch = "x86_64")]
    {
        ensure_veh_installed();
        let mut value = 0u64;
        (unsafe { larp_safe_load16(src, &raw mut value) } == 1).then_some(value as u16)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = src;
        None
    }
}

/// Reads 4 little-endian bytes at `src` with a single VEH-guarded load.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn load_u32(src: usize) -> Option<u32> {
    #[cfg(target_arch = "x86_64")]
    {
        ensure_veh_installed();
        let mut value = 0u64;
        (unsafe { larp_safe_load32(src, &raw mut value) } == 1).then_some(value as u32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = src;
        None
    }
}

/// Reads 8 little-endian bytes at `src` with a single VEH-guarded load.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn load_u64(src: usize) -> Option<u64> {
    #[cfg(target_arch = "x86_64")]
    {
        ensure_veh_installed();
        let mut value = 0u64;
        (unsafe { larp_safe_load64(src, &raw mut value) } == 1).then_some(value)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = src;
        None
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// it did not (the source is not known readable, the runtime is changing
/// the range's mapping, or reads in place are off): the caller then reads
/// through the kernel. `dst` is mapped writable memory of ours of `len`
/// bytes.
///
/// A source that views the runtime mapped show whole is read in place,
/// whoever reads it. The guards' rule
/// ([`crate::watch::read_only_why`]) knows readable only what they made
/// read-only themselves; memory nothing guards would go to the kernel. A
/// view the runtime mapped and told of (`crate::titleviews::title_memory_view`) is
/// committed (`xmem` commits a reserved section's pages before it tells;
/// under Wine the section is committed whole) and read-write, or read-only
/// by the guards' hand; it stays so until the runtime changes the mapping,
/// which it does only under [`crate::watch::title_memory_remapping`] and
/// after taking the view out of the table
/// ([`crate::watch::title_memory_remapped`]). The read holds
/// [`crate::watch::title_memory_reading_now`] across the question and the
/// copy, so a view found there stays mapped until the bytes are read.
///
/// What it assumes, as the guards do: the title changes view memory's
/// mapping and protection only through the runtime. If not, the copy
/// faults, the vectored handler sends it to the failure return, and the
/// kernel reads the range (counted as "the copy faulted").
/// Architectural store fence flushing prior non-temporal (`vmovntdq`) and
/// write-combining stores on this core before GPU submission.
#[inline(always)]
pub(crate) fn wc_sfence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: architectural WC/NT store fence.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_impl::<false>(src, dst, len)
}

/// Copies `len` bytes of title memory at `src` into write-combining GPU upload
/// memory at `dst` using non-temporal streaming stores (`vmovntdq`) when enabled
/// (`LARP_SAFECOPY_WC!=0`), WITHOUT emitting a trailing `_mm_sfence()` so
/// multi-span callers can issue one fence after all spans.
#[inline(always)]
pub(crate) fn read_to_wc_nofence(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_impl::<true>(src, dst, len)
}

/// Copies `len` bytes of title memory at `src` into write-combining GPU upload
/// memory at `dst` using non-temporal streaming stores (`vmovntdq`) when enabled
/// (`LARP_SAFECOPY_WC!=0`), issuing one trailing `_mm_sfence()` on success.
#[cfg(test)]
#[inline(always)]
pub(crate) fn read_to_wc(src: *const u8, dst: *mut u8, len: usize) -> bool {
    let ok = read_impl::<true>(src, dst, len);
    if ok && len != 0 {
        wc_sfence();
    }
    ok
}

#[inline(always)]
fn read_impl<const WC: bool>(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // VEH installation is handled once on the first raw copy call via `COPY_MODE`/`WC_MODE`.
        // A heap the title committed at its reservation holds no thread stack,
        // `PAGE_GUARD` page, runtime view, or uncommitted page: sub-64B reads
        // take Wave 4's branchless AVX2 path (`crate::w4::copy_sub64_avx2`) when
        // enabled, avoiding `rep movsb` startup latency.
        if crate::regions::in_committed_heap(src as usize, len) {
            if len < 64 && crate::w4::guest_read_fast() {
                crate::w4::guest_read(len, true);
                let done = crate::vmcalls::timed(
                    || {
                        // SAFETY: `dst` is the caller's mapped writable buffer of `len` bytes;
                        // `src` lies in a committed title heap (`in_committed_heap`).
                        unsafe { crate::w4::copy_sub64_avx2(dst, src, len) };
                        true
                    },
                    |_| crate::vmcalls::Vm::ReadInPlace,
                );
                step_read(how::HEAPS);
                return done;
            }
            crate::w4::guest_read(len, false);
            // SAFETY: `dst` is the caller's mapped writable memory of `len`
            // bytes; `src` lies in a committed title heap.
            let done = crate::vmcalls::timed(
                || unsafe {
                    if WC {
                        read_to_wc_raw(dst, src, len)
                    } else {
                        read_in_place_raw(dst, src, len)
                    }
                } == 0,
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        // The layer's own streaming pager arena (`crate::pager`): may hold
        // uncommitted/decommitted pages, so always copy via VEH-protected
        // raw copy (-> 1 on fault).
        if crate::pager::in_arena(src as usize, len) {
            crate::w4::guest_read(len, false);
            // SAFETY: `dst` is the caller's mapped writable memory of `len`
            // bytes; any decommitted page in the pager arena faults cleanly to return 1.
            let done = crate::vmcalls::timed(
                || unsafe {
                    if WC {
                        read_to_wc_raw(dst, src, len)
                    } else {
                        read_in_place_raw(dst, src, len)
                    }
                } == 0,
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        // While the runtime cannot change what the range shows; if it is
        // changing it now, the kernel reads it (and waits for it there).
        let Some(_held) = crate::watch::title_memory_reading_now(src as usize, len) else {
            not_in_place(2, len);
            step_read(how::CHANGING);
            return false;
        };
        // A source that views the runtime mapped show whole, asked while
        // the mapping holds still: a step's or any other reader's.
        let shown = crate::titleviews::shown(src as usize, len);
        let taken = if shown {
            how::VIEWS
        } else {
            // Known readable, asked while the mapping holds still.
            let why = crate::watch::read_only_why(src as usize, len);
            if why != 0 {
                not_in_place(2 + usize::from(why), len);
                step_read(how::NOT_SHOWN);
                return false;
            }
            how::GUARDS
        };
        if len < 64 && crate::w4::guest_read_fast() {
            crate::w4::guest_read(len, true);
            let done = crate::vmcalls::timed(
                || {
                    // SAFETY: `dst` is the caller's mapped writable memory of `len`
                    // bytes; the source's pages are committed and read-only by our
                    // hand, or shown by views the runtime mapped committed, and stay
                    // committed while `_held` is held.
                    unsafe { crate::w4::copy_sub64_avx2(dst, src, len) };
                    true
                },
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(taken);
            return done;
        }
        crate::w4::guest_read(len, false);
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source's pages are committed and read-only by our
        // hand, or shown by views the runtime mapped committed, and stay
        // committed while `_held` is held.
        let done = crate::vmcalls::timed(
            || unsafe {
                if WC {
                    read_to_wc_raw(dst, src, len)
                } else {
                    read_in_place_raw(dst, src, len)
                }
            } == 0,
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn avx2_copy_matches_all_sizes_alignments_and_recovers_from_faults() {
        install();
        let src: Vec<u8> = (0..70_000).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        let mut dst = vec![0xAAu8; 70_000];

        // Test every small/medium size 0..=300 and key large/page-boundary sizes across unaligned offsets.
        let mut sizes: Vec<usize> = (0..=300).collect();
        sizes.extend([
            319, 320, 321, 383, 384, 511, 512, 513, 1023, 1024, 2047, 2048, 2049, 2303, 2304, 2305, 2367, 2368, 2369,
            2559, 2560, 2561, 4095, 4096, 4097, 16383, 16384, 16385, 16640, 32768, 65536,
        ]);
        let mut fns: Vec<(&str, unsafe extern "C" fn(*mut u8, *const u8, usize) -> u32)> =
            vec![("rep_movsb", larp_read_in_place)];
        if std::is_x86_feature_detected!("avx2") {
            fns.push(("avx2", larp_read_in_place_avx2));
            fns.push(("avx2_wide", larp_read_in_place_avx2_wide));
            fns.push(("avx2_wide_aligned", larp_read_in_place_avx2_wide_aligned));
        }
        for &len in &sizes {
            for &dst_off in &[0usize, 1, 7, 15, 16, 31, 32, 63] {
                let src_off = (dst_off * 3 + 5) & 63;
                for &(name, copy_fn) in &fns {
                    dst[dst_off..dst_off + len + 2].fill(0x55);
                    let rc = unsafe { copy_fn(dst.as_mut_ptr().add(dst_off), src.as_ptr().add(src_off), len) };
                    assert_eq!(rc, 0, "fn={name} len={len} dst_off={dst_off}");
                    assert_eq!(
                        &dst[dst_off..dst_off + len],
                        &src[src_off..src_off + len],
                        "mismatch fn={name} len={len} dst_off={dst_off}"
                    );
                    // Ensure zero overrun past `len`.
                    assert_eq!(dst[dst_off + len], 0x55, "overrun fn={name} len={len} dst_off={dst_off}");
                }
            }
        }
        // Exercise the dispatch wrapper (`read_in_place_raw`) across key lengths including `Relaxed` fast path.
        for &len in &[0usize, 1, 15, 31, 32, 63, 64, 512, 2048, 2304, 4096, 65536] {
            dst[3..3 + len + 1].fill(0x33);
            let rc = unsafe { read_in_place_raw(dst.as_mut_ptr().add(3), src.as_ptr().add(5), len) };
            assert_eq!(rc, 0, "raw len={len}");
            assert_eq!(&dst[3..3 + len], &src[5..5 + len], "raw mismatch len={len}");
            assert_eq!(dst[3 + len], 0x33, "raw overrun len={len}");
        }

        // Verify VEH fault recovery on a reserved (uncommitted) page AND exact end-of-page boundary
        // (adjacent uncommitted page immediately after committed buffer, covering prefetch boundary).
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        unsafe {
            let guard = VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE, PAGE_NOACCESS) as *const u8;
            assert!(!guard.is_null());
            for &len in &[1usize, 3, 7, 15, 31, 32, 63, 64, 127, 128, 256, 2048, 2304, 4096] {
                assert_eq!(read_in_place_raw(dst.as_mut_ptr(), guard, len), 1, "expected fault for len={len}");
            }
            VirtualFree(guard as *mut _, 0, MEM_RELEASE);

            // 8 KiB reserved: first 4 KiB committed, second 4 KiB uncommitted (`PAGE_NOACCESS`).
            let region = VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let page0 = VirtualAlloc(region as *const _, 4096, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(page0, region);
            let committed = std::slice::from_raw_parts_mut(page0, 4096);
            for (i, b) in committed.iter_mut().enumerate() {
                *b = ((i * 73 + 29) & 0xFF) as u8;
            }
            for &len in &[0usize, 1, 15, 31, 32, 63, 64, 256, 512, 2048, 2303, 2304, 2305, 2368, 4095, 4096] {
                let start = 4096 - len;
                for &dst_off in &[0usize, 1, 31, 63] {
                    dst[dst_off..dst_off + len + 1].fill(0x77);
                    let rc = read_in_place_raw(dst.as_mut_ptr().add(dst_off), page0.add(start), len);
                    assert_eq!(rc, 0, "tail boundary len={len} dst_off={dst_off}");
                    assert_eq!(&dst[dst_off..dst_off + len], &committed[start..4096]);
                    assert_eq!(dst[dst_off + len], 0x77);
                }
                if len > 0 {
                    // Crossing 1 byte into the uncommitted guard page must cleanly return 1.
                    let rc = read_in_place_raw(dst.as_mut_ptr(), page0.add(start), len + 1);
                    assert_eq!(rc, 1, "expected guard fault len={}", len + 1);
                }
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn copy_variants_cover_all_alignments_sizes_and_veh_ranges() {
        install();
        assert_eq!(std::mem::align_of::<AlignedCopyMode>(), 64);
        assert_eq!(std::ptr::addr_of!(COPY_MODE) as usize & 63, 0);

        // Verify VEH fault-handler IP ranges are strictly ordered and non-overlapping.
        let rep_at = std::ptr::addr_of!(larp_read_in_place_at) as usize;
        let rep_fault = std::ptr::addr_of!(larp_read_in_place_fault) as usize;
        let avx_start = std::ptr::addr_of!(larp_read_in_place_avx2_start) as usize;
        let avx_end = std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize;
        let avx_fault = std::ptr::addr_of!(larp_read_in_place_avx2_fault) as usize;
        let wide_start = std::ptr::addr_of!(larp_read_in_place_avx2_wide_start) as usize;
        let wide_end = std::ptr::addr_of!(larp_read_in_place_avx2_wide_end) as usize;
        let wide_fault = std::ptr::addr_of!(larp_read_in_place_avx2_wide_fault) as usize;
        let wa_start = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_start) as usize;
        let wa_end = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_end) as usize;
        let wa_fault = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_fault) as usize;
        assert!(rep_at < rep_fault);
        assert!(avx_start < avx_end && avx_end <= avx_fault);
        assert!(wide_start < wide_end && wide_end <= wide_fault);
        assert!(wa_start < wa_end && wa_end <= wa_fault);
        assert!(avx_end <= wide_start || wide_end <= avx_start);
        assert!(avx_end <= wa_start || wa_end <= avx_start);
        assert!(wide_end <= wa_start || wa_end <= wide_start);
        assert!(rep_at < avx_start || rep_at >= avx_end);
        assert!(rep_at < wide_start || rep_at >= wide_end);
        assert!(rep_at < wa_start || rep_at >= wa_end);
        let rep_guard = std::ptr::addr_of!(larp_read_in_place_guard) as usize;
        let avx_guard = std::ptr::addr_of!(larp_read_in_place_avx2_guard) as usize;
        let wide_guard = std::ptr::addr_of!(larp_read_in_place_avx2_wide_guard) as usize;
        let wa_guard = std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_guard) as usize;
        let diff_start = std::ptr::addr_of!(larp_diff_scan_avx2_start) as usize;
        let diff_end = std::ptr::addr_of!(larp_diff_scan_avx2_end) as usize;
        let diff_fault = std::ptr::addr_of!(larp_diff_scan_avx2_fault) as usize;
        let diff_guard = std::ptr::addr_of!(larp_diff_scan_avx2_guard) as usize;
        assert!(diff_start < diff_end && diff_end <= diff_fault && diff_fault < diff_guard);
        assert!(diff_end <= avx_start || avx_end <= diff_start);
        assert!(diff_end <= wide_start || wide_end <= diff_start);
        assert!(diff_end <= wa_start || wa_end <= diff_start);
        assert!(rep_at < diff_start || rep_at >= diff_end);
        let diff512_start = std::ptr::addr_of!(larp_diff_scan_avx512_start) as usize;
        let diff512_end = std::ptr::addr_of!(larp_diff_scan_avx512_end) as usize;
        let diff512_fault = std::ptr::addr_of!(larp_diff_scan_avx512_fault) as usize;
        let diff512_guard = std::ptr::addr_of!(larp_diff_scan_avx512_guard) as usize;
        assert!(diff512_start < diff512_end && diff512_end <= diff512_fault && diff512_fault < diff512_guard);
        assert!(diff512_end <= diff_start || diff_end <= diff512_start);
        assert!(diff512_end <= avx_start || avx_end <= diff512_start);
        assert!(diff512_end <= wide_start || wide_end <= diff512_start);
        assert!(diff512_end <= wa_start || wa_end <= diff512_start);
        assert!(rep_at < diff512_start || rep_at >= diff512_end);
        let wa512_start = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_start) as usize;
        let wa512_end = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_end) as usize;
        let wa512_fault = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_fault) as usize;
        let wa512_guard = std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_guard) as usize;
        assert!(wa512_start < wa512_end && wa512_end <= wa512_fault && wa512_fault < wa512_guard);
        assert!(wa512_end <= avx_start || avx_end <= wa512_start);
        assert!(wa512_end <= wide_start || wide_end <= wa512_start);
        assert!(wa512_end <= wa_start || wa_end <= wa512_start);
        assert!(wa512_end <= diff_start || diff_end <= wa512_start);
        assert!(wa512_end <= diff512_start || diff512_end <= wa512_start);
        assert!(rep_at < wa512_start || rep_at >= wa512_end);
        assert!(rep_fault < rep_guard);
        assert!(avx_fault < avx_guard);
        assert!(wide_fault < wide_guard);
        assert!(wa_fault < wa_guard);

        let mut fns: Vec<(&str, unsafe extern "C" fn(*mut u8, *const u8, usize) -> u32)> =
            vec![("rep_movsb", larp_read_in_place)];
        if std::is_x86_feature_detected!("avx2") {
            fns.push(("avx2", larp_read_in_place_avx2));
            fns.push(("avx2_wide", larp_read_in_place_avx2_wide));
            fns.push(("avx2_wide_aligned", larp_read_in_place_avx2_wide_aligned));
        }
        if std::is_x86_feature_detected!("avx512f") {
            fns.push(("avx512_wide_aligned", larp_read_in_place_avx512_wide_aligned));
        }

        let src: Vec<u8> = (0..10_000).map(|i| ((i * 173 + 41) & 0xFF) as u8).collect();
        let mut dst = vec![0xA5u8; 10_000];
        // Leave 64 bytes of leading guard space so we can always check `dst[base + dst_off - 1]`.
        let base = 64usize;

        // Every `dst_off` in `0..64` against key boundary sizes (including warmup 384/512/768/1024,
        // 1024B-ahead prefetch loop 1280/1344/1536, and former 2304 thresholds).
        let mut boundary_sizes: Vec<usize> = (0..=512).collect();
        boundary_sizes.extend([
            767, 768, 769, 831, 832, 1023, 1024, 1025, 1279, 1280, 1281, 1343, 1344, 1535, 1536, 1537, 2303, 2304,
            2305, 4095, 4096, 4097, 8192,
        ]);
        for &len in &boundary_sizes {
            for dst_off in 0..64usize {
                let src_off = (dst_off.wrapping_mul(5) + 11) & 63;
                let d0 = base + dst_off;
                for &(name, copy_fn) in &fns {
                    dst[d0 - 1..d0 + len + 1].fill(0x5A);
                    let rc = unsafe { copy_fn(dst.as_mut_ptr().add(d0), src.as_ptr().add(src_off), len) };
                    assert_eq!(rc, 0, "fn={name} len={len} dst_off={dst_off}");
                    assert_eq!(dst[d0 - 1], 0x5A, "underrun fn={name} len={len} dst_off={dst_off}");
                    assert_eq!(dst[d0 + len], 0x5A, "overrun fn={name} len={len} dst_off={dst_off}");
                    assert_eq!(
                        &dst[d0..d0 + len],
                        &src[src_off..src_off + len],
                        "mismatch fn={name} len={len} dst_off={dst_off}"
                    );
                }
            }
        }

        // Full `64 x 64` `(dst_off, src_off)` matrix on representative sizes covering head/tail/loop paths.
        for &len in &[
            0usize, 1, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 319, 383, 384, 512, 768, 1023, 1024, 1279,
            1280, 1343, 1536,
        ] {
            for dst_off in 0..64usize {
                let d0 = base + dst_off;
                for src_off in 0..64usize {
                    for &(name, copy_fn) in &fns {
                        dst[d0 - 1] = 0xC3;
                        dst[d0 + len] = 0x3C;
                        let rc = unsafe { copy_fn(dst.as_mut_ptr().add(d0), src.as_ptr().add(src_off), len) };
                        assert_eq!(rc, 0, "fn={name} len={len} dst={dst_off} src={src_off}");
                        assert_eq!(dst[d0 - 1], 0xC3);
                        assert_eq!(dst[d0 + len], 0x3C);
                        assert_eq!(&dst[d0..d0 + len], &src[src_off..src_off + len]);
                    }
                }
            }
        }

        // Every size `0..=8192` with rotating `(dst_off, src_off)` covering all `0..64`.
        for len in 0..=8192usize {
            let dst_off = len & 63;
            let src_off = (len * 7 + 3) & 63;
            let d0 = base + dst_off;
            for &(name, copy_fn) in &fns {
                dst[d0 - 1] = 0x69;
                dst[d0 + len] = 0x96;
                let rc = unsafe { copy_fn(dst.as_mut_ptr().add(d0), src.as_ptr().add(src_off), len) };
                assert_eq!(rc, 0, "fn={name} len={len}");
                assert_eq!(dst[d0 - 1], 0x69);
                assert_eq!(dst[d0 + len], 0x96);
                assert_eq!(&dst[d0..d0 + len], &src[src_off..src_off + len]);
            }
        }

        // Direct per-variant VEH fault recovery on guard page and 1 byte past committed page.
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        unsafe {
            let region = VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let page0 = VirtualAlloc(region as *const _, 4096, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(page0, region);
            let committed = std::slice::from_raw_parts_mut(page0, 4096);
            for (i, b) in committed.iter_mut().enumerate() {
                *b = ((i * 59 + 13) & 0xFF) as u8;
            }
            let guard = page0.add(4096);
            let fault_sizes = [
                1usize, 3, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 255, 256, 383, 384, 511, 512, 767, 768, 769, 1023,
                1024, 1025, 1279, 1280, 1281, 1343, 1344, 1536, 2048, 2304, 4095, 4096,
            ];
            prefetch_read_nta(std::ptr::null(), 0);
            prefetch_read_nta(guard, 4096);
            prefetch_read_t0(std::ptr::null(), 0);
            prefetch_read_t0(guard, 4096);
            for &len in &[0usize, 1, 64, 65, 128, 192, 193, 256, 1280, 4096] {
                prefetch_read_nta(page0.add(4096 - len), len);
                prefetch_read_t0(page0.add(4096 - len), len);
            }
            for &(name, copy_fn) in &fns {
                for &len in &fault_sizes {
                    for &dst_off in &[0usize, 1, 2, 4, 8, 16, 32, 63] {
                        assert_eq!(
                            copy_fn(dst.as_mut_ptr().add(base + dst_off), guard, len),
                            1,
                            "guard fault fn={name} len={len} dst_off={dst_off}"
                        );
                    }
                    let start = 4096 - len;
                    for &dst_off in &[0usize, 1, 16, 31, 32, 33, 63] {
                        let d0 = base + dst_off;
                        dst[d0 - 1] = 0xE1;
                        dst[d0 + len] = 0x1E;
                        assert_eq!(
                            copy_fn(dst.as_mut_ptr().add(d0), page0.add(start), len),
                            0,
                            "exact tail fn={name} len={len} dst_off={dst_off}"
                        );
                        assert_eq!(dst[d0 - 1], 0xE1);
                        assert_eq!(dst[d0 + len], 0x1E);
                        assert_eq!(&dst[d0..d0 + len], &committed[start..4096]);
                    }
                    for &dst_off in &[0usize, 1, 31, 32, 63] {
                        assert_eq!(
                            copy_fn(dst.as_mut_ptr().add(base + dst_off), page0.add(start), len + 1),
                            1,
                            "cross-page fault fn={name} len={} dst_off={dst_off}",
                            len + 1
                        );
                    }
                }
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn wide_aligned_edge_and_streaming_lengths_match_bit_exact() {
        install();
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let edge_sizes = [
            0usize, 1, 63, 64, 255, 256, 1280, 4096, 16383, 16384, 16385, 16411, 16667, 17664, 17920, 65536,
        ];
        let src_offsets = [0usize, 1, 3, 4, 5, 8, 12, 16, 20, 24, 28, 32, 48, 63];
        let dst_offsets = [0usize, 1, 16, 32, 63];
        let src: Vec<u8> = (0..65_700).map(|i| ((i * 197 + 31) & 0xFF) as u8).collect();
        let mut dst = vec![0xD2u8; 65_700];
        let base = 64usize;
        for &len in &edge_sizes {
            for &dst_off in &dst_offsets {
                let d0 = base + dst_off;
                for &src_off in &src_offsets {
                    dst[d0 - 1] = 0xE7;
                    dst[d0 + len] = 0x7E;
                    let rc = unsafe {
                        larp_read_in_place_avx2_wide_aligned(
                            dst.as_mut_ptr().add(d0),
                            src.as_ptr().add(src_off),
                            len,
                        )
                    };
                    assert_eq!(rc, 0, "wide_aligned len={len} dst={dst_off} src={src_off}");
                    assert_eq!(dst[d0 - 1], 0xE7);
                    assert_eq!(dst[d0 + len], 0x7E);
                    assert_eq!(&dst[d0..d0 + len], &src[src_off..src_off + len]);
                }
            }
        }
        // Exact committed-page tail boundary for `>= 16384` `prefetchnta` paths
        // (`400:`, `5044:`, `5084:`, `5124:`, `5164:`, `5204:`, `5244:`, `5284:`, `740:`).
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        unsafe {
            let committed_bytes = 65_536usize;
            let region = VirtualAlloc(std::ptr::null(), committed_bytes + 4096, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let pages = VirtualAlloc(region as *const _, committed_bytes, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(pages, region);
            let slice = std::slice::from_raw_parts_mut(pages, committed_bytes);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i * 89 + 7) & 0xFF) as u8;
            }
            for &len in &[16384usize, 16416, 16667, 17920, 65536] {
                let start = committed_bytes - len;
                for &shift in &[0usize, 1, 4, 8, 12, 16, 20, 24, 28] {
                    let s = start + shift;
                    let l = len - shift;
                    dst[base - 1] = 0xB4;
                    dst[base + l] = 0x4B;
                    assert_eq!(
                        larp_read_in_place_avx2_wide_aligned(dst.as_mut_ptr().add(base), pages.add(s), l),
                        0,
                        "page-tail len={len} shift={shift}"
                    );
                    assert_eq!(dst[base - 1], 0xB4);
                    assert_eq!(dst[base + l], 0x4B);
                    assert_eq!(&dst[base..base + l], &slice[s..committed_bytes]);
                    // Crossing 1 byte past the committed page must cleanly fault on every `>= 16384` path.
                    assert_eq!(
                        larp_read_in_place_avx2_wide_aligned(dst.as_mut_ptr().add(base), pages.add(s), l + 1),
                        1,
                        "page-tail fault len={len} shift={shift}"
                    );
                }
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);

            // Also cover the `>= 524_288` (`450:/451:`) zero-prefetch unrolled loop and its
            // exact 256-byte tail boundary against a trailing guard page.
            let big_committed = 1_048_576usize;
            let big_region = VirtualAlloc(std::ptr::null(), big_committed + 4096, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!big_region.is_null());
            let big_pages = VirtualAlloc(big_region as *const _, big_committed, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(big_pages, big_region);
            let big_slice = std::slice::from_raw_parts_mut(big_pages, big_committed);
            for (i, b) in big_slice.iter_mut().enumerate() {
                *b = ((i * 131 + 17) & 0xFF) as u8;
            }
            let mut big_dst = vec![0x5Au8; big_committed + 128];
            for &len in &[524_287usize, 524_288, 524_289, 524_543, 524_544, 1_048_576] {
                let start = big_committed - len;
                for &shift in &[0usize, 1, 16, 31] {
                    let s = start + shift;
                    let l = len - shift;
                    big_dst[base - 1] = 0xC3;
                    big_dst[base + l] = 0x3C;
                    assert_eq!(
                        larp_read_in_place_avx2_wide_aligned(big_dst.as_mut_ptr().add(base), big_pages.add(s), l),
                        0,
                        "big page-tail len={len} shift={shift}"
                    );
                    assert_eq!(big_dst[base - 1], 0xC3);
                    assert_eq!(big_dst[base + l], 0x3C);
                    assert_eq!(&big_dst[base..base + l], &big_slice[s..big_committed]);
                    assert_eq!(
                        larp_read_in_place_avx2_wide_aligned(big_dst.as_mut_ptr().add(base), big_pages.add(s), l + 1),
                        1,
                        "big page-tail fault len={len} shift={shift}"
                    );
                }
            }
            VirtualFree(big_region as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn guard_page_fails_as_guard_and_keeps_page_guard_armed() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        const CHILD: &str = "LARP_SAFECOPY_GUARD_CHILD";
        const TEST: &str = "safecopy::tests::guard_page_fails_as_guard_and_keeps_page_guard_armed";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("test exe"))
                .args(["--exact", TEST, "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("child process");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "guard child failed: {:?}\n{stdout}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        install();
        let prot_of = |at: usize| -> u32 {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            assert_ne!(got, 0);
            info.Protect
        };
        let mut fns: Vec<(&str, unsafe extern "C" fn(*mut u8, *const u8, usize) -> u32, usize)> =
            vec![("rep_movsb", larp_read_in_place, 16)];
        if std::is_x86_feature_detected!("avx2") {
            fns.push(("avx2", larp_read_in_place_avx2, 96));
            fns.push(("avx2_wide", larp_read_in_place_avx2_wide, 512));
            fns.push(("avx2_wide_aligned", larp_read_in_place_avx2_wide_aligned, 512));
        }
        unsafe {
            let alloc_addr = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(alloc_addr, 0);
            (alloc_addr as *mut u8).write_bytes(0x7A, 0x2000);
            let guard = alloc_addr + 0x1000;
            let mut old = 0u32;
            assert_ne!(VirtualProtect(guard as *const _, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            let mut dst = vec![0u8; 1024];
            for &(name, f, len) in &fns {
                assert_eq!(f(dst.as_mut_ptr(), (guard - len / 2) as *const u8, len), 2, "{name} straddle");
                assert_ne!(prot_of(guard) & PAGE_GUARD, 0, "{name} must keep PAGE_GUARD");
                assert_eq!(f(dst.as_mut_ptr(), guard as *const u8, len), 2, "{name} direct");
                assert_ne!(prot_of(guard) & PAGE_GUARD, 0, "{name} direct must keep PAGE_GUARD");
            }
            assert_eq!(copy_in_place((guard - 8) as *const u8, dst.as_mut_ptr(), 16), InPlace::Guard);
            assert_ne!(prot_of(guard) & PAGE_GUARD, 0);
            assert!(!copy_known(guard as *const u8, dst.as_mut_ptr(), 4));
            assert_ne!(prot_of(guard) & PAGE_GUARD, 0);
            VirtualFree(alloc_addr as *mut _, 0, MEM_RELEASE);

            let noacc = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(noacc, 0);
            assert_ne!(VirtualProtect((noacc + 0x1000) as *const _, 0x1000, PAGE_NOACCESS, &mut old), 0);
            assert_eq!(copy_in_place((noacc + 0x1000) as *const u8, dst.as_mut_ptr(), 4), InPlace::Faulted);
            VirtualFree(noacc as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn diff_scan_avx2_matches_and_guards_faults() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        install();
        let has_avx512f = std::is_x86_feature_detected!("avx512f");
        let mut fns: Vec<(&str, unsafe extern "C" fn(*const u8, *const u8, usize, *mut u64) -> u32)> =
            vec![("avx2", larp_diff_scan_avx2)];
        if has_avx512f {
            fns.push(("avx512f", larp_diff_scan_avx512));
        }

        // Test unaligned src (+7) and shadow (+3) across 4/8/64-line block edges and remainders.
        let line_counts = [
            0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 63, 64, 65, 71, 72, 127, 128, 129, 255, 256, 259, 513,
        ];
        let dirty_indices = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 31, 32, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
            71, 127, 128, 199, 255, 258, 512,
        ];
        for lines in line_counts {
            let bytes = lines * 64 + 16;
            let mut src = vec![0x33u8; bytes];
            let shadow = vec![0x33u8; bytes];
            let mut expect = vec![0u64; lines.div_ceil(64)];
            let mut avx2_bits = vec![0u64; lines.div_ceil(64)];
            // 1. All clean.
            for &(name, f) in &fns {
                let mut got = vec![0u64; lines.div_ceil(64)];
                assert_eq!(
                    unsafe { f(src.as_ptr().add(7), shadow.as_ptr().add(3), lines, got.as_mut_ptr()) },
                    0,
                    "{name} clean lines={lines}"
                );
                assert_eq!(got, expect, "{name} clean mismatch lines={lines}");
            }
            // 2. Sparse dirty across every bit position in `0..63` and word boundaries.
            for &idx in &dirty_indices {
                if idx < lines {
                    src[7 + idx * 64 + (idx % 64)] ^= 0xA5;
                    expect[idx / 64] |= 1u64 << (idx % 64);
                }
            }
            for &(name, f) in &fns {
                let mut got = vec![0u64; lines.div_ceil(64)];
                assert_eq!(
                    unsafe { f(src.as_ptr().add(7), shadow.as_ptr().add(3), lines, got.as_mut_ptr()) },
                    0,
                    "{name} sparse lines={lines}"
                );
                assert_eq!(got, expect, "{name} sparse mismatch lines={lines}");
                if name == "avx2" {
                    avx2_bits.copy_from_slice(&got);
                } else {
                    assert_eq!(got, avx2_bits, "avx512f vs avx2 sparse mismatch lines={lines}");
                }
            }
            let mut wrap_got = vec![0u64; lines.div_ceil(64)];
            assert_eq!(
                diff_scan_avx2(unsafe { src.as_ptr().add(7) }, unsafe { shadow.as_ptr().add(3) }, lines, &mut wrap_got),
                InPlace::Done,
                "wrapper sparse lines={lines}"
            );
            assert_eq!(wrap_got, expect, "wrapper sparse mismatch lines={lines}");
            // 3. All dirty (checks full 0xFFFF_FFFF_FFFF_FFFF words and masked tail words).
            let mut all_src = vec![0xCCu8; bytes];
            let mut all_expect = vec![0u64; lines.div_ceil(64)];
            for idx in 0..lines {
                all_src[7 + idx * 64 + (idx & 63)] ^= 0x01;
                all_expect[idx / 64] |= 1u64 << (idx % 64);
            }
            for &(name, f) in &fns {
                let mut got = vec![0u64; lines.div_ceil(64)];
                assert_eq!(
                    unsafe { f(all_src.as_ptr().add(7), shadow.as_ptr().add(3), lines, got.as_mut_ptr()) },
                    0,
                    "{name} all-dirty lines={lines}"
                );
                assert_eq!(got, all_expect, "{name} all-dirty mismatch lines={lines}");
            }
        }
        // Short output slice must fail cleanly without touching memory.
        let tiny_src = vec![0x11u8; 64];
        let tiny_sh = vec![0x11u8; 64];
        let mut empty_bits: [u64; 0] = [];
        assert_eq!(
            diff_scan_avx2(tiny_src.as_ptr(), tiny_sh.as_ptr(), 1, &mut empty_bits),
            InPlace::Faulted
        );

        unsafe {
            let prot_of = |addr: usize| {
                let mut mbi = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
                assert_ne!(VirtualQuery(addr as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()), 0);
                mbi.Protect
            };
            let shadow = vec![0x55u8; 0x2000];
            for &(name, f) in &fns {
                // Full 64-line block boundary fault, mid-512B-block fault (`zmm18` `[rcx+384]`),
                // and tail-loop fault (`< 64` lines).
                for (start_off, lines) in [(0usize, 128usize), (0xE80usize, 64usize), (0xFC0usize, 4usize)] {
                    let buf_addr = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
                    assert_ne!(buf_addr, 0);
                    (buf_addr as *mut u8).write_bytes(0x55, 0x2000);
                    let guard = buf_addr + 0x1000;
                    let mut old = 0u32;
                    assert_ne!(VirtualProtect(guard as *const _, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
                    let mut bits = vec![0u64; lines.div_ceil(64)];
                    assert_eq!(
                        f((buf_addr + start_off) as *const u8, shadow.as_ptr(), lines, bits.as_mut_ptr()),
                        2,
                        "{name} guard start_off={start_off:#x} lines={lines}"
                    );
                    assert_ne!(prot_of(guard) & PAGE_GUARD, 0, "{name} must keep PAGE_GUARD");
                    VirtualFree(buf_addr as *mut _, 0, MEM_RELEASE);

                    let noacc = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
                    assert_ne!(noacc, 0);
                    assert_ne!(VirtualProtect((noacc + 0x1000) as *const _, 0x1000, PAGE_NOACCESS, &mut old), 0);
                    bits.fill(0);
                    assert_eq!(
                        f((noacc + start_off) as *const u8, shadow.as_ptr(), lines, bits.as_mut_ptr()),
                        1,
                        "{name} noaccess start_off={start_off:#x} lines={lines}"
                    );
                    VirtualFree(noacc as *mut _, 0, MEM_RELEASE);
                }
            }
            let buf_addr = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(buf_addr, 0);
            (buf_addr as *mut u8).write_bytes(0x55, 0x2000);
            let guard = buf_addr + 0x1000;
            let mut old = 0u32;
            assert_ne!(VirtualProtect(guard as *const _, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            let mut bits = vec![0u64; 2];
            assert_eq!(diff_scan_avx2(buf_addr as *const u8, shadow.as_ptr(), 128, &mut bits), InPlace::Guard);
            assert_ne!(prot_of(guard) & PAGE_GUARD, 0, "diff_scan_avx2 wrapper must keep PAGE_GUARD");
            VirtualFree(buf_addr as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn diff_scan_avx512_aligned_and_unaligned_parity() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        install();
        #[repr(align(64))]
        struct A64([u8; 4224]);
        let mut src = Box::new(A64([0x3Cu8; 4224]));
        let shadow = Box::new(A64([0x3Cu8; 4224]));
        // Dirty lines spanning both 512B blocks and the `<64`-line tail (65 lines total).
        for &idx in &[0usize, 7, 8, 31, 63, 64] {
            src.0[idx * 64 + (idx % 64)] ^= 0x5A;
        }
        let mut expect = [0u64; 2];
        for &idx in &[0usize, 7, 8, 31, 63, 64] {
            expect[idx / 64] |= 1u64 << (idx % 64);
        }
        // `(aligned, aligned)` exercises `vmovdqa64` fast path (`500:`/`504:`/`520:`/`525:`/`508:`).
        let mut got = [0u64; 2];
        assert_eq!(unsafe { larp_diff_scan_avx512(src.0.as_ptr(), shadow.0.as_ptr(), 65, got.as_mut_ptr()) }, 0);
        assert_eq!(got, expect, "avx512 aligned (0,0) mismatch");
        // Exhaustive single-bit sweep (`0..64`) + multi-bit masks covering both
        // cold out-of-line dirty extractors (`520:..523:` low 4, `525:..528:` high 4).
        for idx in 0..64usize {
            let mut s1 = Box::new(A64([0x3Cu8; 4224]));
            s1.0[idx * 64 + (idx % 64)] ^= 0x01;
            let mut g1 = [0u64; 1];
            assert_eq!(
                unsafe { larp_diff_scan_avx512(s1.0.as_ptr(), shadow.0.as_ptr(), 64, g1.as_mut_ptr()) },
                0,
                "avx512 single-bit rc idx={idx}"
            );
            assert_eq!(g1[0], 1u64 << idx, "avx512 single-bit mismatch idx={idx}");
        }
        for &mask in &[
            0u64,
            0x0F,
            0xF0,
            0xFF,
            0x0F00_F000_00F0_000F,
            0x55AA_55AA_55AA_55AA,
            u64::MAX,
        ] {
            let mut sm = Box::new(A64([0x3Cu8; 4224]));
            for idx in 0..64usize {
                if (mask & (1u64 << idx)) != 0 {
                    sm.0[idx * 64 + 63] ^= 0x80;
                }
            }
            let mut gm = [0u64; 1];
            assert_eq!(
                unsafe { larp_diff_scan_avx512(sm.0.as_ptr(), shadow.0.as_ptr(), 64, gm.as_mut_ptr()) },
                0,
                "avx512 mask rc mask={mask:#x}"
            );
            assert_eq!(gm[0], mask, "avx512 mask mismatch mask={mask:#x}");
        }
        // Mixed `(aligned, unaligned)` and `(unaligned, aligned)` exercise `548:` fallback.
        for &(so, ho) in &[(0usize, 1usize), (1, 0), (63, 0), (0, 63), (13, 37)] {
            let mut got_m = [0u64; 2];
            let mut src_m = Box::new(A64([0x3Cu8; 4224]));
            for &idx in &[0usize, 7, 8, 31, 63, 64] {
                src_m.0[so + idx * 64 + (idx % 64)] ^= 0x5A;
            }
            assert_eq!(
                unsafe {
                    larp_diff_scan_avx512(
                        src_m.0.as_ptr().add(so),
                        shadow.0.as_ptr().add(ho),
                        65,
                        got_m.as_mut_ptr(),
                    )
                },
                0,
                "avx512 mixed ({so},{ho}) rc"
            );
            assert_eq!(got_m, expect, "avx512 mixed ({so},{ho}) mismatch");
        }
        // Aligned-shadow fault/guard checks (`VirtualAlloc` returns 64 KiB aligned).
        unsafe {
            let prot_of = |addr: usize| {
                let mut mbi = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
                assert_ne!(VirtualQuery(addr as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()), 0);
                mbi.Protect
            };
            let buf_addr = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(buf_addr, 0);
            (buf_addr as *mut u8).write_bytes(0x3C, 0x2000);
            let guard = buf_addr + 0x1000;
            let mut old = 0u32;
            assert_ne!(VirtualProtect(guard as *const _, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            let mut bits = [0u64; 2];
            assert_eq!(larp_diff_scan_avx512(buf_addr as *const u8, shadow.0.as_ptr(), 65, bits.as_mut_ptr()), 2);
            assert_ne!(prot_of(guard) & PAGE_GUARD, 0);
            assert_eq!(larp_diff_scan_avx512((buf_addr + 0xFC0) as *const u8, shadow.0.as_ptr(), 2, bits.as_mut_ptr()), 2);
            assert_ne!(prot_of(guard) & PAGE_GUARD, 0);
            VirtualFree(buf_addr as *mut _, 0, MEM_RELEASE);

            let noacc = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(noacc, 0);
            assert_ne!(VirtualProtect((noacc + 0x1000) as *const _, 0x1000, PAGE_NOACCESS, &mut old), 0);
            assert_eq!(larp_diff_scan_avx512(noacc as *const u8, shadow.0.as_ptr(), 65, bits.as_mut_ptr()), 1);
            assert_eq!(larp_diff_scan_avx512((noacc + 0xFC0) as *const u8, shadow.0.as_ptr(), 2, bits.as_mut_ptr()), 1);
            VirtualFree(noacc as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn loads_read_what_copies_read_and_fail_where_they_fail() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        const CHILD: &str = "LARP_SAFECOPY_LOAD_GUARD_CHILD";
        const TEST: &str = "safecopy::tests::loads_read_what_copies_read_and_fail_where_they_fail";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("test exe"))
                .args(["--exact", TEST, "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("child process");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "load guard child failed: {:?}\n{stdout}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        install();
        const PAGE: usize = 4096;
        let prot_of = |at: usize| -> u32 {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            assert_ne!(got, 0);
            info.Protect
        };
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let bytes: Vec<u8> = (0..64u8).map(|b| b.wrapping_mul(37) ^ 0x5A).collect();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + PAGE - 64) as *mut u8, bytes.len());
            for at in base + PAGE - 16..base + PAGE {
                let copied = |length: usize| {
                    let mut out = [0u8; 8];
                    copy_known(at as *const u8, out.as_mut_ptr(), length)
                        .then_some(u64::from_le_bytes(out))
                };
                assert_eq!(load_u8(at).map(u64::from), copied(1), "{at:#x}");
                if at + 2 <= base + PAGE {
                    assert_eq!(load_u16(at).map(u64::from), copied(2), "{at:#x}");
                }
                if at + 4 <= base + PAGE {
                    assert_eq!(load_u32(at).map(u64::from), copied(4), "{at:#x}");
                }
                if at + 8 <= base + PAGE {
                    assert_eq!(load_u64(at), copied(8), "{at:#x}");
                }
            }
            // Scalar fallback dispatch matches 1-insn guarded loads for 1, 2, 4, 8 B.
            let mut out = [0u8; 8];
            for len in [1usize, 2, 4, 8] {
                assert_eq!(read_in_place_scalar_small(out.as_mut_ptr(), (base + PAGE - 8) as *const u8, len), Some(0));
                assert_eq!(&out[..len], &bytes[56..56 + len]);
            }
            let mut old = 0u32;
            assert_ne!(VirtualProtect((base + PAGE) as *const _, PAGE, PAGE_NOACCESS, &mut old), 0);
            assert_eq!(load_u8(base + PAGE), None);
            assert_eq!(load_u32(base + PAGE - 2), None);
            assert_eq!(load_u64(base + PAGE - 4), None);
            assert_eq!(
                load_u16(base + PAGE - 2).map(u64::from),
                Some(u64::from(u16::from_le_bytes([bytes[62], bytes[63]])))
            );
            assert_ne!(VirtualProtect((base + PAGE) as *const _, PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            for _ in 0..3 {
                assert_eq!(load_u64(base + PAGE), None);
                assert_ne!(prot_of(base + PAGE) & PAGE_GUARD, 0);
                assert_eq!(read_in_place_scalar_small(out.as_mut_ptr(), (base + PAGE) as *const u8, 8), Some(2));
                assert_ne!(prot_of(base + PAGE) & PAGE_GUARD, 0);
            }
            VirtualFree(base as *mut _, 0, MEM_RELEASE);

            let reserved = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(reserved, 0);
            assert_eq!(load_u32(reserved + 0x100), None);
            assert_eq!(load_u64(0x10), None);
            VirtualFree(reserved as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn aligned_wide_large_streaming_and_kill_switch_parity() {
        const CHILD: &str = "LARP_SAFECOPY_ALIGNED_CHILD";
        const TEST: &str = "safecopy::tests::aligned_wide_large_streaming_and_kill_switch_parity";
        if std::env::var_os(CHILD).is_none() {
            for val in ["1", "0"] {
                let out = std::process::Command::new(std::env::current_exe().expect("test exe"))
                    .args(["--exact", TEST, "--test-threads=1", "--nocapture"])
                    .env(CHILD, val)
                    .env("LARP_SAFECOPY_ALIGNED", val)
                    .output()
                    .expect("child process");
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    out.status.success() && stdout.contains("1 passed"),
                    "aligned kill-switch child val={val} failed: {:?}\n{stdout}\n{}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            return;
        }
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let expected_mode = if std::env::var("LARP_SAFECOPY_ALIGNED").as_deref() == Ok("0") {
            3
        } else if std::is_x86_feature_detected!("avx512f") {
            5
        } else {
            4
        };
        let src: Vec<u8> = (0..70_000).map(|i| ((i * 197 + 53) & 0xFF) as u8).collect();
        let mut dst = vec![0xD2u8; 70_000];
        let base = 64usize;
        // Initialize COPY_MODE through `read_in_place_raw` and verify kill-switch dispatch.
        let rc = unsafe { read_in_place_raw(dst.as_mut_ptr().add(base), src.as_ptr(), 4096) };
        assert_eq!(rc, 0);
        assert_eq!(COPY_MODE.0.load(std::sync::atomic::Ordering::Relaxed), expected_mode);
        assert_eq!(&dst[base..base + 4096], &src[..4096]);

        // Exercise < 16384 and >= 16384 streaming `prefetchnta` paths across `k = 0,4,8,12,16,20,24,28,1,3,7`
        // and unaligned `dst` offsets (`300:` shifting `src` across alignment classes).
        for &len in &[
            1279usize, 1280, 1308, 4096, 16383, 16384, 16385, 16399, 16400, 16411, 16416, 16640, 16667, 17664, 18432,
            32767, 32768, 65536,
        ] {
            for &dst_off in &[0usize, 1, 4, 8, 15, 16, 31, 32, 48, 63] {
                for &src_off in &[0usize, 1, 2, 3, 4, 7, 8, 12, 16, 20, 24, 28, 31, 32, 36, 40, 44, 48, 52, 56, 60, 63] {
                    let d0 = base + dst_off;
                    dst[d0 - 1] = 0xB7;
                    dst[d0 + len] = 0x7B;
                    let (dp, sp, rc) = unsafe {
                        let dp = dst.as_mut_ptr().add(d0);
                        let sp = src.as_ptr().add(src_off);
                        (dp, sp, read_in_place_raw(dp, sp, len))
                    };
                    assert_eq!(rc, 0, "mode={expected_mode} len={len} dst={dst_off} src={src_off}");
                    assert_eq!(dst[d0 - 1], 0xB7, "underrun mode={expected_mode} len={len} dst={dst_off} src={src_off}");
                    assert_eq!(dst[d0 + len], 0x7B, "overrun mode={expected_mode} len={len} dst={dst_off} src={src_off}");
                    assert_eq!(
                        &dst[d0..d0 + len],
                        &src[src_off..src_off + len],
                        "mismatch mode={expected_mode} len={len} dst={dst_off}({:#x}) src={src_off}({:#x})",
                        dp as usize & 63,
                        sp as usize & 63,
                    );
                }
            }
        }
        // Exercise `src & 31 in {4,8,12,16,20,24,28}` fault recovery at exact page boundary
        // (both `len < 256+head` and `len >= 256+head`, plus 1 byte past committed page).
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        unsafe {
            let region = VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let page0 = VirtualAlloc(region as *const _, 4096, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(page0, region);
            let committed = std::slice::from_raw_parts_mut(page0, 4096);
            for (i, b) in committed.iter_mut().enumerate() {
                *b = ((i * 89 + 7) & 0xFF) as u8;
            }
            for &src_off in &[0usize, 1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 63] {
                for &len in &[256usize, 260, 264, 268, 272, 276, 280, 284, 512, 1024, 1280, 1296, 1536, 2048] {
                    if src_off + len <= 4096 {
                        for &dst_off in &[0usize, 16, 32, 48] {
                            let d0 = base + dst_off;
                            dst[d0 - 1] = 0x9D;
                            dst[d0 + len] = 0xD9;
                            assert_eq!(
                                read_in_place_raw(dst.as_mut_ptr().add(d0), page0.add(src_off), len),
                                0,
                                "page mode={expected_mode} src={src_off} dst={dst_off} len={len}"
                            );
                            assert_eq!(dst[d0 - 1], 0x9D);
                            assert_eq!(dst[d0 + len], 0xD9);
                            assert_eq!(&dst[d0..d0 + len], &committed[src_off..src_off + len]);
                        }
                    }
                }
                // Fault cleanly on uncommitted second page across all source offsets.
                let start = 4096 - 512 - src_off;
                let exact = 4096 - start;
                assert_eq!(read_in_place_raw(dst.as_mut_ptr().add(base), page0.add(start), exact), 0);
                assert_eq!(&dst[base..base + exact], &committed[start..4096]);
                assert_eq!(read_in_place_raw(dst.as_mut_ptr().add(base), page0.add(start), exact + 1), 1);
            }
            // Non-page-aligned guard fault (`guard + 4`, `+8`, `+12`, `+16`, `+20`, `+24`, `+28`, `+1`).
            let guard = page0.add(4096);
            for &off in &[0usize, 1, 4, 8, 12, 16, 20, 24, 28, 32, 48] {
                assert_eq!(
                    read_in_place_raw(dst.as_mut_ptr().add(base), guard.add(off), 1024),
                    1,
                    "guard off={off}"
                );
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn avx512_wide_aligned_all_offsets_sizes_and_parity() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        install();
        let max_len = 1usize << 20;
        let pad = 256usize;
        let src: Vec<u8> = (0..(max_len + pad))
            .map(|i| ((i.wrapping_mul(131).wrapping_add(i >> 7).wrapping_add(17)) & 0xFF) as u8)
            .collect();
        let mut dst_512 = vec![0xA5u8; max_len + pad];
        let mut dst_avx2 = vec![0x5Au8; max_len + pad];
        let mut dst_rep = vec![0x3Cu8; max_len + pad];
        let base = 64usize;

        // 1. Exhaustive (dst_off, src_off) in 0..64 x 0..64 across `<256`, tail, warmup, and loop thresholds.
        for &len in &[
            0usize, 1, 63, 64, 127, 192, 255, 256, 257, 319, 320, 511, 512, 513, 767, 768, 1023,
            1024, 1279, 1280, 1791, 1792, 1793, 2303, 2304, 2305,
        ] {
            for dst_off in 0..64usize {
                for src_off in 0..64usize {
                    let d0 = base + dst_off;
                    dst_512[d0 - 1] = 0xE1;
                    dst_512[d0 + len] = 0x1E;
                    dst_avx2[d0 - 1] = 0xE1;
                    dst_avx2[d0 + len] = 0x1E;
                    let rc512 = unsafe {
                        larp_read_in_place_avx512_wide_aligned(
                            dst_512.as_mut_ptr().add(d0),
                            src.as_ptr().add(src_off),
                            len,
                        )
                    };
                    let rc2 = unsafe {
                        larp_read_in_place_avx2_wide_aligned(
                            dst_avx2.as_mut_ptr().add(d0),
                            src.as_ptr().add(src_off),
                            len,
                        )
                    };
                    assert_eq!(rc512, 0, "len={len} dst={dst_off} src={src_off}");
                    assert_eq!(rc2, 0, "avx2 len={len} dst={dst_off} src={src_off}");
                    assert_eq!(dst_512[d0 - 1], 0xE1, "underrun len={len} dst={dst_off} src={src_off}");
                    assert_eq!(dst_512[d0 + len], 0x1E, "overrun len={len} dst={dst_off} src={src_off}");
                    assert_eq!(
                        &dst_512[d0..d0 + len],
                        &dst_avx2[d0..d0 + len],
                        "avx512 vs avx2 len={len} dst={dst_off} src={src_off}"
                    );
                    assert_eq!(
                        &dst_512[d0..d0 + len],
                        &src[src_off..src_off + len],
                        "avx512 vs src len={len} dst={dst_off} src={src_off}"
                    );
                }
            }
        }

        // 2. Every length 0..=1024 against scalar `rep movsb` across rotating offsets 0..64.
        for len in 0..=1024usize {
            let dst_off = len & 63;
            let src_off = (len * 7 + 3) & 63;
            let d0 = base + dst_off;
            dst_512[d0 - 1] = 0xC3;
            dst_512[d0 + len] = 0x3C;
            let rc512 = unsafe {
                larp_read_in_place_avx512_wide_aligned(
                    dst_512.as_mut_ptr().add(d0),
                    src.as_ptr().add(src_off),
                    len,
                )
            };
            let rc_rep = unsafe {
                larp_read_in_place(dst_rep.as_mut_ptr().add(d0), src.as_ptr().add(src_off), len)
            };
            assert_eq!(rc512, 0, "small len={len}");
            assert_eq!(rc_rep, 0, "rep len={len}");
            assert_eq!(dst_512[d0 - 1], 0xC3, "small underrun len={len}");
            assert_eq!(dst_512[d0 + len], 0x3C, "small overrun len={len}");
            assert_eq!(&dst_512[d0..d0 + len], &dst_rep[d0..d0 + len], "vs scalar len={len}");
        }

        // 3. Large streaming regimes up to 1 MiB (`prefetcht0`, `prefetchnta`, >=512 KiB no-prefetch).
        let large_sizes = [
            4095usize,
            4096,
            4097,
            8192,
            16383,
            16384,
            16385,
            16447,
            16896,
            32768,
            65535,
            65536,
            65537,
            262144,
            524287,
            524288,
            524289,
            524351,
            524800,
            525311,
            786432,
            1048575,
            1048576,
        ];
        for &len in &large_sizes {
            for &dst_off in &[0usize, 1, 15, 16, 31, 32, 48, 63] {
                for &src_off in &[0usize, 1, 4, 8, 16, 31, 32, 48, 63] {
                    let d0 = base + dst_off;
                    dst_512[d0 - 1] = 0xD4;
                    dst_512[d0 + len] = 0x4D;
                    let rc512 = unsafe {
                        larp_read_in_place_avx512_wide_aligned(
                            dst_512.as_mut_ptr().add(d0),
                            src.as_ptr().add(src_off),
                            len,
                        )
                    };
                    let rc2 = unsafe {
                        larp_read_in_place_avx2_wide_aligned(
                            dst_avx2.as_mut_ptr().add(d0),
                            src.as_ptr().add(src_off),
                            len,
                        )
                    };
                    assert_eq!(rc512, 0, "large len={len} dst={dst_off} src={src_off}");
                    assert_eq!(rc2, 0, "large avx2 len={len} dst={dst_off} src={src_off}");
                    assert_eq!(dst_512[d0 - 1], 0xD4, "large underrun len={len} dst={dst_off} src={src_off}");
                    assert_eq!(dst_512[d0 + len], 0x4D, "large overrun len={len} dst={dst_off} src={src_off}");
                    assert_eq!(
                        &dst_512[d0..d0 + len],
                        &dst_avx2[d0..d0 + len],
                        "large parity len={len} dst={dst_off} src={src_off}"
                    );
                }
            }
        }
        // Check all 64 `src_off` alignments on the 512 KiB boundary (aligned + unaligned >=512 KiB).
        for src_off in 0..64usize {
            let len = 524288usize;
            let d0 = base + (src_off & 63);
            dst_512[d0 - 1] = 0xF0;
            dst_512[d0 + len] = 0x0F;
            assert_eq!(
                unsafe {
                    larp_read_in_place_avx512_wide_aligned(
                        dst_512.as_mut_ptr().add(d0),
                        src.as_ptr().add(src_off),
                        len,
                    )
                },
                0
            );
            assert_eq!(dst_512[d0 - 1], 0xF0);
            assert_eq!(dst_512[d0 + len], 0x0F);
            assert_eq!(&dst_512[d0..d0 + len], &src[src_off..src_off + len], "512k src_off={src_off}");
        }
    }

    #[test]
    fn avx512_wide_aligned_veh_fault_and_guard_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        const CHILD: &str = "LARP_SAFECOPY_AVX512_GUARD_CHILD";
        const TEST: &str = "safecopy::tests::avx512_wide_aligned_veh_fault_and_guard_page";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("test exe"))
                .args(["--exact", TEST, "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("child process");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "avx512 guard child failed: {:?}\n{stdout}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        install();
        let prot_of = |at: usize| -> u32 {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            assert_ne!(got, 0);
            info.Protect
        };
        let committed_len = 524288usize + 4096;
        let total_len = committed_len + 4096;
        let mut dst = vec![0x88u8; total_len + 128];
        let base = 64usize;

        unsafe {
            // Uncommitted trailing page after `committed_len` exercises exact tail + fault across all regimes.
            let region = VirtualAlloc(std::ptr::null(), total_len, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let pages = VirtualAlloc(region as *const _, committed_len, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(pages, region);
            let slice = std::slice::from_raw_parts_mut(pages, committed_len);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i * 71 + 19) & 0xFF) as u8;
            }
            for &len in &[1usize, 63, 256, 512, 1280, 1792, 4096, 16384, 32768, 524288] {
                for &src_off in &[0usize, 1, 7, 16, 31, 32, 48, 63] {
                    let start = committed_len - len - src_off;
                    for &dst_off in &[0usize, 1, 32, 63] {
                        let d0 = base + dst_off;
                        dst[d0 - 1] = 0xAA;
                        dst[d0 + len] = 0x55;
                        assert_eq!(
                            larp_read_in_place_avx512_wide_aligned(
                                dst.as_mut_ptr().add(d0),
                                pages.add(start),
                                len,
                            ),
                            0,
                            "tail ok len={len} src_off={src_off} dst_off={dst_off}"
                        );
                        assert_eq!(dst[d0 - 1], 0xAA);
                        assert_eq!(dst[d0 + len], 0x55);
                        assert_eq!(&dst[d0..d0 + len], &slice[start..start + len]);
                    }
                    let exact = committed_len - start;
                    assert_eq!(
                        larp_read_in_place_avx512_wide_aligned(
                            dst.as_mut_ptr().add(base),
                            pages.add(start),
                            exact + 1,
                        ),
                        1,
                        "uncommitted fault len={len} src_off={src_off} exact={exact}"
                    );
                }
            }
            // Direct uncommitted-page fault for every offset `0..64` (aligned + unaligned + head).
            let uncomm = pages.add(committed_len);
            for off in 0..64usize {
                assert_eq!(
                    larp_read_in_place_avx512_wide_aligned(
                        dst.as_mut_ptr().add(base),
                        uncomm.add(off),
                        1024,
                    ),
                    1,
                    "direct uncommitted off={off}"
                );
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);

            // `PAGE_GUARD` page after `committed_len` returns 2 and stays re-armed across all regimes.
            let g_alloc = VirtualAlloc(std::ptr::null(), total_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert!(!g_alloc.is_null());
            g_alloc.write_bytes(0x7A, total_len);
            let guard = g_alloc.add(committed_len);
            let mut old = 0u32;
            assert_ne!(VirtualProtect(guard as *const _, 4096, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            for &len in &[128usize, 512, 1792, 16384, 524288] {
                for &src_shift in &[0usize, 1, 16, 32, 63] {
                    let s = committed_len - (len / 2) - src_shift;
                    assert_eq!(
                        larp_read_in_place_avx512_wide_aligned(
                            dst.as_mut_ptr().add(base),
                            g_alloc.add(s),
                            len,
                        ),
                        2,
                        "guard straddle len={len} shift={src_shift}"
                    );
                    assert_ne!(prot_of(guard as usize) & PAGE_GUARD, 0, "guard lost len={len} shift={src_shift}");
                    assert_eq!(
                        larp_read_in_place_avx512_wide_aligned(
                            dst.as_mut_ptr().add(base),
                            guard.add(src_shift),
                            len,
                        ),
                        2,
                        "guard direct len={len} shift={src_shift}"
                    );
                    assert_ne!(prot_of(guard as usize) & PAGE_GUARD, 0, "guard direct lost len={len} shift={src_shift}");
                }
            }
            VirtualFree(g_alloc as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn avx512_wide_aligned_veh_ranges_strictly_disjoint() {
        install();
        let rep_at = std::ptr::addr_of!(larp_read_in_place_at) as usize;
        let ranges: [(&str, usize, usize, usize, usize); 13] = [
            (
                "rep_movsb",
                rep_at,
                rep_at + 1,
                std::ptr::addr_of!(larp_read_in_place_fault) as usize,
                std::ptr::addr_of!(larp_read_in_place_guard) as usize,
            ),
            (
                "avx2",
                std::ptr::addr_of!(larp_read_in_place_avx2_start) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_fault) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_guard) as usize,
            ),
            (
                "avx2_wide",
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_start) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_end) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_fault) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_guard) as usize,
            ),
            (
                "avx2_wide_aligned",
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_start) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_end) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_fault) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wide_aligned_guard) as usize,
            ),
            (
                "avx512_wide_aligned",
                std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_start) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_end) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_fault) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx512_wide_aligned_guard) as usize,
            ),
            (
                "avx512_wc",
                std::ptr::addr_of!(larp_read_in_place_avx512_wc_start) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx512_wc_end) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx512_wc_fault) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx512_wc_guard) as usize,
            ),
            (
                "avx2_wc",
                std::ptr::addr_of!(larp_read_in_place_avx2_wc_start) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wc_end) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wc_fault) as usize,
                std::ptr::addr_of!(larp_read_in_place_avx2_wc_guard) as usize,
            ),
            (
                "diff_scan_avx2",
                std::ptr::addr_of!(larp_diff_scan_avx2_start) as usize,
                std::ptr::addr_of!(larp_diff_scan_avx2_end) as usize,
                std::ptr::addr_of!(larp_diff_scan_avx2_fault) as usize,
                std::ptr::addr_of!(larp_diff_scan_avx2_guard) as usize,
            ),
            (
                "diff_scan_avx512",
                std::ptr::addr_of!(larp_diff_scan_avx512_start) as usize,
                std::ptr::addr_of!(larp_diff_scan_avx512_end) as usize,
                std::ptr::addr_of!(larp_diff_scan_avx512_fault) as usize,
                std::ptr::addr_of!(larp_diff_scan_avx512_guard) as usize,
            ),
            (
                "safe_load8",
                larp_safe_load8 as *const () as usize,
                std::ptr::addr_of!(larp_safe_load8_end) as usize,
                std::ptr::addr_of!(larp_safe_load8_out) as usize,
                std::ptr::addr_of!(larp_safe_load8_guard) as usize,
            ),
            (
                "safe_load16",
                larp_safe_load16 as *const () as usize,
                std::ptr::addr_of!(larp_safe_load16_end) as usize,
                std::ptr::addr_of!(larp_safe_load16_out) as usize,
                std::ptr::addr_of!(larp_safe_load16_guard) as usize,
            ),
            (
                "safe_load32",
                larp_safe_load32 as *const () as usize,
                std::ptr::addr_of!(larp_safe_load32_end) as usize,
                std::ptr::addr_of!(larp_safe_load32_out) as usize,
                std::ptr::addr_of!(larp_safe_load32_guard) as usize,
            ),
            (
                "safe_load64",
                larp_safe_load64 as *const () as usize,
                std::ptr::addr_of!(larp_safe_load64_end) as usize,
                std::ptr::addr_of!(larp_safe_load64_out) as usize,
                std::ptr::addr_of!(larp_safe_load64_guard) as usize,
            ),
        ];
        for &(name, start, end, fault, guard) in &ranges {
            assert!(start < end, "{name}: start < end");
            assert!(end <= fault, "{name}: end <= fault");
            assert!(fault < guard, "{name}: fault < guard");
        }
        for i in 0..ranges.len() {
            for j in (i + 1)..ranges.len() {
                let (na, sa, ea, _, _) = ranges[i];
                let (nb, sb, eb, _, _) = ranges[j];
                assert!(ea <= sb || eb <= sa, "VEH range overlap: {na} [{sa:#x},{ea:#x}) vs {nb} [{sb:#x},{eb:#x})");
            }
        }
    }

    #[test]
    fn wc_copy_variants_parity_fault_recovery_and_kill_switch() {
        const CHILD: &str = "LARP_SAFECOPY_WC_CHILD";
        const TEST: &str = "safecopy::tests::wc_copy_variants_parity_fault_recovery_and_kill_switch";
        if std::env::var_os(CHILD).is_none() {
            for val in ["1", "0"] {
                let out = std::process::Command::new(std::env::current_exe().expect("test exe"))
                    .args(["--exact", TEST, "--test-threads=1", "--nocapture"])
                    .env(CHILD, val)
                    .env("LARP_SAFECOPY_WC", val)
                    .output()
                    .expect("child process");
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    out.status.success() && stdout.contains("1 passed"),
                    "wc kill-switch child val={val} failed: {:?}\n{stdout}\n{}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            return;
        }
        install();
        let expected_wc_mode = if std::env::var("LARP_SAFECOPY_WC").as_deref() == Ok("0")
            || !std::is_x86_feature_detected!("avx2")
        {
            1
        } else if std::is_x86_feature_detected!("avx512f") {
            3
        } else {
            2
        };

        let mut fns: Vec<(&str, unsafe extern "C" fn(*mut u8, *const u8, usize) -> u32)> = Vec::new();
        if std::is_x86_feature_detected!("avx2") {
            fns.push(("avx2_wc", larp_read_in_place_avx2_wc));
        }
        if std::is_x86_feature_detected!("avx512f") {
            fns.push(("avx512_wc", larp_read_in_place_avx512_wc));
        }

        let max_len = 528_384usize;
        let src: Vec<u8> = (0..max_len + 128).map(|i| ((i * 193 + 37) & 0xFF) as u8).collect();
        let mut dst = vec![0xAAu8; max_len + 128];
        let base = 64usize;

        // Dispatch check via `read_to_wc_raw`.
        let rc = unsafe { read_to_wc_raw(dst.as_mut_ptr().add(base), src.as_ptr(), 4096) };
        wc_sfence();
        assert_eq!(rc, 0);
        assert_eq!(WC_MODE.0.load(std::sync::atomic::Ordering::Relaxed), expected_wc_mode);
        assert_eq!(&dst[base..base + 4096], &src[..4096]);

        // Byte-for-byte parity across misaligned, small, medium, and >= 512 KiB sizes.
        let mut sizes: Vec<usize> = vec![
            0, 1, 7, 15, 16, 31, 32, 47, 63, 64, 65, 127, 128, 193, 255, 256, 257, 300, 383, 511, 512, 513, 768, 1024,
            1279, 1280, 1281, 1535, 1536, 1791, 1792, 1793, 4095, 4096, 4097, 16383, 16384, 16385, 32768, 524_287,
            524_288, 524_289, max_len,
        ];
        sizes.dedup();
        for &len in &sizes {
            let dst_offs: &[usize] = if len >= 32768 {
                &[0, 1, 16, 31, 32, 63]
            } else {
                &[0, 1, 2, 4, 8, 15, 16, 31, 32, 48, 63]
            };
            let src_offs: &[usize] = if len >= 32768 {
                &[0, 1, 32, 63]
            } else {
                &[0, 1, 7, 16, 31, 32, 47, 63]
            };
            for &dst_off in dst_offs {
                let d0 = base + dst_off;
                for &src_off in src_offs {
                    for &(name, copy_fn) in &fns {
                        dst[d0 - 1] = 0xAA;
                        dst[d0 + len] = 0x55;
                        let rc = unsafe { copy_fn(dst.as_mut_ptr().add(d0), src.as_ptr().add(src_off), len) };
                        wc_sfence();
                        assert_eq!(rc, 0, "fn={name} len={len} dst_off={dst_off} src_off={src_off}");
                        assert_eq!(dst[d0 - 1], 0xAA, "underrun fn={name} len={len} dst_off={dst_off}");
                        assert_eq!(dst[d0 + len], 0x55, "overrun fn={name} len={len} dst_off={dst_off}");
                        assert_eq!(
                            &dst[d0..d0 + len],
                            &src[src_off..src_off + len],
                            "mismatch fn={name} len={len} dst_off={dst_off} src_off={src_off}"
                        );
                    }
                }
            }
        }

        // VEH fault recovery on uncommitted (`PAGE_NOACCESS`) and `PAGE_GUARD` pages,
        // plus high-level `read_to_wc` returning `false` cleanly without crashing.
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS,
            PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        let prot_of = |at: usize| -> u32 {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            assert_ne!(got, 0);
            info.Protect
        };
        let committed_len = 524_288usize + 4096;
        let total_len = committed_len + 4096;
        unsafe {
            let region = VirtualAlloc(std::ptr::null(), total_len, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let pages = VirtualAlloc(region as *const _, committed_len, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(pages, region);
            let slice = std::slice::from_raw_parts_mut(pages, committed_len);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i * 67 + 11) & 0xFF) as u8;
            }
            let uncomm = pages.add(committed_len);
            assert!(!read_to_wc(uncomm, dst.as_mut_ptr().add(base), 4096));
            assert!(!read_to_wc_nofence(uncomm, dst.as_mut_ptr().add(base), 4096));

            for &(name, copy_fn) in &fns {
                for &len in &[1usize, 63, 256, 512, 1280, 1792, 4096, 16384, 524_288] {
                    for &src_off in &[0usize, 1, 31, 32, 63] {
                        let start = committed_len - len - src_off;
                        assert_eq!(
                            copy_fn(dst.as_mut_ptr().add(base), pages.add(start), len),
                            0,
                            "tail ok fn={name} len={len} src_off={src_off}"
                        );
                        wc_sfence();
                        assert_eq!(&dst[base..base + len], &slice[start..start + len]);
                        let exact = committed_len - start;
                        assert_eq!(
                            copy_fn(dst.as_mut_ptr().add(base), pages.add(start), exact + 1),
                            1,
                            "uncommitted fault fn={name} len={len} src_off={src_off}"
                        );
                    }
                }
                for off in [0usize, 1, 16, 31, 32, 63] {
                    assert_eq!(
                        copy_fn(dst.as_mut_ptr().add(base), uncomm.add(off), 1024),
                        1,
                        "direct uncommitted fn={name} off={off}"
                    );
                }
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);

            let g_alloc = VirtualAlloc(std::ptr::null(), total_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert!(!g_alloc.is_null());
            g_alloc.write_bytes(0x5B, total_len);
            let guard = g_alloc.add(committed_len);
            let mut old = 0u32;
            assert_ne!(VirtualProtect(guard as *const _, 4096, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            for &(name, copy_fn) in &fns {
                for &len in &[256usize, 512, 1792, 16384, 524_288] {
                    for &shift in &[0usize, 1, 32, 63] {
                        let s = committed_len - (len / 2) - shift;
                        assert_eq!(
                            copy_fn(dst.as_mut_ptr().add(base), g_alloc.add(s), len),
                            2,
                            "guard straddle fn={name} len={len} shift={shift}"
                        );
                        assert_ne!(prot_of(guard as usize) & PAGE_GUARD, 0);
                        assert_eq!(
                            copy_fn(dst.as_mut_ptr().add(base), guard.add(shift), len),
                            2,
                            "guard direct fn={name} len={len} shift={shift}"
                        );
                        assert_ne!(prot_of(guard as usize) & PAGE_GUARD, 0);
                    }
                }
            }
            VirtualFree(g_alloc as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn avx512_wc_all_unaligned_offsets_and_page_tails() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        install();
        #[repr(align(64))]
        struct A64([u8; 4224]);
        let mut src = Box::new(A64([0u8; 4224]));
        for (i, b) in src.0.iter_mut().enumerate() {
            *b = ((i * 131 + 17) ^ (i >> 3)) as u8;
        }
        let mut dst = Box::new(A64([0xAAu8; 4224]));
        // Every `src_off` in `0..64` (all `(q, b)` pairs) across key loop/tail lengths.
        for &len in &[0usize, 1, 63, 64, 193, 255, 256, 257, 319, 511, 512, 513, 576, 1024, 4095, 4096] {
            for src_off in 0..64usize {
                dst.0[63] = 0xAA;
                dst.0[64 + len] = 0x55;
                let rc = unsafe {
                    larp_read_in_place_avx512_wc(
                        dst.0.as_mut_ptr().add(64),
                        src.0.as_ptr().add(src_off),
                        len,
                    )
                };
                wc_sfence();
                assert_eq!(rc, 0, "rc len={len} src_off={src_off}");
                assert_eq!(dst.0[63], 0xAA, "underrun len={len} src_off={src_off}");
                assert_eq!(dst.0[64 + len], 0x55, "overrun len={len} src_off={src_off}");
                assert_eq!(
                    &dst.0[64..64 + len],
                    &src.0[src_off..src_off + len],
                    "mismatch len={len} src_off={src_off}"
                );
            }
        }
        // Every length `0..=4096` with rotating `(src_off, dst_off)` alignments.
        for len in 0..=4096usize {
            let src_off = len & 63;
            let dst_off = 64 + ((len * 7) & 63);
            dst.0[dst_off - 1] = 0xC3;
            dst.0[dst_off + len] = 0x3C;
            let rc = unsafe {
                larp_read_in_place_avx512_wc(
                    dst.0.as_mut_ptr().add(dst_off),
                    src.0.as_ptr().add(src_off),
                    len,
                )
            };
            wc_sfence();
            assert_eq!(rc, 0, "sweep rc len={len}");
            assert_eq!(dst.0[dst_off - 1], 0xC3, "sweep underrun len={len}");
            assert_eq!(dst.0[dst_off + len], 0x3C, "sweep overrun len={len}");
            assert_eq!(
                &dst.0[dst_off..dst_off + len],
                &src.0[src_off..src_off + len],
                "sweep mismatch len={len}"
            );
        }
        // Exact page-boundary tail safety: `[end == committed_len]` must never over-read
        // into the trailing uncommitted `PAGE_NOACCESS` page for any `src_off` in `0..64`,
        // including exact `prefetchnta` thresholds (`1791/1792/1793/2304/16384/16385/65536`).
        let committed_len = 131_072usize;
        #[repr(align(64))]
        struct A64Big([u8; 65728]);
        let mut dst_big = Box::new(A64Big([0xAAu8; 65728]));
        unsafe {
            let region = VirtualAlloc(std::ptr::null(), committed_len + 4096, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let pages = VirtualAlloc(region as *const _, committed_len, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(pages, region);
            let slice = std::slice::from_raw_parts_mut(pages, committed_len);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i * 71 + 9) & 0xFF) as u8;
            }
            for &len in &[256usize, 319, 512, 513, 1024, 1791, 1792, 1793, 2304, 4096, 16384, 16385, 65536] {
                for src_off in 0..64usize {
                    let start = committed_len - len - src_off;
                    let rc = larp_read_in_place_avx512_wc(dst_big.0.as_mut_ptr().add(64), pages.add(start), len);
                    wc_sfence();
                    assert_eq!(rc, 0, "page tail len={len} src_off={src_off}");
                    assert_eq!(&dst_big.0[64..64 + len], &slice[start..start + len]);
                    let exact = committed_len - start;
                    assert_eq!(
                        larp_read_in_place_avx512_wc(dst_big.0.as_mut_ptr().add(64), pages.add(start), exact + 1),
                        1,
                        "page fault len={len} src_off={src_off}"
                    );
                }
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);
        }
        // Verify `>= 512 KiB` HW-prefetch-only path across aligned, qword-shifted, and byte-shifted `src`.
        let large_len = 524_288usize;
        let large_src: Vec<u8> = (0..(large_len + 128)).map(|i| ((i * 43 + 5) ^ (i >> 5)) as u8).collect();
        let mut large_dst = vec![0x5Au8; large_len + 128];
        let dst_base = (64 - (large_dst.as_ptr() as usize & 63)) & 63;
        for src_off in [0usize, 8, 13, 56, 63] {
            large_dst[dst_base + large_len] = 0x5A;
            let rc = unsafe {
                larp_read_in_place_avx512_wc(
                    large_dst.as_mut_ptr().add(dst_base),
                    large_src.as_ptr().add(src_off),
                    large_len,
                )
            };
            wc_sfence();
            assert_eq!(rc, 0, "large rc src_off={src_off}");
            assert_eq!(large_dst[dst_base + large_len], 0x5A, "large overrun src_off={src_off}");
            assert_eq!(
                &large_dst[dst_base..dst_base + large_len],
                &large_src[src_off..src_off + large_len],
                "large mismatch src_off={src_off}"
            );
        }
    }

    #[test]
    fn w18_avx2_diff_and_wide_aligned_noaccess_boundary_and_parity() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        install();
        let prot_of = |at: usize| -> u32 {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            assert_ne!(got, 0);
            info.Protect
        };

        // 1. `larp_read_in_place_avx2_wide_aligned`: exact threshold, threshold-1, threshold+1,
        //    and page-end-aligned trailing `PAGE_NOACCESS` across aligned, 4B-shifted, and odd `src`.
        let committed_len = 524_288usize + 4096;
        let total_len = committed_len + 4096;
        let mut dst = vec![0xC3u8; committed_len + 128];
        let dst_base = (64 - (dst.as_ptr() as usize & 63)) & 63;
        unsafe {
            let region = VirtualAlloc(std::ptr::null(), total_len, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let pages = VirtualAlloc(region as *const _, committed_len, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(pages, region);
            let slice = std::slice::from_raw_parts_mut(pages, committed_len);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(131) + 17) ^ (i >> 7)) as u8;
            }
            let avx2_lens: &[usize] = &[
                255, 256, 257, 511, 512, 513, 1279, 1280, 1281,
                16383, 16384, 16385, 524_287, 524_288, 524_289,
            ];
            let offs: &[usize] = &[0, 1, 4, 8, 12, 16, 20, 24, 28, 32, 63];
            for &len in avx2_lens {
                for &src_off in offs {
                    let start = committed_len - len - src_off;
                    let d0 = dst_base;
                    dst[d0 + len] = 0x5A;
                    let rc = larp_read_in_place_avx2_wide_aligned(
                        dst.as_mut_ptr().add(d0),
                        pages.add(start),
                        len,
                    );
                    assert_eq!(rc, 0, "avx2_wa tail len={len} src_off={src_off}");
                    assert_eq!(dst[d0 + len], 0x5A, "avx2_wa overrun len={len} src_off={src_off}");
                    assert_eq!(
                        &dst[d0..d0 + len],
                        &slice[start..start + len],
                        "avx2_wa mismatch len={len} src_off={src_off}"
                    );
                    let exact = committed_len - start;
                    assert_eq!(
                        larp_read_in_place_avx2_wide_aligned(
                            dst.as_mut_ptr().add(d0),
                            pages.add(start),
                            exact + 1,
                        ),
                        1,
                        "avx2_wa fault len={len} src_off={src_off}"
                    );
                }
            }
            // Also verify exact `524_288` threshold-1/exact/threshold+1 for `avx512_wide_aligned`.
            if std::is_x86_feature_detected!("avx512f") {
                for &len in &[524_287usize, 524_288, 524_289] {
                    for &src_off in &[0usize, 1, 16, 32, 63] {
                        let start = committed_len - len - src_off;
                        let d0 = dst_base;
                        dst[d0 + len] = 0xA5;
                        let rc = larp_read_in_place_avx512_wide_aligned(
                            dst.as_mut_ptr().add(d0),
                            pages.add(start),
                            len,
                        );
                        assert_eq!(rc, 0, "avx512_wa tail len={len} src_off={src_off}");
                        assert_eq!(dst[d0 + len], 0xA5, "avx512_wa overrun len={len} src_off={src_off}");
                        assert_eq!(
                            &dst[d0..d0 + len],
                            &slice[start..start + len],
                            "avx512_wa mismatch len={len} src_off={src_off}"
                        );
                        let exact = committed_len - start;
                        assert_eq!(
                            larp_read_in_place_avx512_wide_aligned(
                                dst.as_mut_ptr().add(d0),
                                pages.add(start),
                                exact + 1,
                            ),
                            1,
                            "avx512_wa fault len={len} src_off={src_off}"
                        );
                    }
                }
            }
            VirtualFree(region as *mut _, 0, MEM_RELEASE);
        }

        // 2. `larp_diff_scan_avx2`: aligned `(0,0)` and unaligned `(7,3)`/`(32,0)`/`(0,32)`
        //    parity + page-end-aligned trailing `PAGE_NOACCESS` + `PAGE_GUARD` preservation.
        let diff_committed = 16_384usize;
        let diff_total = diff_committed + 4096;
        unsafe {
            let region = VirtualAlloc(std::ptr::null(), diff_total, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
            assert!(!region.is_null());
            let pages = VirtualAlloc(region as *const _, diff_committed, MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert_eq!(pages, region);
            let shadow_alloc = VirtualAlloc(std::ptr::null(), diff_committed, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert!(!shadow_alloc.is_null());
            let src_sl = std::slice::from_raw_parts_mut(pages, diff_committed);
            let sh_sl = std::slice::from_raw_parts_mut(shadow_alloc, diff_committed);
            src_sl.fill(0x42);
            sh_sl.fill(0x42);
            for &dirty_line in &[0usize, 1, 2, 3, 4, 7, 8, 31, 32, 62, 63, 64, 127] {
                let byte_at = diff_committed - (129 * 64) + dirty_line * 64 + (dirty_line & 63);
                if byte_at < diff_committed {
                    src_sl[byte_at] ^= 0x3C;
                }
            }
            for &(src_off, sh_off) in &[(0usize, 0usize), (32, 0), (0, 32), (7, 3)] {
                for &lines in &[0usize, 1, 7, 8, 63, 64, 65, 127, 128, 129] {
                    let bytes = lines * 64;
                    let align_pad = (64 - (src_off & 63)) & 63;
                    let start = diff_committed - bytes - (if src_off == 0 { 0 } else { 64 }) + (src_off & 63);
                    let start = if start + bytes <= diff_committed {
                        start
                    } else {
                        diff_committed - bytes - align_pad
                    };
                    let mut expect = vec![0u64; lines.div_ceil(64)];
                    for l in 0..lines {
                        let s0 = start + l * 64;
                        let sh0 = sh_off + l * 64;
                        if src_sl[s0..s0 + 64] != sh_sl[sh0..sh0 + 64] {
                            expect[l / 64] |= 1u64 << (l % 64);
                        }
                    }
                    let mut got = vec![0u64; lines.div_ceil(64)];
                    assert_eq!(
                        larp_diff_scan_avx2(pages.add(start), shadow_alloc.add(sh_off), lines, got.as_mut_ptr()),
                        0,
                        "diff_scan_avx2 ok src_off={src_off} sh_off={sh_off} lines={lines}"
                    );
                    assert_eq!(
                        got, expect,
                        "diff_scan_avx2 parity src_off={src_off} sh_off={sh_off} lines={lines}"
                    );
                    if src_off == 0 && lines > 0 {
                        let page_end_start = diff_committed - lines * 64;
                        let mut bits = vec![0u64; (lines + 1).div_ceil(64)];
                        assert_eq!(
                            larp_diff_scan_avx2(pages.add(page_end_start), shadow_alloc.add(sh_off), lines, bits.as_mut_ptr()),
                            0,
                            "diff_scan_avx2 page-end ok sh_off={sh_off} lines={lines}"
                        );
                        assert_eq!(
                            larp_diff_scan_avx2(pages.add(page_end_start), shadow_alloc.add(sh_off), lines + 1, bits.as_mut_ptr()),
                            1,
                            "diff_scan_avx2 page-end fault sh_off={sh_off} lines={lines}"
                        );
                    }
                }
            }
            // Aligned `PAGE_GUARD` check inside `300:` (`vmovdqa`) and `308:` (`< 64` tail).
            let guard = pages.add(diff_committed);
            assert_eq!(VirtualAlloc(guard as *const _, 4096, MEM_COMMIT, PAGE_READWRITE) as *mut u8, guard);
            let mut old = 0u32;
            assert_ne!(VirtualProtect(guard as *const _, 4096, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            for &lines in &[64usize, 65, 2, 1] {
                let start = diff_committed - 64;
                let mut bits = vec![0u64; lines.div_ceil(64)];
                assert_eq!(
                    larp_diff_scan_avx2(pages.add(start), shadow_alloc, lines, bits.as_mut_ptr()),
                    if lines == 1 { 0 } else { 2 },
                    "diff_scan_avx2 guard lines={lines}"
                );
                if lines > 1 {
                    assert_ne!(prot_of(guard as usize) & PAGE_GUARD, 0, "diff_scan_avx2 lost PAGE_GUARD");
                }
            }
            VirtualFree(shadow_alloc as *mut _, 0, MEM_RELEASE);
            VirtualFree(region as *mut _, 0, MEM_RELEASE);
        }
    }
}
