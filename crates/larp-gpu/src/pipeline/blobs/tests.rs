use std::cell::RefCell;
use std::fs;

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};

use super::*;

const PSO: &str = "0123456789abcdef0123456789abcdef";
const A: WindowsIdentity = WindowsIdentity {
    adapter: [0xA1; 32],
    driver: 10,
    pix: false,
    sdk: 0,
};
const BLOB_A: &[u8] = b"driver blob made by A";
const BLOB_B: &[u8] = b"driver blob made by B";

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")))
            .join("target")
            .join(format!("pso-t-{}-{nonce:x}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Call<T> {
    Accepted(T),
    Rejected(T),
    Compiled,
}

#[derive(Default)]
struct Driver(RefCell<Vec<Call<Vec<u8>>>>);

impl Driver {
    fn request(&self, store: &Store, own: &[u8], warmup: bool) -> bool {
        let (result, skipped) = unless_on_disk(warmup, || {
            pipeline_in(
                Some(store),
                PSO,
                "graphics",
                |cached| {
                    let mut calls = self.0.borrow_mut();
                    match cached {
                        Some(cached) if cached == own => {
                            calls.push(Call::Accepted(cached.to_vec()))
                        }
                        Some(cached) => {
                            calls.push(Call::Rejected(cached.to_vec()));
                            return Err(E_INVALIDARG.into());
                        }
                        None => calls.push(Call::Compiled),
                    }
                    Ok(Arc::<[u8]>::from(own))
                },
                |pso| Ok(pso.clone()),
            )
        });
        if skipped {
            assert_eq!(result.unwrap_err().code(), E_ABORT);
        } else {
            assert_eq!(&*result.unwrap(), own);
        }
        skipped
    }

    fn assert_calls(&self, expected: &[Call<&[u8]>]) {
        let calls = self.0.take();
        let actual: Vec<_> = calls
            .iter()
            .map(|call| match call {
                Call::Accepted(blob) => Call::Accepted(blob.as_slice()),
                Call::Rejected(blob) => Call::Rejected(blob.as_slice()),
                Call::Compiled => Call::Compiled,
            })
            .collect();
        assert_eq!(actual, expected);
    }
}

fn disk(root: &Path, identity: WindowsIdentity) -> Store {
    Store::new(root, Scope::NativeWindows(Some(identity)))
}

fn entry(store: &Store) -> PathBuf {
    path_of(store.entries.as_deref().unwrap(), PSO)
}

fn await_persistence(store: &Store, blob: &[u8]) {
    let path = entry(store);
    let bytes = [header(blob).as_slice(), blob].concat();
    let began = Instant::now();
    loop {
        if fs::read(&path).is_ok_and(|actual| actual == bytes) {
            break;
        }
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "entry did not reach disk: {path:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn a_b_a(identity_b: WindowsIdentity) {
    let scratch = Scratch::new();
    let driver = Driver::default();

    let a = disk(&scratch.0, A);
    assert!(
        !driver.request(&a, BLOB_A, true),
        "A's initial warmup must miss"
    );
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let b = disk(&scratch.0, identity_b);
    assert!(
        !b.on_disk(PSO),
        "A's on-disk blob must not be a warmup hit for B"
    );
    assert!(!driver.request(&b, BLOB_B, true));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&b, BLOB_B);
    drop(b);

    // Reopen with empty in-memory queues. Both entries must survive on disk.
    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    for (store, blob) in [(&a, BLOB_A), (&b, BLOB_B)] {
        assert!(
            driver.request(store, blob, true),
            "warmup must find this configuration's file"
        );
        driver.assert_calls(&[]);
        assert!(!driver.request(store, blob, false));
        driver.assert_calls(&[Call::Accepted(blob)]);
    }
}

#[test]
fn adapter_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity {
        adapter: [0xB2; 32],
        ..A
    });
}

#[test]
fn driver_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { driver: 20, ..A });
}

#[test]
fn pix_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { pix: true, ..A });
}

#[test]
fn sdk_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { sdk: 614, ..A });
}

#[test]
fn legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let legacy_blobs = [
        ("blobs", b"legacy default blob".as_slice()),
        ("blobs-pix", b"legacy PIX blob".as_slice()),
    ];
    for (folder, blob) in legacy_blobs {
        write(&scratch.0.join(folder), PSO, blob, false);
    }

    let memory = Store::new(&scratch.0, Scope::NativeWindows(None));
    assert!(memory.entries.is_none());
    assert!(!driver.request(&memory, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    assert!(driver.request(&memory, BLOB_A, true));
    assert!(!driver.request(&memory, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    drop(memory);

    let next_process = Store::new(&scratch.0, Scope::NativeWindows(None));
    assert!(!next_process.on_disk(PSO));
    assert_eq!(
        fs::read_dir(&scratch.0).unwrap().count(),
        legacy_blobs.len()
    );
    assert!(!driver.request(&next_process, BLOB_B, false));
    driver.assert_calls(&[Call::Compiled]);

    for pix in [false, true] {
        let store = disk(&scratch.0, WindowsIdentity { pix, ..A });
        assert!(!driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, BLOB_A);
    }
    for (folder, blob) in legacy_blobs {
        assert_eq!(
            fs::read(path_of(&scratch.0.join(folder), PSO)).unwrap(),
            [header(blob).as_slice(), blob].concat()
        );
    }
}

#[test]
fn corrupt_or_refused_blob_is_repaired_once_and_other_scope_stays_warm() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let identity_b = WindowsIdentity { driver: 20, ..A };
    for (identity, blob) in [(A, BLOB_A), (identity_b, BLOB_B)] {
        let store = disk(&scratch.0, identity);
        driver.request(&store, blob, false);
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, blob);
    }

    let a = disk(&scratch.0, A);
    let path = entry(&a);
    let mut broken = fs::read(&path).unwrap();
    broken[HEADER] ^= 1;
    fs::write(&path, broken).unwrap();
    assert!(
        a.on_disk(PSO),
        "prewarm stat still sees a file of the expected size"
    );
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Compiled]); // The failed checksum stopped the driver call.
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);

    let incompatible = b"intact blob the test driver will reject";
    write(a.entries.as_deref().unwrap(), PSO, incompatible, true);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Rejected(incompatible), Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    driver.request(&a, BLOB_A, false);
    driver.request(&b, BLOB_B, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A), Call::Accepted(BLOB_B)]);
}

#[test]
fn wine_preserves_existing_blob_paths_and_reads() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let build = "0123456789abcdef";
    for (pix, vkd3d, folder) in [
        (false, None, "blobs"),
        (false, Some(build), "blobs-0123456789abcdef"),
        (true, Some(build), "blobs-pix"),
    ] {
        let legacy = scratch.0.join(folder);
        write(&legacy, PSO, BLOB_A, false);
        let store = Store::new(&scratch.0, Scope::Wine { pix, vkd3d });
        assert_eq!(store.entries.as_deref(), Some(legacy.as_path()));
        assert!(driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[]);
        driver.request(&store, BLOB_A, false);
        driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    }
}

#[test]
fn byte_gate_blocks_workers_and_never_blocks_try_acquire() {
    let gate = ByteGate::new();
    assert!(gate.try_acquire(100, 128));
    assert!(!gate.try_acquire(50, 128));
    assert_eq!(gate.current(), 100);
    std::thread::scope(|s| {
        let waiter = s.spawn(|| gate.acquire(50, 128, Duration::from_secs(2)));
        std::thread::sleep(Duration::from_millis(10));
        gate.release(100);
        assert!(waiter.join().unwrap());
    });
    assert_eq!(gate.current(), 50);
    gate.release(50);
    assert_eq!(gate.current(), 0);
}

#[test]
fn packed_vault_zero_copy_mmap_live_append_recovery_and_replacement() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let pso2 = "fedcba9876543210fedcba9876543210";
    let key1 = parse_blob_key(PSO).unwrap();
    let key2 = parse_blob_key(pso2).unwrap();

    // 1. Fresh packed store writes PSO into `blobs.pack` (no loose files created).
    let store = Store::new_with_pack(&scratch.0, Scope::NativeWindows(Some(A)), true);
    let pack = store.pack.as_ref().unwrap();
    assert!(pack.append(key1, BLOB_A, false).unwrap());
    pack.flush_index();
    let entries_dir = store.entries.as_ref().unwrap().clone();
    assert!(!path_of(&entries_dir, PSO).exists(), "packed writes do not create loose files");
    assert!(entries_dir.join(PACK_FILE).is_file());
    assert!(entries_dir.join(PACK_IDX_FILE).is_file());
    drop(store);

    // 2. Reopen: loads index from `blobs.pack.idx` + maps read-only view; live append
    //    of a second blob succeeds while the initial prefix stays mmapped!
    let store = Store::new_with_pack(&scratch.0, Scope::NativeWindows(Some(A)), true);
    let pack = store.pack.as_ref().unwrap();
    assert!(pack.mapped.is_some(), "existing blobs.pack must be memory-mapped");
    assert!(store.on_disk(PSO));
    assert!(!driver.request(&store, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    assert_eq!(pack.pack_hits.load(Relaxed), 1);

    // Append second blob while mmap is live, read both, then replace key1.
    assert!(pack.append(key2, BLOB_B, false).unwrap());
    match read(&store, pso2) {
        Found::Blob(b) => assert_eq!(b.as_slice(), BLOB_B),
        _ => panic!("newly appended blob must be readable via seek_read"),
    }
    assert!(pack.append(key1, BLOB_B, true).unwrap());
    match read(&store, PSO) {
        Found::Blob(b) => assert_eq!(b.as_slice(), BLOB_B),
        _ => panic!("replaced blob must take precedence (last-writer-wins)"),
    }
    drop(store);

    // 3. Crash recovery: remove `blobs.pack.idx` and append torn trailing bytes;
    //    reopen must scan `blobs.pack`, keep last-writer-wins key1=BLOB_B & key2=BLOB_B.
    let _ = fs::remove_file(entries_dir.join(PACK_IDX_FILE));
    {
        use std::io::Write;
        let mut f = fs::OpenOptions::new().append(true).open(entries_dir.join(PACK_FILE)).unwrap();
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01]).unwrap();
    }
    let recovered = Store::new_with_pack(&scratch.0, Scope::NativeWindows(Some(A)), true);
    assert!(recovered.pack.as_ref().unwrap().mapped.is_some());
    match read(&recovered, PSO) {
        Found::Blob(b) => assert_eq!(b.as_slice(), BLOB_B),
        _ => panic!("recovered key1 must match latest replacement"),
    }
    match read(&recovered, pso2) {
        Found::Blob(b) => assert_eq!(b.as_slice(), BLOB_B),
        _ => panic!("recovered key2 must survive torn tail"),
    }
    drop(recovered);

    // 4. Legacy loose-file backward compatibility + transparent background migration.
    let scratch2 = Scratch::new();
    let store2 = Store::new_with_pack(&scratch2.0, Scope::NativeWindows(Some(A)), true);
    let entries2 = store2.entries.as_ref().unwrap().clone();
    write(&entries2, PSO, BLOB_A, false);
    assert!(store2.on_disk(PSO));
    assert!(!driver.request(&store2, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    // Wait briefly for background PackMigrate to copy loose blob into blobs.pack.
    let began = Instant::now();
    while !store2.pack.as_ref().unwrap().contains(&key1) && began.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(store2.pack.as_ref().unwrap().contains(&key1), "loose blob migrated to blobs.pack");
}

#[test]
fn wave_e2_sharded_index_wide_key_and_lib_idx_roundtrip() {
    let w = encode_wide_key(PSO).expect("32-char hex encodes inline");
    assert_eq!(w[0], b'0' as u16);
    assert_eq!(w[31], b'f' as u16);
    assert_eq!(w[32], 0);
    assert!(encode_wide_key("").is_none());
    assert!(encode_wide_key(&"a".repeat(48)).is_none());

    let mut flat = crate::host::FastMap::default();
    let mut keys = Vec::new();
    for i in 0u8..64 {
        let mut k = [0u8; 16];
        k[0] = i;
        k[15] = i.wrapping_mul(7);
        keys.push(k);
        flat.insert(
            k,
            PackEntry {
                offset: u64::from(i) * 64,
                len: 32,
                hash16: [i; 16],
            },
        );
    }
    let idx = ShardedPackIndex::from_flat(flat);
    assert!(!idx.is_empty());
    for (i, k) in keys.iter().enumerate() {
        assert!(idx.contains_key(k));
        assert_eq!(idx.get(k).unwrap().offset, (i as u64) * 64);
    }
    assert_eq!(idx.snapshot().len(), 64);

    let scratch = Scratch::new();
    let idx_path = scratch.0.join("shard-0000.idx");
    let mut bytes = LibShardVault::write_idx_bytes(&keys);
    fs::write(&idx_path, &bytes).unwrap();
    assert_eq!(LibShardVault::read_idx(&idx_path).unwrap(), keys);
    // Flip a byte in the body -> blake3 trailer rejects corruption cleanly.
    bytes[LIB_IDX_HDR] ^= 0xFF;
    fs::write(&idx_path, &bytes).unwrap();
    assert!(LibShardVault::read_idx(&idx_path).is_none());
}
