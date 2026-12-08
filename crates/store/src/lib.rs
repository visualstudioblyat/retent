//! Content-addressed durable store for decompilation results.
//!
//! Results are keyed by SHA-256(binary_content_id || function_address || schema_version)
//! and stored on disk under `.retent/objects/` in a git-like fanout (first 2 hex chars
//! are the directory, rest is the filename).
//!
//! The body-signature cache is the #1 speed fix discovered in zword profiling:
//! without it, every callee is fully decompiled just to learn its signature
//! (~1.8ms x 71 callees = 128ms per complex function). The cache is an in-memory
//! HashMap -- no disk I/O for repeated lookups.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

use retent_types::Address;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Current schema version for stored results. Bump when the on-disk format
/// of decompilation results changes in a way that invalidates old entries.
const SCHEMA_VERSION: u32 = 1;

/// Subdirectory under the store root where content-addressed objects live.
const OBJECTS_DIR: &str = "objects";

/// Maximum result size we are willing to load (64 MiB). Protects against
/// corrupted length fields or accidental huge writes.
const MAX_RESULT_BYTES: u64 = 64 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

/// A content-addressed durable store for decompilation results with an
/// in-memory body-signature cache.
///
/// # Disk layout
///
/// ```text
/// <root>/
///   objects/
///     ab/
///       cdef0123456789...   (SHA-256 hex, first 2 chars = dir)
/// ```
///
/// Each object file contains the raw bytes of a serialised decompilation
/// result. The key is deterministic: `SHA-256(binary_id || address || schema)`.
///
/// # Body-signature cache
///
/// The `body_sig_cache` avoids repeated full decompilation of callees just to
/// learn their signatures. After the first computation the serialised
/// signature is cached in memory and never touches disk -- lookups are a
/// single HashMap probe.
pub struct Store {
    /// Root directory of the `.retent` store tree.
    root: PathBuf,

    /// Content-addressed objects directory (`root/objects/`).
    objects_dir: PathBuf,

    /// Cached body signatures -- the #1 speed fix.
    /// Key: function address. Value: serialised signature bytes.
    body_sig_cache: HashMap<Address, Vec<u8>>,
}

impl Store {
    // ------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------

    /// Open (or create) a store rooted at `root`.
    ///
    /// `root` is typically `.retent/` inside the project directory.
    /// The `objects/` subdirectory is created on first write, not here,
    /// so opening a store that does not yet exist on disk is fine.
    pub fn new(root: &Path) -> Self {
        let objects_dir = root.join(OBJECTS_DIR);
        Self {
            root: root.to_path_buf(),
            objects_dir,
            body_sig_cache: HashMap::new(),
        }
    }

    /// Open a store, creating the directory tree if it does not exist.
    pub fn open_or_create(root: &Path) -> Result<Self> {
        let objects_dir = root.join(OBJECTS_DIR);
        fs::create_dir_all(&objects_dir)
            .with_context(|| format!("creating store at {}", root.display()))?;
        Ok(Self {
            root: root.to_path_buf(),
            objects_dir,
            body_sig_cache: HashMap::new(),
        })
    }

    /// The root directory of this store.
    pub fn root(&self) -> &Path {
        &self.root
    }

    // ------------------------------------------------------------------
    // Content-addressed result storage
    // ------------------------------------------------------------------

    /// Persist a decompilation result for `address` inside `binary_id`.
    ///
    /// The result is written atomically: data goes to a `.partial` file
    /// first and is renamed into place only after the write succeeds.
    /// This prevents half-written files from being read as valid results.
    pub fn save_result(
        &mut self,
        binary_id: &str,
        address: Address,
        result: &[u8],
    ) -> Result<()> {
        let key = content_key(binary_id, address);
        let (dir, file) = fanout_path(&self.objects_dir, &key);

        fs::create_dir_all(&dir)
            .with_context(|| format!("creating object dir {}", dir.display()))?;

        // Atomic write: write to .partial, then rename.
        let partial = file.with_extension("partial");
        {
            let mut f = fs::File::create(&partial)
                .with_context(|| format!("creating {}", partial.display()))?;
            f.write_all(result)
                .with_context(|| format!("writing {}", partial.display()))?;
            f.sync_all()?;
        }
        fs::rename(&partial, &file)
            .with_context(|| format!("renaming {} -> {}", partial.display(), file.display()))?;

        Ok(())
    }

    /// Load a previously saved decompilation result.
    ///
    /// Returns `Ok(None)` if no result exists for this (binary, address) pair.
    /// Returns `Err` on I/O errors or if the stored file exceeds the safety
    /// limit.
    pub fn load_result(
        &self,
        binary_id: &str,
        address: Address,
    ) -> Result<Option<Vec<u8>>> {
        let key = content_key(binary_id, address);
        let (_dir, file) = fanout_path(&self.objects_dir, &key);

        let meta = match fs::metadata(&file) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("stat {}", file.display()));
            }
        };

        ensure!(
            meta.len() <= MAX_RESULT_BYTES,
            "object {} is {} bytes, exceeds {} byte limit",
            file.display(),
            meta.len(),
            MAX_RESULT_BYTES,
        );

        let mut buf = Vec::with_capacity(meta.len() as usize);
        let mut f = fs::File::open(&file)
            .with_context(|| format!("opening {}", file.display()))?;
        f.read_to_end(&mut buf)
            .with_context(|| format!("reading {}", file.display()))?;

        Ok(Some(buf))
    }

    /// Check whether a result exists on disk without loading it.
    pub fn has_result(&self, binary_id: &str, address: Address) -> bool {
        let key = content_key(binary_id, address);
        let (_dir, file) = fanout_path(&self.objects_dir, &key);
        file.exists()
    }

    // ------------------------------------------------------------------
    // Body-signature cache (in-memory, the #1 speed fix)
    // ------------------------------------------------------------------

    /// Cache a body signature for `address`.
    ///
    /// This is the critical speed fix: without it, every callee is fully
    /// decompiled just to learn its signature. With the cache, the second
    /// and subsequent lookups are a single HashMap probe -- zero disk I/O.
    pub fn cache_body_sig(&mut self, address: Address, sig: Vec<u8>) {
        self.body_sig_cache.insert(address, sig);
    }

    /// Look up a cached body signature.
    ///
    /// Returns `None` if the signature has not been computed yet for this
    /// address. The caller should then compute it (via full decompilation)
    /// and call `cache_body_sig` to store the result.
    pub fn get_body_sig(&self, address: Address) -> Option<&[u8]> {
        self.body_sig_cache.get(&address).map(|v| v.as_slice())
    }

    /// Remove a cached body signature (e.g. after the binary is re-analyzed).
    pub fn invalidate_body_sig(&mut self, address: Address) -> bool {
        self.body_sig_cache.remove(&address).is_some()
    }

    /// Remove all cached body signatures.
    pub fn clear_body_sig_cache(&mut self) {
        self.body_sig_cache.clear();
    }

    /// Number of cached body signatures.
    pub fn body_sig_cache_len(&self) -> usize {
        self.body_sig_cache.len()
    }

    // ------------------------------------------------------------------
    // Bulk operations
    // ------------------------------------------------------------------

    /// Pre-warm the body-signature cache from an iterator of (address, sig)
    /// pairs. Useful when loading a batch of previously computed signatures
    /// from a serialised form.
    pub fn bulk_load_body_sigs(
        &mut self,
        sigs: impl IntoIterator<Item = (Address, Vec<u8>)>,
    ) {
        for (addr, sig) in sigs {
            self.body_sig_cache.insert(addr, sig);
        }
    }

    /// Iterate over all cached body signatures.
    pub fn body_sigs(&self) -> impl Iterator<Item = (&Address, &[u8])> {
        self.body_sig_cache.iter().map(|(k, v)| (k, v.as_slice()))
    }

    // ------------------------------------------------------------------
    // Store statistics
    // ------------------------------------------------------------------

    /// Count the number of objects stored on disk. Walks the objects directory.
    pub fn object_count(&self) -> Result<usize> {
        let mut count = 0usize;
        let entries = match fs::read_dir(&self.objects_dir) {
            Ok(e) => e,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("reading {}", self.objects_dir.display()));
            }
        };

        for entry in entries {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                for sub in fs::read_dir(entry.path())? {
                    let sub = sub?;
                    if sub.file_type()?.is_file() {
                        count += 1;
                    }
                }
            }
        }

        Ok(count)
    }
}

// ---------------------------------------------------------------------------
// Content-addressing helpers
// ---------------------------------------------------------------------------

/// Compute the content-address key for a (binary_id, address) pair.
///
/// `key = hex(SHA-256(binary_id || LE(address) || LE(SCHEMA_VERSION)))`
///
/// The schema version is included so that results computed under an older
/// format are automatically invisible once the version bumps.
fn content_key(binary_id: &str, address: Address) -> String {
    let mut hasher = Sha256::new();
    hasher.update(binary_id.as_bytes());
    hasher.update(address.to_le_bytes());
    hasher.update(SCHEMA_VERSION.to_le_bytes());
    format!("{:x}", hasher.finalize())
}

/// Map a hex key to a fanout path: first 2 chars become the directory,
/// the rest becomes the filename. This keeps any single directory from
/// growing too large (max 256 subdirectories, each with up to millions
/// of files -- same layout as git objects).
///
/// Example: key `abcdef01...` -> `objects/ab/cdef01...`
fn fanout_path(objects_dir: &Path, key: &str) -> (PathBuf, PathBuf) {
    let (prefix, rest) = key.split_at(2);
    let dir = objects_dir.join(prefix);
    let file = dir.join(rest);
    (dir, file)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open_or_create(dir.path()).expect("open_or_create");
        (dir, store)
    }

    #[test]
    fn round_trip_result() {
        let (_dir, mut store) = temp_store();
        let data = b"decompiled output for sub_401000";

        store
            .save_result("deadbeef", 0x401000, data)
            .expect("save");

        let loaded = store
            .load_result("deadbeef", 0x401000)
            .expect("load")
            .expect("should exist");

        assert_eq!(loaded, data);
    }

    #[test]
    fn missing_result_returns_none() {
        let (_dir, store) = temp_store();
        let loaded = store
            .load_result("deadbeef", 0x401000)
            .expect("load");
        assert!(loaded.is_none());
    }

    #[test]
    fn has_result_check() {
        let (_dir, mut store) = temp_store();
        assert!(!store.has_result("abc", 0x1000));

        store.save_result("abc", 0x1000, b"data").expect("save");
        assert!(store.has_result("abc", 0x1000));
    }

    #[test]
    fn different_binaries_different_keys() {
        let (_dir, mut store) = temp_store();
        store
            .save_result("binary_a", 0x1000, b"result_a")
            .expect("save a");
        store
            .save_result("binary_b", 0x1000, b"result_b")
            .expect("save b");

        let a = store.load_result("binary_a", 0x1000).unwrap().unwrap();
        let b = store.load_result("binary_b", 0x1000).unwrap().unwrap();
        assert_eq!(a, b"result_a");
        assert_eq!(b, b"result_b");
    }

    #[test]
    fn body_sig_cache_round_trip() {
        let (_dir, mut store) = temp_store();
        assert!(store.get_body_sig(0x401000).is_none());

        let sig = vec![0x01, 0x02, 0x03, 0x04];
        store.cache_body_sig(0x401000, sig.clone());

        assert_eq!(store.get_body_sig(0x401000), Some(sig.as_slice()));
        assert_eq!(store.body_sig_cache_len(), 1);
    }

    #[test]
    fn body_sig_invalidation() {
        let (_dir, mut store) = temp_store();
        store.cache_body_sig(0x1000, vec![0xAA]);
        assert!(store.invalidate_body_sig(0x1000));
        assert!(store.get_body_sig(0x1000).is_none());
        assert!(!store.invalidate_body_sig(0x1000)); // already removed
    }

    #[test]
    fn body_sig_clear() {
        let (_dir, mut store) = temp_store();
        store.cache_body_sig(0x1000, vec![1]);
        store.cache_body_sig(0x2000, vec![2]);
        assert_eq!(store.body_sig_cache_len(), 2);

        store.clear_body_sig_cache();
        assert_eq!(store.body_sig_cache_len(), 0);
    }

    #[test]
    fn bulk_load_body_sigs() {
        let (_dir, mut store) = temp_store();
        let sigs = vec![
            (0x1000u64, vec![0x01]),
            (0x2000, vec![0x02]),
            (0x3000, vec![0x03]),
        ];
        store.bulk_load_body_sigs(sigs);
        assert_eq!(store.body_sig_cache_len(), 3);
        assert_eq!(store.get_body_sig(0x2000), Some(&[0x02][..]));
    }

    #[test]
    fn object_count() {
        let (_dir, mut store) = temp_store();
        assert_eq!(store.object_count().unwrap(), 0);

        store.save_result("bin1", 0x1000, b"a").unwrap();
        store.save_result("bin1", 0x2000, b"b").unwrap();
        store.save_result("bin2", 0x1000, b"c").unwrap();
        assert_eq!(store.object_count().unwrap(), 3);
    }

    #[test]
    fn content_key_deterministic() {
        let k1 = content_key("abc", 0x1000);
        let k2 = content_key("abc", 0x1000);
        assert_eq!(k1, k2);

        // Different address -> different key
        let k3 = content_key("abc", 0x2000);
        assert_ne!(k1, k3);
    }

    #[test]
    fn fanout_splits_correctly() {
        let base = Path::new("/tmp/objects");
        let key = "abcdef0123456789";
        let (dir, file) = fanout_path(base, key);
        assert_eq!(dir, Path::new("/tmp/objects/ab"));
        assert_eq!(file, Path::new("/tmp/objects/ab/cdef0123456789"));
    }

    #[test]
    fn overwrite_replaces_data() {
        let (_dir, mut store) = temp_store();
        store.save_result("bin", 0x1000, b"old").unwrap();
        store.save_result("bin", 0x1000, b"new").unwrap();

        let loaded = store.load_result("bin", 0x1000).unwrap().unwrap();
        assert_eq!(loaded, b"new");
    }

    #[test]
    fn body_sigs_iteration() {
        let (_dir, mut store) = temp_store();
        store.cache_body_sig(0x1000, vec![0xAA]);
        store.cache_body_sig(0x2000, vec![0xBB]);

        let mut collected: Vec<_> = store.body_sigs().map(|(&a, s)| (a, s.to_vec())).collect();
        collected.sort_by_key(|(a, _)| *a);
        assert_eq!(collected, vec![(0x1000, vec![0xAA]), (0x2000, vec![0xBB])]);
    }
}
