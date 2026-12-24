//! Content-addressed Z3 proof cache for `milo build --superopt`.
//!
//! Keys every proven optimization by a deterministic 128-bit content hash of
//! `(orig_tokens, trap_overflow, target)` so unchanged functions hit in `< 0.01 ms`.

use crate::translate::MiloTarget;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofCacheEntry {
    pub content_hash: String,
    pub trap_overflow: bool,
    pub target: MiloTarget,
    pub orig_tokens: Vec<u8>,
    pub opt_tokens: Vec<u8>,
    pub orig_steps: usize,
    pub opt_steps: usize,
    pub orig_dup_count: usize,
    pub opt_dup_count: usize,
    pub proven_by: String,
}

/// Compute a deterministic 128-bit hex content hash over `(orig_tokens, trap_overflow, target)`.
pub fn content_hash_128(orig_tokens: &[u8], trap_overflow: bool, target: MiloTarget) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let target_byte = match target {
        MiloTarget::MiloVm => 1u8,
        MiloTarget::CraneliftNative => 2u8,
    };
    for &b in [u8::from(trap_overflow), target_byte]
        .iter()
        .chain(orig_tokens.iter())
    {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01B3);
        h2 = h2.wrapping_add(u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h2 ^= h2 >> 30;
    }
    format!("{h1:016x}{h2:016x}")
}

pub struct ProofCache {
    path: PathBuf,
    entries: HashMap<String, ProofCacheEntry>,
    pub hits: usize,
    pub misses: usize,
}

impl ProofCache {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut entries = HashMap::new();
        if path.exists() {
            let file = File::open(&path)?;
            for line in BufReader::new(file).lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(entry) = serde_json::from_str::<ProofCacheEntry>(trimmed) {
                    entries.insert(entry.content_hash.clone(), entry);
                }
            }
        }
        Ok(Self {
            path,
            entries,
            hits: 0,
            misses: 0,
        })
    }

    pub fn lookup(
        &mut self,
        orig_tokens: &[u8],
        trap_overflow: bool,
        target: MiloTarget,
    ) -> Option<&ProofCacheEntry> {
        let key = content_hash_128(orig_tokens, trap_overflow, target);
        if self.entries.contains_key(&key) {
            self.hits += 1;
            self.entries.get(&key)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, mut entry: ProofCacheEntry) -> std::io::Result<()> {
        let key = content_hash_128(&entry.orig_tokens, entry.trap_overflow, entry.target);
        entry.content_hash = key.clone();
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        serde_json::to_writer(&mut f, &entry)?;
        f.write_all(b"\n")?;
        self.entries.insert(key, entry);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
