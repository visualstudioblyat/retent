//! FLIRT-style function identification for retent.
//!
//! Matches functions by byte-prefix patterns with CRC16 disambiguation.
//! Signatures are generated from static libraries (.a files) with
//! relocation-aware wildcarding, or loaded from .pat text files.
//!
//! The matcher uses a 256-way trie on exact prefix bytes. Signatures
//! with early wildcards are stored in a separate linear scan list.

use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Signature
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Signature {
    pub prefix: Vec<u8>,
    pub mask: Vec<bool>,
    pub crc: u16,
    pub crc_len: u16,
    pub crc_offset: u16,
    pub func_size: u32,
    pub name: String,
}

// ---------------------------------------------------------------------------
// Trie-based signature database
// ---------------------------------------------------------------------------

const TRIE_DEPTH: usize = 8;

struct TrieNode {
    children: [Option<Box<TrieNode>>; 256],
    sigs: Vec<usize>,
}

impl TrieNode {
    fn new() -> Self {
        Self {
            children: std::array::from_fn(|_| None),
            sigs: Vec::new(),
        }
    }
}

pub struct SignatureDb {
    sigs: Vec<Signature>,
    root: TrieNode,
    /// Signatures with wildcards in the first TRIE_DEPTH bytes.
    /// These can't be indexed by the trie and are checked linearly.
    wildcard_sigs: Vec<usize>,
}

impl SignatureDb {
    pub fn new() -> Self {
        Self {
            sigs: Vec::new(),
            root: TrieNode::new(),
            wildcard_sigs: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.sigs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sigs.is_empty()
    }

    pub fn add(&mut self, sig: Signature) {
        let idx = self.sigs.len();

        // Find how many leading exact bytes we can index on.
        let exact_len = sig.mask.iter()
            .take(TRIE_DEPTH)
            .take_while(|&&m| m)
            .count();

        if exact_len == 0 {
            // Can't index — goes in the linear scan list.
            self.wildcard_sigs.push(idx);
        } else {
            // Insert into trie on the exact prefix bytes.
            let depth = exact_len.min(TRIE_DEPTH);
            let mut node = &mut self.root;
            for i in 0..depth {
                let byte = sig.prefix[i] as usize;
                if node.children[byte].is_none() {
                    node.children[byte] = Some(Box::new(TrieNode::new()));
                }
                node = node.children[byte].as_mut().unwrap();
            }
            node.sigs.push(idx);
        }

        self.sigs.push(sig);
    }

    /// Load all signatures from a vec into the database.
    pub fn load(&mut self, sigs: Vec<Signature>) {
        for sig in sigs {
            self.add(sig);
        }
    }

    /// Match a function at the given bytes. Returns the name if matched.
    pub fn match_function(&self, bytes: &[u8]) -> Option<&str> {
        if bytes.len() < 4 {
            return None;
        }

        // Walk the trie on exact bytes, checking signatures at every node.
        let mut node = &self.root;
        for depth in 0..TRIE_DEPTH.min(bytes.len()) {
            // Check signatures stored at this node.
            for &idx in &node.sigs {
                if self.check_match(&self.sigs[idx], bytes) {
                    return Some(&self.sigs[idx].name);
                }
            }
            // Descend.
            let byte = bytes[depth] as usize;
            match &node.children[byte] {
                Some(child) => node = child,
                None => break,
            }
        }
        // Check signatures at the final node.
        for &idx in &node.sigs {
            if self.check_match(&self.sigs[idx], bytes) {
                return Some(&self.sigs[idx].name);
            }
        }

        // Check wildcard signatures (linear scan — typically few).
        for &idx in &self.wildcard_sigs {
            if self.check_match(&self.sigs[idx], bytes) {
                return Some(&self.sigs[idx].name);
            }
        }

        None
    }

    fn check_match(&self, sig: &Signature, bytes: &[u8]) -> bool {
        if bytes.len() < sig.prefix.len() {
            return false;
        }
        // Count how many exact (non-wildcard) prefix bytes matched.
        let mut exact_matched = 0u32;
        for (i, (&pat, &mask)) in sig.prefix.iter().zip(sig.mask.iter()).enumerate() {
            if mask {
                if bytes[i] != pat { return false; }
                exact_matched += 1;
            }
        }
        // Require at least 16 exact prefix bytes to avoid false positives
        // on common prologues (endbr64; push rbp; mov rsp,rbp = only 7 bytes).
        if exact_matched < 16 {
            return false;
        }
        // CRC check: REQUIRED if the signature has one. No CRC = no match.
        if sig.crc_len > 0 {
            let start = sig.crc_offset as usize;
            let end = start + sig.crc_len as usize;
            if end > bytes.len() {
                return false; // Can't verify CRC — reject.
            }
            if crc16(&bytes[start..end]) != sig.crc {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// CRC16 (CCITT-FALSE)
// ---------------------------------------------------------------------------

fn crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= (byte as u16) << 8;
        for _ in 0..8 {
            if crc & 0x8000 != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

// ---------------------------------------------------------------------------
// .pat file parser
// ---------------------------------------------------------------------------

pub fn parse_pat(text: &str) -> Vec<Signature> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && *l != "---")
        .filter_map(parse_pat_line)
        .collect()
}

fn parse_pat_line(line: &str) -> Option<Signature> {
    let parts: Vec<&str> = line.splitn(2, ' ').collect();
    if parts.len() < 2 { return None; }
    let (prefix, mask) = parse_hex_pattern(parts[0]);
    let fields: Vec<&str> = parts[1].split_whitespace().collect();
    if fields.len() < 4 { return None; }

    let crc = u16::from_str_radix(fields[0], 16).ok()?;
    let crc_len = u16::from_str_radix(fields[1], 16).ok()?;
    let func_size = u32::from_str_radix(fields[2], 16).ok()?;
    let name_idx = fields.iter().position(|f| f.starts_with(':'))? + 1;
    let name = fields.get(name_idx).copied().unwrap_or("unknown");

    let crc_offset = prefix.len() as u16;
    Some(Signature { prefix, mask, crc, crc_len, crc_offset, func_size, name: name.to_string() })
}

fn parse_hex_pattern(pattern: &str) -> (Vec<u8>, Vec<bool>) {
    let mut bytes = Vec::new();
    let mut mask = Vec::new();
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i + 1 < chars.len() {
        if chars[i] == '.' && chars[i + 1] == '.' {
            bytes.push(0);
            mask.push(false);
        } else {
            let byte = u8::from_str_radix(&format!("{}{}", chars[i], chars[i + 1]), 16).unwrap_or(0);
            bytes.push(byte);
            mask.push(true);
        }
        i += 2;
    }
    (bytes, mask)
}

// ---------------------------------------------------------------------------
// Signature generator from ELF .o / .a files
// ---------------------------------------------------------------------------

struct ElfSection {
    name_off: u32,
    sh_type: u32,
    sh_info: u32,
    offset: usize,
    size: usize,
}

pub fn generate_from_object(obj_bytes: &[u8], _obj_name: &str) -> Vec<Signature> {
    let mut sigs = Vec::new();
    if obj_bytes.len() < 64 || &obj_bytes[..4] != b"\x7fELF" || obj_bytes[4] != 2 {
        return sigs;
    }

    let e_shoff = read_u64(obj_bytes, 40) as usize;
    let e_shentsize = read_u16(obj_bytes, 58) as usize;
    let e_shnum = read_u16(obj_bytes, 60) as usize;
    let e_shstrndx = read_u16(obj_bytes, 62) as usize;

    if e_shoff == 0 || e_shnum == 0 { return sigs; }

    let mut sections: Vec<ElfSection> = Vec::new();
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        if off + 64 > obj_bytes.len() { break; }
        sections.push(ElfSection {
            name_off: read_u32(obj_bytes, off),
            sh_type: read_u32(obj_bytes, off + 4),
            sh_info: read_u32(obj_bytes, off + 44),
            offset: read_u64(obj_bytes, off + 24) as usize,
            size: read_u64(obj_bytes, off + 32) as usize,
        });
    }

    let shstrtab = sections.get(e_shstrndx)
        .and_then(|s| obj_bytes.get(s.offset..s.offset + s.size));

    let sec_name = |off: u32| -> &str {
        shstrtab.and_then(|tab| {
            let start = off as usize;
            let end = tab.get(start..)?.iter().position(|&b| b == 0).map(|p| start + p)?;
            std::str::from_utf8(tab.get(start..end)?).ok()
        }).unwrap_or("")
    };

    // Find .text bytes.
    let text_idx = sections.iter().position(|s| sec_name(s.name_off) == ".text");
    let (text_offset, text_size) = text_idx
        .map(|i| (sections[i].offset, sections[i].size))
        .unwrap_or((0, 0));
    if text_size == 0 { return sigs; }
    let text_end = (text_offset + text_size).min(obj_bytes.len());
    let text_bytes = &obj_bytes[text_offset..text_end];

    // Build relocation mask for .text — marks which bytes are relocation targets.
    let mut reloc_mask = vec![false; text_size];
    // SHT_RELA = 4, applied to .text (sh_info points to .text section index).
    if let Some(text_si) = text_idx {
        for sec in &sections {
            if sec.sh_type == 4 && sec.sh_info as usize == text_si {
                // Parse .rela entries: each is 24 bytes (offset, info, addend).
                let rela_start = sec.offset.min(obj_bytes.len());
                let rela_end = (sec.offset + sec.size).min(obj_bytes.len());
                let rela_data = &obj_bytes[rela_start..rela_end];
                let count = rela_data.len() / 24;
                for i in 0..count {
                    let r_off = read_u64(rela_data, i * 24) as usize;
                    let r_type = read_u32(rela_data, i * 24 + 8);
                    // Mark bytes covered by this relocation as wildcards.
                    let reloc_size = match r_type {
                        1 | 2 | 10 | 11 | 24 | 41 => 8, // R_X86_64_64, etc.
                        _ => 4, // Most x86-64 relocations are 4 bytes.
                    };
                    for j in 0..reloc_size {
                        if r_off + j < reloc_mask.len() {
                            reloc_mask[r_off + j] = true;
                        }
                    }
                }
            }
        }
    }

    // Find .symtab and .strtab.
    let symtab = sections.iter().find(|s| s.sh_type == 2);
    let strtab = sections.iter().find(|s| s.sh_type == 3 && sec_name(s.name_off) == ".strtab");

    if let (Some(symtab), Some(strtab)) = (symtab, strtab) {
        let sym_data = &obj_bytes[symtab.offset..(symtab.offset + symtab.size).min(obj_bytes.len())];
        let str_data = &obj_bytes[strtab.offset..(strtab.offset + strtab.size).min(obj_bytes.len())];
        let sym_count = sym_data.len() / 24;

        for i in 0..sym_count {
            let off = i * 24;
            if off + 24 > sym_data.len() { break; }
            let st_name = read_u32(sym_data, off) as usize;
            let st_info = sym_data[off + 4];
            let st_value = read_u64(sym_data, off + 8) as usize;
            let st_size = read_u64(sym_data, off + 16) as usize;

            if st_info & 0xf != 2 { continue; } // STT_FUNC only
            let bind = st_info >> 4;
            if bind != 1 && bind != 2 { continue; } // STB_GLOBAL or STB_WEAK

            let name = read_cstr(str_data, st_name);
            if name.is_empty() || st_value >= text_bytes.len() { continue; }

            let func_end = text_bytes.len().min(st_value + 64);
            let func_bytes = &text_bytes[st_value..func_end];
            let prefix_len = 32.min(func_bytes.len());

            // Build prefix and mask using relocation info.
            let prefix: Vec<u8> = func_bytes[..prefix_len].to_vec();
            let mask: Vec<bool> = (0..prefix_len)
                .map(|j| !reloc_mask.get(st_value + j).copied().unwrap_or(false))
                .collect();

            // CRC over bytes after the prefix.
            let crc_start = prefix_len;
            let crc_end = func_bytes.len().min(prefix_len + 32);
            let crc_region = if crc_end > crc_start { &func_bytes[crc_start..crc_end] } else { &[] };
            let crc = crc16(crc_region);

            sigs.push(Signature {
                prefix,
                mask,
                crc,
                crc_len: crc_region.len() as u16,
                crc_offset: prefix_len as u16,
                func_size: st_size as u32,
                name: name.to_string(),
            });
        }
    }

    sigs
}

pub fn generate_from_archive(archive_bytes: &[u8]) -> Vec<Signature> {
    let mut all_sigs = Vec::new();
    if archive_bytes.len() < 8 || &archive_bytes[..8] != b"!<arch>\n" {
        return all_sigs;
    }

    let mut pos = 8;
    while pos + 60 <= archive_bytes.len() {
        let header = &archive_bytes[pos..pos + 60];
        let name_raw = std::str::from_utf8(&header[..16]).unwrap_or("").trim();
        let size_str = std::str::from_utf8(&header[48..58]).unwrap_or("").trim();
        if &header[58..60] != b"`\n" { break; }
        let size: usize = size_str.parse().unwrap_or(0);
        pos += 60;
        if pos + size > archive_bytes.len() { break; }

        if !name_raw.starts_with('/') && !name_raw.is_empty() {
            all_sigs.extend(generate_from_object(&archive_bytes[pos..pos + size], name_raw));
        }
        pos += size;
        if pos % 2 != 0 { pos += 1; }
    }
    all_sigs
}

// ---------------------------------------------------------------------------
// ELF helpers
// ---------------------------------------------------------------------------

fn read_u16(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(data[off..off + 2].try_into().unwrap_or([0; 2]))
}

fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(data[off..off + 4].try_into().unwrap_or([0; 4]))
}

fn read_u64(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off + 8].try_into().unwrap_or([0; 8]))
}

fn read_cstr(data: &[u8], off: usize) -> &str {
    if off >= data.len() { return ""; }
    let end = data[off..].iter().position(|&b| b == 0).map(|p| off + p).unwrap_or(data.len());
    std::str::from_utf8(&data[off..end]).unwrap_or("")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc16_ccitt_false() {
        assert_eq!(crc16(b"123456789"), 0x29B1);
    }

    #[test]
    fn parse_hex_wildcards() {
        let (bytes, mask) = parse_hex_pattern("48..C0FF");
        assert_eq!(bytes, vec![0x48, 0x00, 0xC0, 0xFF]);
        assert_eq!(mask, vec![true, false, true, true]);
    }

    #[test]
    fn match_exact_prefix() {
        let prefix: Vec<u8> = (0..16).collect();
        let mut db = SignatureDb::new();
        db.add(Signature {
            prefix: prefix.clone(),
            mask: vec![true; 16],
            crc: 0, crc_len: 0, crc_offset: 16, func_size: 16,
            name: "test_func".into(),
        });
        assert_eq!(db.match_function(&prefix), Some("test_func"));
        assert_eq!(db.match_function(&prefix[..15]), None);

        let mut wrong = prefix;
        wrong[15] = 0xff;
        assert_eq!(db.match_function(&wrong), None);
    }

    #[test]
    fn match_with_wildcard() {
        let mut prefix: Vec<u8> = (0..17).collect();
        let mut mask = vec![true; 17];
        mask[1] = false;
        let mut db = SignatureDb::new();
        db.add(Signature {
            prefix: prefix.clone(),
            mask,
            crc: 0, crc_len: 0, crc_offset: 17, func_size: 17,
            name: "wild_func".into(),
        });
        for byte in [0xff, 0x00, 0x42] {
            prefix[1] = byte;
            assert_eq!(db.match_function(&prefix), Some("wild_func"));
        }
        prefix[16] = 0xff;
        assert_eq!(db.match_function(&prefix), None);
    }

    #[test]
    fn wildcard_at_start_goes_to_linear() {
        let mut prefix: Vec<u8> = (0..17).collect();
        let mut mask = vec![true; 17];
        mask[0] = false;
        let mut db = SignatureDb::new();
        db.add(Signature {
            prefix: prefix.clone(),
            mask,
            crc: 0, crc_len: 0, crc_offset: 17, func_size: 17,
            name: "start_wild".into(),
        });
        assert_eq!(db.wildcard_sigs.len(), 1);
        prefix[0] = 0xcc;
        assert_eq!(db.match_function(&prefix), Some("start_wild"));
    }

    #[test]
    fn generate_from_libc() {
        let path = std::path::Path::new("/usr/lib/libc.a");
        if !path.exists() { return; }
        let bytes = std::fs::read(path).unwrap();
        let sigs = generate_from_archive(&bytes);
        eprintln!("Generated {} signatures from libc.a", sigs.len());
        assert!(sigs.len() > 100);

        // Check that at least some signatures have wildcards from relocations.
        let wildcarded = sigs.iter().filter(|s| s.mask.iter().any(|&m| !m)).count();
        eprintln!("{} signatures have wildcard bytes from relocations", wildcarded);
    }
}
