//! Binary format loader — ELF, PE, Mach-O via zero-copy parsing.
//!
//! Wraps the `object` crate to extract sections, symbols, imports, exports,
//! entry points, and segment mappings from executable binaries. The rest of
//! retent consumes these through the [`Binary`] struct.

use std::path::Path;

use anyhow::{Context, Result, bail};
use object::{
    Object, ObjectSection, ObjectSegment, ObjectSymbol, SectionFlags, SectionKind, SegmentFlags,
    SymbolKind, SymbolScope,
};
use retent_types::Address;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Executable format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Elf,
    Pe,
    MachO,
    Coff,
}

impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Elf => write!(f, "ELF"),
            Self::Pe => write!(f, "PE"),
            Self::MachO => write!(f, "Mach-O"),
            Self::Coff => write!(f, "COFF"),
        }
    }
}

/// Target architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    X86,
    X86_64,
    Aarch64,
    Arm,
    Riscv32,
    Riscv64,
    Mips,
    Mips64,
    PowerPc,
    PowerPc64,
    S390x,
    Sparc64,
    Wasm32,
    Wasm64,
    Unknown,
}

impl std::fmt::Display for Arch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::X86 => write!(f, "x86"),
            Self::X86_64 => write!(f, "x86_64"),
            Self::Aarch64 => write!(f, "aarch64"),
            Self::Arm => write!(f, "arm"),
            Self::Riscv32 => write!(f, "riscv32"),
            Self::Riscv64 => write!(f, "riscv64"),
            Self::Mips => write!(f, "mips"),
            Self::Mips64 => write!(f, "mips64"),
            Self::PowerPc => write!(f, "ppc"),
            Self::PowerPc64 => write!(f, "ppc64"),
            Self::S390x => write!(f, "s390x"),
            Self::Sparc64 => write!(f, "sparc64"),
            Self::Wasm32 => write!(f, "wasm32"),
            Self::Wasm64 => write!(f, "wasm64"),
            Self::Unknown => write!(f, "unknown"),
        }
    }
}

/// A loadable segment (ELF LOAD, PE section, Mach-O segment).
#[derive(Debug, Clone)]
pub struct Section {
    /// Section name (e.g. `.text`, `__TEXT`).
    pub name: String,
    /// Virtual address when loaded.
    pub address: Address,
    /// Size in memory (may exceed file size for BSS).
    pub mem_size: u64,
    /// Offset in the file.
    pub file_offset: u64,
    /// Size on disk.
    pub file_size: u64,
    /// Section kind (code, data, bss, etc.).
    pub kind: SectionKind,
    pub readable: bool,
    pub writable: bool,
    pub executable: bool,
}

/// A symbol from the symbol table.
#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub address: Address,
    /// Size of the symbol (0 if unknown).
    pub size: u64,
    pub kind: SymbolKind,
    /// Whether this is a dynamic symbol.
    pub dynamic: bool,
    /// Whether this symbol is global.
    pub global: bool,
}

/// An imported symbol (from a shared library).
#[derive(Debug, Clone)]
pub struct Import {
    /// Name of the imported symbol.
    pub name: String,
    /// Library the symbol is imported from, if known.
    pub library: String,
}

/// An exported symbol.
#[derive(Debug, Clone)]
pub struct Export {
    /// Name of the exported symbol.
    pub name: String,
    /// Virtual address of the export.
    pub address: Address,
}

/// A loadable memory segment (ELF LOAD, Mach-O segment, PE section image).
#[derive(Debug, Clone)]
pub struct Segment {
    /// Segment name, if any.
    pub name: Option<String>,
    /// Virtual address.
    pub address: Address,
    /// Size in memory.
    pub mem_size: u64,
    /// Offset in the file.
    pub file_offset: u64,
    /// Size on disk.
    pub file_size: u64,
    pub readable: bool,
    pub writable: bool,
    pub executable: bool,
}

/// A function boundary discovered from .eh_frame FDE entries.
#[derive(Debug, Clone, Copy)]
pub struct FunctionEntry {
    pub address: u64,
    pub size: u64,
}

/// A fully parsed binary image.
#[derive(Debug)]
pub struct Binary {
    pub format: Format,
    pub architecture: Arch,
    pub entry_point: u64,
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
    pub imports: Vec<Import>,
    pub exports: Vec<Export>,
    pub segments: Vec<Segment>,
    /// PLT stub address → import name. For resolving call targets.
    pub plt_map: std::collections::HashMap<u64, String>,
    /// Function boundaries from .eh_frame, sorted by address.
    pub functions: Vec<FunctionEntry>,
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// Load a binary from a file path.
pub fn load(path: &Path) -> Result<Binary> {
    let data = std::fs::read(path)
        .with_context(|| format!("reading {}", path.display()))?;
    load_bytes(&data)
}

/// Load a binary from an in-memory byte slice.
pub fn load_bytes(bytes: &[u8]) -> Result<Binary> {
    let obj = object::File::parse(bytes)
        .context("parsing binary format (not a recognized ELF/PE/Mach-O)")?;

    let format = map_format(&obj)?;
    let architecture = map_arch(obj.architecture());
    let entry_point = obj.entry();

    let sections = extract_sections(&obj);
    let symbols = extract_symbols(&obj);
    let imports = extract_imports(&obj);
    let exports = extract_exports(&obj);
    let segments = extract_segments(&obj);
    let plt_map = build_plt_map(&obj, &sections);
    let functions = parse_eh_frame(&obj);

    Ok(Binary {
        format,
        architecture,
        entry_point,
        sections,
        symbols,
        imports,
        exports,
        segments,
        plt_map,
        functions,
    })
}

// ---------------------------------------------------------------------------
// Format / Architecture mapping
// ---------------------------------------------------------------------------

fn map_format(obj: &object::File<'_>) -> Result<Format> {
    match obj.format() {
        object::BinaryFormat::Elf => Ok(Format::Elf),
        object::BinaryFormat::Pe => Ok(Format::Pe),
        object::BinaryFormat::MachO => Ok(Format::MachO),
        object::BinaryFormat::Coff => Ok(Format::Coff),
        other => bail!("unsupported binary format: {:?}", other),
    }
}

fn map_arch(arch: object::Architecture) -> Arch {
    match arch {
        object::Architecture::I386 => Arch::X86,
        object::Architecture::X86_64 => Arch::X86_64,
        object::Architecture::Aarch64 => Arch::Aarch64,
        object::Architecture::Arm => Arch::Arm,
        object::Architecture::Riscv32 => Arch::Riscv32,
        object::Architecture::Riscv64 => Arch::Riscv64,
        object::Architecture::Mips => Arch::Mips,
        object::Architecture::Mips64 => Arch::Mips64,
        object::Architecture::PowerPc => Arch::PowerPc,
        object::Architecture::PowerPc64 => Arch::PowerPc64,
        object::Architecture::S390x => Arch::S390x,
        object::Architecture::Sparc64 => Arch::Sparc64,
        object::Architecture::Wasm32 => Arch::Wasm32,
        object::Architecture::Wasm64 => Arch::Wasm64,
        _ => Arch::Unknown,
    }
}

// ---------------------------------------------------------------------------
// Extraction
// ---------------------------------------------------------------------------

fn extract_sections(obj: &object::File<'_>) -> Vec<Section> {
    obj.sections()
        .filter_map(|sec| {
            let name = sec.name().ok()?.to_owned();
            let (file_offset, file_size) = sec.file_range()?;
            let (readable, writable, executable) = section_permissions(sec.flags());
            Some(Section {
                name,
                address: sec.address(),
                mem_size: sec.size(),
                file_offset,
                file_size,
                kind: sec.kind(),
                readable,
                writable,
                executable,
            })
        })
        .collect()
}

/// Derive read/write/execute permissions from format-specific section flags.
fn section_permissions(flags: SectionFlags) -> (bool, bool, bool) {
    match flags {
        SectionFlags::Elf { sh_flags } => {
            let r = sh_flags & u64::from(object::elf::SHF_ALLOC) != 0;
            let w = sh_flags & u64::from(object::elf::SHF_WRITE) != 0;
            let x = sh_flags & u64::from(object::elf::SHF_EXECINSTR) != 0;
            (r, w, x)
        }
        SectionFlags::MachO { flags } => {
            // Mach-O sections inside executable segments inherit the segment
            // permissions. Section-level flags do not carry rwx bits directly.
            // We approximate: S_ATTR_PURE_INSTRUCTIONS or S_ATTR_SOME_INSTRUCTIONS
            // means executable.
            let x = (flags & object::macho::S_ATTR_PURE_INSTRUCTIONS) != 0
                || (flags & object::macho::S_ATTR_SOME_INSTRUCTIONS) != 0;
            (true, !x, x)
        }
        SectionFlags::Coff { characteristics } => {
            let r = characteristics & object::pe::IMAGE_SCN_MEM_READ != 0;
            let w = characteristics & object::pe::IMAGE_SCN_MEM_WRITE != 0;
            let x = characteristics & object::pe::IMAGE_SCN_MEM_EXECUTE != 0;
            (r, w, x)
        }
        _ => (true, false, false),
    }
}

fn extract_symbols(obj: &object::File<'_>) -> Vec<Symbol> {
    let static_syms = obj.symbols().map(|s| (s, false));
    let dynamic_syms = obj.dynamic_symbols().map(|s| (s, true));

    static_syms
        .chain(dynamic_syms)
        .filter_map(|(sym, dynamic)| {
            let name = sym.name().ok()?;
            if name.is_empty() {
                return None;
            }
            // Skip file symbols and null/section symbols with no address.
            let kind = sym.kind();
            if kind == SymbolKind::File || kind == SymbolKind::Unknown {
                return None;
            }
            if kind == SymbolKind::Section && sym.address() == 0 {
                return None;
            }
            Some(Symbol {
                name: name.to_owned(),
                address: sym.address(),
                size: sym.size(),
                kind,
                dynamic,
                global: sym.scope() == SymbolScope::Dynamic
                    || sym.scope() == SymbolScope::Linkage,
            })
        })
        .collect()
}

fn extract_imports(obj: &object::File<'_>) -> Vec<Import> {
    obj.imports()
        .ok()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|imp| {
            let name = std::str::from_utf8(imp.name()).ok()?.to_owned();
            let library = std::str::from_utf8(imp.library()).ok()
                .unwrap_or("")
                .to_owned();
            Some(Import { name, library })
        })
        .collect()
}

fn extract_exports(obj: &object::File<'_>) -> Vec<Export> {
    obj.exports()
        .ok()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|exp| {
            let name = std::str::from_utf8(exp.name()).ok()?.to_owned();
            Some(Export {
                name,
                address: exp.address(),
            })
        })
        .collect()
}

fn extract_segments(obj: &object::File<'_>) -> Vec<Segment> {
    obj.segments()
        .map(|seg| {
            let name = seg.name().ok().flatten().map(str::to_owned);
            let (file_offset, file_size) = seg.file_range();
            let (readable, writable, executable) = segment_permissions(seg.flags());
            Segment {
                name,
                address: seg.address(),
                mem_size: seg.size(),
                file_offset,
                file_size,
                readable,
                writable,
                executable,
            }
        })
        .collect()
}

/// Derive read/write/execute permissions from format-specific segment flags.
fn segment_permissions(flags: SegmentFlags) -> (bool, bool, bool) {
    match flags {
        SegmentFlags::Elf { p_flags } => {
            let r = p_flags & object::elf::PF_R != 0;
            let w = p_flags & object::elf::PF_W != 0;
            let x = p_flags & object::elf::PF_X != 0;
            (r, w, x)
        }
        SegmentFlags::MachO { initprot, .. } => {
            let r = initprot & object::macho::VM_PROT_READ != 0;
            let w = initprot & object::macho::VM_PROT_WRITE != 0;
            let x = initprot & object::macho::VM_PROT_EXECUTE != 0;
            (r, w, x)
        }
        SegmentFlags::Coff { characteristics } => {
            let r = characteristics & object::pe::IMAGE_SCN_MEM_READ != 0;
            let w = characteristics & object::pe::IMAGE_SCN_MEM_WRITE != 0;
            let x = characteristics & object::pe::IMAGE_SCN_MEM_EXECUTE != 0;
            (r, w, x)
        }
        _ => (true, false, false),
    }
}

// ---------------------------------------------------------------------------
// Convenience queries on Binary
// ---------------------------------------------------------------------------

impl Binary {
    /// Return all executable sections (code sections).
    pub fn code_sections(&self) -> impl Iterator<Item = &Section> {
        self.sections.iter().filter(|s| s.executable)
    }

    /// Return all function symbols (SymbolKind::Text).
    pub fn function_symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.symbols.iter().filter(|s| s.kind == SymbolKind::Text)
    }

    /// Look up a symbol by address.
    pub fn symbol_at(&self, addr: Address) -> Option<&Symbol> {
        self.symbols.iter().find(|s| {
            s.address == addr || (s.size > 0 && addr >= s.address && addr < s.address + s.size)
        })
    }

    /// Find the section containing a virtual address.
    pub fn section_at(&self, addr: Address) -> Option<&Section> {
        self.sections.iter().find(|s| {
            addr >= s.address && addr < s.address + s.mem_size
        })
    }

    /// Find the segment containing a virtual address.
    pub fn segment_at(&self, addr: Address) -> Option<&Segment> {
        self.segments.iter().find(|s| {
            addr >= s.address && addr < s.address + s.mem_size
        })
    }

    /// Whether an address falls in an executable segment.
    pub fn is_executable_address(&self, addr: Address) -> bool {
        self.segments
            .iter()
            .any(|s| s.executable && addr >= s.address && addr < s.address + s.mem_size)
    }

    /// Read a null-terminated UTF-8 string at a virtual address.
    /// Returns None if the address isn't in a readable section or isn't valid UTF-8.
    pub fn read_cstring(&self, addr: Address, file_bytes: &[u8]) -> Option<String> {
        let section = self.sections.iter().find(|s| {
            addr >= s.address && addr < s.address + s.file_size
        })?;
        let offset = section.file_offset + (addr - section.address);
        let start = offset as usize;
        if start >= file_bytes.len() { return None; }
        let remaining = &file_bytes[start..];
        let end = remaining.iter().position(|&b| b == 0).unwrap_or(remaining.len().min(256));
        let bytes = &remaining[..end];
        if bytes.is_empty() || bytes.len() > 200 { return None; }
        let s = std::str::from_utf8(bytes).ok()?;
        if s.chars().all(|c| c.is_ascii_graphic() || c == ' ' || c == '\t') {
            Some(s.to_string())
        } else {
            None
        }
    }

    /// Find the function that contains the given address (via .eh_frame data).
    /// Uses binary search since `functions` is sorted by address.
    pub fn containing_function(&self, addr: Address) -> Option<&FunctionEntry> {
        // Binary search: find the last function whose address <= addr.
        let idx = self.functions.partition_point(|f| f.address <= addr);
        if idx == 0 {
            return None;
        }
        let f = &self.functions[idx - 1];
        if addr < f.address + f.size {
            Some(f)
        } else {
            None
        }
    }
}

fn build_plt_map(obj: &object::File<'_>, sections: &[Section]) -> std::collections::HashMap<u64, String> {
    use object::{ObjectSection, ObjectSymbol, RelocationTarget};
    let mut map = std::collections::HashMap::new();

    let dyn_syms: Vec<(usize, String)> = obj.dynamic_symbols()
        .enumerate()
        .filter_map(|(i, sym)| sym.name().ok().map(|n| (i, n.to_string())))
        .collect();

    // Strategy 1: .rela.plt (lazy binding)
    if let Some(rela_sec) = obj.sections().find(|s| s.name().ok() == Some(".rela.plt")) {
        let plt_sec = sections.iter().find(|s| s.name == ".plt.sec")
            .or_else(|| sections.iter().find(|s| s.name == ".plt"));
        if let Some(plt) = plt_sec {
            let stride: u64 = 16;
            let mut idx = 0u64;
            for (_, reloc) in rela_sec.relocations() {
                if let RelocationTarget::Symbol(sym_idx) = reloc.target() {
                    if let Some((_, name)) = dyn_syms.iter().find(|(i, _)| *i == sym_idx.0 as usize) {
                        if !name.is_empty() {
                            let plt_addr = if sections.iter().any(|s| s.name == ".plt.sec") {
                                plt.address + idx * stride
                            } else {
                                plt.address + (idx + 1) * stride
                            };
                            map.insert(plt_addr, name.clone());
                        }
                    }
                    idx += 1;
                }
            }
        }
    }

    // Strategy 2: Dynamic relocations (full RELRO / bind-now)
    // Map GOT slot addresses to symbol names for indirect call resolution.
    if let Some(relocs) = obj.dynamic_relocations() {
        // Build a direct index from SymbolIndex → name using dynamic_symbols().
        let dyn_sym_map: std::collections::HashMap<object::SymbolIndex, String> = obj
            .dynamic_symbols()
            .filter_map(|sym| {
                sym.name().ok().and_then(|n| {
                    if n.is_empty() { None } else { Some((sym.index(), n.to_string())) }
                })
            })
            .collect();

        for (vaddr, reloc) in relocs {
            if let RelocationTarget::Symbol(sym_idx) = reloc.target() {
                if let Some(name) = dyn_sym_map.get(&sym_idx) {
                    map.insert(vaddr, name.clone());
                }
            }
        }
    }

    map
}

// ---------------------------------------------------------------------------
// .eh_frame parser — extract function boundaries from FDE entries
// ---------------------------------------------------------------------------

/// Parse .eh_frame to build a sorted list of function boundaries.
///
/// Each FDE (Frame Description Entry) in .eh_frame records a function's
/// start address (`initial_location`) and byte length (`address_range`).
/// The pointer encoding is specified per-CIE in the augmentation data.
///
/// This is a minimal parser that handles the common x86-64 Linux encodings
/// (sdata4+pcrel, udata4+absptr, udata8+absptr, etc.). It does not need
/// the `gimli` crate — the format is straightforward for our needs.
fn parse_eh_frame(obj: &object::File<'_>) -> Vec<FunctionEntry> {
    let section = match obj.section_by_name(".eh_frame") {
        Some(s) => s,
        None => return Vec::new(),
    };
    let data = match section.data() {
        Ok(d) => d,
        Err(_) => return Vec::new(),
    };
    let section_vaddr = section.address();

    let mut entries = Vec::new();
    // Map: byte offset of CIE start (within .eh_frame) → FDE pointer encoding
    let mut cie_encodings: std::collections::HashMap<usize, u8> =
        std::collections::HashMap::new();

    let mut pos = 0;
    while pos + 4 <= data.len() {
        let record_start = pos;
        let length = read_u32(data, pos) as usize;
        pos += 4;

        if length == 0 {
            break; // terminator
        }

        // 64-bit DWARF format (length == 0xffffffff). Skip it.
        if length == 0xffff_ffff {
            if pos + 8 > data.len() { break; }
            let ext_len = read_u64(data, pos) as usize;
            pos = record_start + 12 + ext_len;
            continue;
        }

        let record_end = record_start + 4 + length;
        if record_end > data.len() { break; }

        // CIE_id (for CIE) or CIE_pointer (for FDE)
        let id_or_ptr = read_u32(data, pos);
        let id_field_pos = pos;
        pos += 4;

        if id_or_ptr == 0 {
            // --- CIE ---
            let enc = parse_cie_fde_encoding(&data[pos..record_end]);
            cie_encodings.insert(record_start, enc);
        } else {
            // --- FDE ---
            // CIE_pointer is offset from the id field back to the CIE's length.
            let cie_offset = id_field_pos.wrapping_sub(id_or_ptr as usize);
            let encoding = cie_encodings.get(&cie_offset).copied().unwrap_or(0x00);

            // The pc value for pcrel is the virtual address of this position:
            // section_vaddr + current byte offset within section data.
            let pc = section_vaddr + pos as u64;

            if let Some((initial_location, bytes_a)) =
                read_encoded_ptr(data, pos, encoding, pc)
            {
                let range_pos = pos + bytes_a;
                let range_pc = section_vaddr + range_pos as u64;
                // address_range uses same size encoding but absolute (not pcrel).
                let size_only = encoding & 0x0f;
                if let Some((address_range, _)) =
                    read_encoded_ptr(data, range_pos, size_only, range_pc)
                {
                    if address_range > 0 && initial_location > 0 {
                        entries.push(FunctionEntry {
                            address: initial_location,
                            size: address_range,
                        });
                    }
                }
            }
        }

        pos = record_end;
    }

    entries.sort_by_key(|e| e.address);
    entries
}

/// Parse the FDE pointer encoding byte from a CIE's body (after length + CIE_id).
///
/// CIE body layout:
///   version: u8
///   augmentation: null-terminated string
///   code_alignment_factor: ULEB128
///   data_alignment_factor: SLEB128
///   return_address_register: u8 (v1) or ULEB128 (v3+)
///   [if augmentation starts with 'z':]
///     augmentation_data_length: ULEB128
///     augmentation_data: bytes (parsed per augmentation chars after 'z')
fn parse_cie_fde_encoding(data: &[u8]) -> u8 {
    if data.is_empty() { return 0x00; }
    let version = data[0];
    let mut pos = 1usize;

    // Read null-terminated augmentation string.
    let aug_start = pos;
    while pos < data.len() && data[pos] != 0 { pos += 1; }
    let aug = &data[aug_start..pos];
    pos += 1; // skip null

    // code_alignment_factor (ULEB128)
    read_uleb128(data, &mut pos);
    // data_alignment_factor (SLEB128)
    read_sleb128(data, &mut pos);
    // return_address_register
    if version == 1 {
        pos += 1;
    } else {
        read_uleb128(data, &mut pos);
    }

    if aug.is_empty() || aug[0] != b'z' { return 0x00; }

    // augmentation_data_length
    let aug_data_len = read_uleb128(data, &mut pos) as usize;
    let aug_data_end = pos + aug_data_len;

    // Walk augmentation chars after 'z' to find 'R'.
    for &ch in &aug[1..] {
        if pos >= aug_data_end { break; }
        match ch {
            b'R' => return data.get(pos).copied().unwrap_or(0x00),
            b'P' => {
                // personality encoding (1 byte) + encoded personality pointer
                let enc = data.get(pos).copied().unwrap_or(0x00);
                pos += 1;
                pos += eh_encoded_size(enc);
            }
            b'L' => { pos += 1; } // LSDA encoding (1 byte)
            b'S' | b'B' => {}     // no data
            _ => break,
        }
    }

    0x00 // no 'R' found
}

/// Return the byte size of an encoded pointer for the given encoding.
fn eh_encoded_size(encoding: u8) -> usize {
    match encoding & 0x0f {
        0x00 => 8, // absptr (assume 64-bit)
        0x02 | 0x0a => 2, // udata2 / sdata2
        0x03 | 0x0b => 4, // udata4 / sdata4
        0x04 | 0x0c => 8, // udata8 / sdata8
        _ => 0,
    }
}

/// Read an encoded pointer from `data[pos..]`. Returns (value, bytes_consumed).
/// `pc` is the virtual address of data[pos] for pcrel calculations.
fn read_encoded_ptr(data: &[u8], pos: usize, encoding: u8, pc: u64) -> Option<(u64, usize)> {
    if encoding == 0xff { return None; } // DW_EH_PE_omit

    let size_enc = encoding & 0x0f;
    let app = encoding & 0x70;

    let (raw, consumed) = match size_enc {
        0x00 => { // absptr (8 bytes on 64-bit)
            if pos + 8 > data.len() { return None; }
            (read_u64(data, pos), 8)
        }
        0x01 => { // uleb128
            let mut p = pos;
            let v = read_uleb128(data, &mut p);
            (v, p - pos)
        }
        0x02 => { // udata2
            if pos + 2 > data.len() { return None; }
            (u16::from_le_bytes([data[pos], data[pos+1]]) as u64, 2)
        }
        0x03 => { // udata4
            if pos + 4 > data.len() { return None; }
            (read_u32(data, pos) as u64, 4)
        }
        0x04 => { // udata8
            if pos + 8 > data.len() { return None; }
            (read_u64(data, pos), 8)
        }
        0x09 => { // sleb128
            let mut p = pos;
            let v = read_sleb128(data, &mut p);
            (v as u64, p - pos)
        }
        0x0a => { // sdata2
            if pos + 2 > data.len() { return None; }
            (i16::from_le_bytes([data[pos], data[pos+1]]) as u64, 2)
        }
        0x0b => { // sdata4
            if pos + 4 > data.len() { return None; }
            (read_i32(data, pos) as u64, 4)
        }
        0x0c => { // sdata8
            if pos + 8 > data.len() { return None; }
            (read_u64(data, pos), 8) // bit pattern is the same
        }
        _ => return None,
    };

    let value = match app {
        0x00 => raw,                        // absolute
        0x10 => pc.wrapping_add(raw),       // pcrel
        0x30 => raw,                        // datarel — handled at a higher level
        _ => return None,
    };

    Some((value, consumed))
}

#[inline]
fn read_u32(data: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([data[pos], data[pos+1], data[pos+2], data[pos+3]])
}

#[inline]
fn read_i32(data: &[u8], pos: usize) -> i64 {
    i32::from_le_bytes([data[pos], data[pos+1], data[pos+2], data[pos+3]]) as i64
}

#[inline]
fn read_u64(data: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes([
        data[pos], data[pos+1], data[pos+2], data[pos+3],
        data[pos+4], data[pos+5], data[pos+6], data[pos+7],
    ])
}

fn read_uleb128(data: &[u8], pos: &mut usize) -> u64 {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() { return result; }
        let byte = data[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 { break; }
        shift += 7;
    }
    result
}

fn read_sleb128(data: &[u8], pos: &mut usize) -> i64 {
    let mut result = 0i64;
    let mut shift = 0u32;
    let mut byte;
    loop {
        if *pos >= data.len() { return result; }
        byte = data[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as i64) << shift;
        shift += 7;
        if byte & 0x80 == 0 { break; }
    }
    if shift < 64 && (byte & 0x40) != 0 {
        result |= !0i64 << shift;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_ls_binary() {
        let path = Path::new("/home/ak/Desktop/zword/bench_bins/ls");
        if !path.exists() {
            eprintln!("test binary not found, skipping");
            return;
        }
        let bin = load(path).expect("failed to load ls");
        assert_eq!(bin.format, Format::Elf);
        assert_eq!(bin.architecture, Arch::X86_64);
        assert!(bin.entry_point != 0, "entry point should be nonzero");
        assert!(!bin.sections.is_empty(), "should have sections");
        // A dynamically-linked ls should have imports
        assert!(!bin.imports.is_empty(), "dynamically linked ls should have imports");
        eprintln!("format:      {}", bin.format);
        eprintln!("arch:        {}", bin.architecture);
        eprintln!("entry:       0x{:x}", bin.entry_point);
        eprintln!("sections:    {}", bin.sections.len());
        eprintln!("symbols:     {}", bin.symbols.len());
        eprintln!("imports:     {}", bin.imports.len());
        eprintln!("exports:     {}", bin.exports.len());
        eprintln!("segments:    {}", bin.segments.len());
    }

    #[test]
    fn plt_map_includes_global_data_symbols() {
        let path = Path::new("/home/ak/Desktop/zword/bench_bins/ls");
        if !path.exists() {
            eprintln!("test binary not found, skipping");
            return;
        }
        let bin = load(path).expect("failed to load ls");

        // R_X86_64_COPY relocations for global data should be in plt_map.
        let has_stdout = bin.plt_map.values().any(|n| n == "stdout");
        let has_stderr = bin.plt_map.values().any(|n| n == "stderr");
        assert!(has_stdout, "plt_map should contain stdout (R_X86_64_COPY)");
        assert!(has_stderr, "plt_map should contain stderr (R_X86_64_COPY)");

        // Print addresses for debugging.
        for (addr, name) in &bin.plt_map {
            if name == "stdout" || name == "stderr" || name == "optarg" || name == "optind" {
                eprintln!("plt_map: 0x{:x} -> {}", addr, name);
            }
        }
    }

    #[test]
    fn eh_frame_function_count() {
        let path = Path::new("/home/ak/Desktop/zword/bench_bins/ls");
        if !path.exists() {
            eprintln!("test binary not found, skipping");
            return;
        }
        let bin = load(path).expect("failed to load ls");
        eprintln!("functions:   {}", bin.functions.len());
        assert_eq!(bin.functions.len(), 323, "ls should have 323 FDEs");
        // All entries should have nonzero address and size.
        for f in &bin.functions {
            assert!(f.address > 0, "function address should be nonzero");
            assert!(f.size > 0, "function size should be nonzero");
        }
        // Should be sorted by address.
        for w in bin.functions.windows(2) {
            assert!(w[0].address <= w[1].address, "functions should be sorted");
        }
    }

    #[test]
    fn eh_frame_containing_function() {
        let path = Path::new("/home/ak/Desktop/zword/bench_bins/ls");
        if !path.exists() {
            eprintln!("test binary not found, skipping");
            return;
        }
        let bin = load(path).expect("failed to load ls");

        // 0xd470 is mid-function, should find containing function at 0xc370
        let f = bin.containing_function(0xd470).expect("should find function containing 0xd470");
        eprintln!("0xd470 is in function 0x{:x}..0x{:x}", f.address, f.address + f.size);
        assert_eq!(f.address, 0xc370, "0xd470 should be in function starting at 0xc370");
        assert!(0xd470 < f.address + f.size, "0xd470 should be within function range");

        // 0x3262 is a function entry — should find exact match
        let f2 = bin.containing_function(0x3262).expect("should find function at 0x3262");
        assert_eq!(f2.address, 0x3262, "exact entry should return itself");

        // Address way outside any function should return None
        assert!(bin.containing_function(0xdeadbeef).is_none());
    }
}
