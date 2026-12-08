//! Liveness analysis for pruned phi placement.
//!
//! Each variable (including StackSlots) gets a bit in the liveness
//! matrix. StackSlots are only live in blocks that access them —
//! unlike Memory which is live everywhere.

/// Bitvector-based liveness matrix.
pub struct LivenessMatrix {
    /// rows = blocks, columns = variables, packed as u64 words.
    bits: Vec<u64>,
    vars: usize,
    blocks: usize,
}

impl LivenessMatrix {
    pub fn new(blocks: usize, vars: usize) -> Self {
        let words_per_row = (vars + 63) / 64;
        Self {
            bits: vec![0u64; blocks * words_per_row],
            vars,
            blocks,
        }
    }

    pub fn set_live(&mut self, block: usize, var: usize) {
        let words_per_row = (self.vars + 63) / 64;
        let word = block * words_per_row + var / 64;
        self.bits[word] |= 1u64 << (var % 64);
    }

    pub fn is_live(&self, block: usize, var: usize) -> bool {
        let words_per_row = (self.vars + 63) / 64;
        let word = block * words_per_row + var / 64;
        self.bits[word] & (1u64 << (var % 64)) != 0
    }
}
