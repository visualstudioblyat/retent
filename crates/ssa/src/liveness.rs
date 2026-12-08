//! Block liveness over fixed-width bit sets.
//!
//! Each block summarises its instructions as the variables it reads before
//! writing them (`uses`) and the variables it writes (`defs`). The solver
//! is a backward worklist: O(E * V / 64) word operations.
//!
//! Extracted from zword's liveness.rs — same BitMatrix and solver.

/// A dense matrix of `rows` x `bits`, stored as contiguous u64 words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitMatrix {
    words_per_row: usize,
    bits: usize,
    data: Vec<u64>,
}

impl BitMatrix {
    pub fn new(rows: usize, bits: usize) -> Self {
        let words_per_row = bits.div_ceil(64).max(1);
        Self {
            words_per_row,
            bits,
            data: vec![0u64; rows * words_per_row],
        }
    }

    pub fn words_per_row(&self) -> usize {
        self.words_per_row
    }

    pub fn bits(&self) -> usize {
        self.bits
    }

    /// Slice of words for one row.
    pub fn row(&self, row: usize) -> &[u64] {
        let start = row * self.words_per_row;
        &self.data[start..start + self.words_per_row]
    }

    /// Mutable slice of words for one row.
    pub fn row_mut(&mut self, row: usize) -> &mut [u64] {
        let start = row * self.words_per_row;
        &mut self.data[start..start + self.words_per_row]
    }

    /// Test whether a bit is set.
    pub fn get(&self, row: usize, bit: usize) -> bool {
        bit < self.bits && self.row(row)[bit / 64] >> (bit % 64) & 1 == 1
    }

    /// Set a bit.
    pub fn set(&mut self, row: usize, bit: usize) {
        if bit < self.bits {
            self.row_mut(row)[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    /// Clear a bit.
    pub fn clear(&mut self, row: usize, bit: usize) {
        if bit < self.bits {
            self.row_mut(row)[bit / 64] &= !(1u64 << (bit % 64));
        }
    }

    /// Set every bit in a row.
    pub fn fill_row(&mut self, row: usize) {
        let bits = self.bits;
        for (i, word) in self.row_mut(row).iter_mut().enumerate() {
            let remaining = bits.saturating_sub(i * 64);
            *word = if remaining >= 64 {
                u64::MAX
            } else {
                (1u64 << remaining) - 1
            };
        }
    }

    /// Iterate set bits of a row in ascending order.
    pub fn iter_row(&self, row: usize) -> impl Iterator<Item = usize> + '_ {
        iter_bits(self.row(row))
    }
}

/// Iterate set bits of a word slice in ascending order.
pub fn iter_bits(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(i, &word)| {
        let mut rest = word;
        std::iter::from_fn(move || {
            if rest == 0 {
                return None;
            }
            let bit = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            Some(i * 64 + bit)
        })
    })
}

/// Result of liveness analysis.
#[derive(Debug, Clone)]
pub struct Liveness {
    pub live_in: BitMatrix,
    pub live_out: BitMatrix,
}

/// Solve block-level liveness.
///
/// Equations:
///   live_in(b)  = uses(b) | (live_out(b) & ~defs(b))
///   live_out(b) = union { live_in(s) : s in successors(b) } | exit_uses(b)
///
/// `exit_uses` marks variables that are observed when control leaves the
/// function (e.g. return values). They are live out of that block.
///
/// The solver is a backward worklist seeded with all blocks, iterating
/// until no live_in set changes.
pub fn solve(
    successors: &[Vec<u32>],
    predecessors: &[Vec<u32>],
    uses: &BitMatrix,
    defs: &BitMatrix,
    exit_uses: &BitMatrix,
) -> Liveness {
    let blocks = successors.len();
    let bits = uses.bits();
    let words = uses.words_per_row();

    let mut live_in = BitMatrix::new(blocks, bits);
    let mut live_out = BitMatrix::new(blocks, bits);

    // Seed worklist with all blocks, later blocks first (converges
    // faster on forward-ordered graphs).
    let mut pending: Vec<u32> = (0..blocks as u32).collect();
    let mut queued = vec![true; blocks];
    let mut scratch = vec![0u64; words];

    while let Some(block) = pending.pop() {
        let b = block as usize;
        queued[b] = false;

        // live_out(b) = exit_uses(b) | union { live_in(s) }
        scratch.copy_from_slice(exit_uses.row(b));
        for &succ in &successors[b] {
            for (out, &inp) in scratch.iter_mut().zip(live_in.row(succ as usize)) {
                *out |= inp;
            }
        }
        live_out.row_mut(b).copy_from_slice(&scratch);

        // live_in(b) = uses(b) | (live_out(b) & ~defs(b))
        let mut changed = false;
        let (block_uses, block_defs) = (uses.row(b), defs.row(b));
        for (i, slot) in live_in.row_mut(b).iter_mut().enumerate() {
            let value = block_uses[i] | (scratch[i] & !block_defs[i]);
            changed |= value != *slot;
            *slot = value;
        }

        if changed {
            for &pred in &predecessors[b] {
                if !std::mem::replace(&mut queued[pred as usize], true) {
                    pending.push(pred);
                }
            }
        }
    }

    Liveness { live_in, live_out }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domtree::predecessors_from_successors;

    #[test]
    fn bit_matrix_basics() {
        let mut m = BitMatrix::new(3, 130);
        assert_eq!(m.words_per_row(), 3);
        m.set(1, 0);
        m.set(1, 64);
        m.set(1, 129);
        m.set(1, 200); // out of range: ignored
        m.set(2, 5);
        assert_eq!(m.iter_row(1).collect::<Vec<_>>(), [0, 64, 129]);
        assert_eq!(m.iter_row(0).count(), 0);
        assert!(m.get(2, 5) && !m.get(2, 6));
        m.fill_row(0);
        assert_eq!(m.iter_row(0).count(), 130);
    }

    #[test]
    fn loop_liveness() {
        // 0 -> 1 -> 2 -> 1, 2 -> 3
        // var 0 read in block 2, var 1 written in 1, read in 3
        let succ = vec![vec![1], vec![2], vec![1, 3], vec![]];
        let pred = predecessors_from_successors(&succ);
        let mut uses = BitMatrix::new(4, 3);
        let mut defs = BitMatrix::new(4, 3);
        let exits = BitMatrix::new(4, 3);
        uses.set(2, 0); // block 2 reads var 0
        defs.set(1, 1); // block 1 defines var 1
        uses.set(3, 1); // block 3 reads var 1
        let live = solve(&succ, &pred, &uses, &defs, &exits);
        // var 0 should be live-in at blocks 0, 1, 2 (loop carries it)
        assert!(live.live_in.get(0, 0));
        assert!(live.live_in.get(1, 0));
        assert!(live.live_in.get(2, 0));
        // var 1 should be live-in at block 3, live-out of block 1
        assert!(live.live_in.get(3, 1));
        assert!(live.live_out.get(1, 1));
    }
}
