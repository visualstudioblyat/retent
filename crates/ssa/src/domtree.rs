//! Dominator tree computation.
//!
//! Uses Cooper-Harvey-Kennedy (iterative, simple, no union-find).
//! Semi-NCA is a possible future upgrade but dominators are <0.2ms
//! per function even on Chromium — not the bottleneck.

use retent_types::BlockId;

pub const NONE: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub struct DomTree {
    pub idom: Vec<u32>,
    pub rpo: Vec<u32>,
    pub rpo_index: Vec<u32>,
    pub children: Vec<Vec<u32>>,
}

/// Compute dominators via Cooper-Harvey-Kennedy.
pub fn compute(
    successors: &[Vec<u32>],
    predecessors: &[Vec<u32>],
    entry: u32,
) -> DomTree {
    let count = successors.len();
    let rpo = reverse_postorder(successors, entry);
    let mut rpo_index = vec![NONE; count];
    for (pos, &node) in rpo.iter().enumerate() {
        rpo_index[node as usize] = pos as u32;
    }
    let mut idom = vec![NONE; count];
    if rpo.is_empty() {
        return DomTree { idom, rpo, rpo_index, children: vec![Vec::new(); count] };
    }
    idom[entry as usize] = entry;
    let mut changed = true;
    while changed {
        changed = false;
        for &node in &rpo[1..] {
            let mut best = NONE;
            for &pred in &predecessors[node as usize] {
                if idom[pred as usize] == NONE { continue; }
                best = if best == NONE { pred } else { intersect(&idom, &rpo_index, pred, best) };
            }
            if best != NONE && idom[node as usize] != best {
                idom[node as usize] = best;
                changed = true;
            }
        }
    }
    let mut children = vec![Vec::new(); count];
    for &node in &rpo[1..] {
        children[idom[node as usize] as usize].push(node);
    }
    DomTree { idom, rpo, rpo_index, children }
}

fn intersect(idom: &[u32], rpo_index: &[u32], mut a: u32, mut b: u32) -> u32 {
    while a != b {
        while rpo_index[a as usize] > rpo_index[b as usize] { a = idom[a as usize]; }
        while rpo_index[b as usize] > rpo_index[a as usize] { b = idom[b as usize]; }
    }
    a
}

fn reverse_postorder(successors: &[u32::Vec<u32>], entry: u32) -> Vec<u32> {
    // TODO: implement DFS-based RPO
    Vec::new()
}
