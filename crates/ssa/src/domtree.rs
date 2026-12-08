//! Dominator tree computation.
//!
//! Uses Cooper-Harvey-Kennedy (iterative, simple, no union-find).
//! Semi-NCA is a possible future upgrade but dominators are <0.2ms
//! per function even on Chromium — not the bottleneck.
//!
//! Extracted from zword's dom.rs — same algorithm, adapted to
//! operate on plain u32 node indices with Vec<Vec<u32>> adjacency.

pub const NONE: u32 = u32::MAX;

/// Maximum dominator convergence passes before we bail.
const MAX_PASSES: u32 = 50;

#[derive(Debug, Clone)]
pub struct DomTree {
    /// Immediate dominator per node. The entry is its own. Unreachable
    /// nodes have `NONE`.
    pub idom: Vec<u32>,
    /// Reachable nodes in reverse postorder, entry first.
    pub rpo: Vec<u32>,
    /// Position of each node in `rpo`, or `NONE` if unreachable.
    pub rpo_index: Vec<u32>,
    /// Dominator-tree children, each list in reverse postorder.
    pub children: Vec<Vec<u32>>,
}

impl DomTree {
    /// Whether `a` dominates `b`. Every node dominates itself.
    pub fn dominates(&self, a: u32, mut b: u32) -> bool {
        if a as usize >= self.idom.len() || b as usize >= self.idom.len() {
            return false;
        }
        if self.idom[a as usize] == NONE || self.idom[b as usize] == NONE {
            return false;
        }
        // Walk up from b. RPO indices strictly decrease along idom chains,
        // so the walk terminates within the tree depth.
        while self.rpo_index[b as usize] > self.rpo_index[a as usize] {
            b = self.idom[b as usize];
        }
        a == b
    }
}

// ---------------------------------------------------------------------------
// Reverse postorder via iterative DFS
// ---------------------------------------------------------------------------

/// Compute reverse postorder of nodes reachable from `entry`.
/// Visits successors in their listed order.
pub fn reverse_postorder(successors: &[Vec<u32>], entry: u32) -> Vec<u32> {
    let count = successors.len();
    if entry as usize >= count {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(count);
    let mut seen = vec![false; count];
    // Stack: (node, index into that node's successor list)
    let mut stack: Vec<(u32, usize)> = Vec::new();
    seen[entry as usize] = true;
    stack.push((entry, 0));
    while let Some((node, next)) = stack.last_mut() {
        let edges = &successors[*node as usize];
        if let Some(&target) = edges.get(*next) {
            *next += 1;
            if (target as usize) < count && !seen[target as usize] {
                seen[target as usize] = true;
                stack.push((target, 0));
            }
        } else {
            order.push(*node);
            stack.pop();
        }
    }
    order.reverse();
    order
}

// ---------------------------------------------------------------------------
// Dominator computation — Cooper, Harvey, Kennedy
// ---------------------------------------------------------------------------

/// Compute the dominator tree for a CFG given as successor and predecessor
/// adjacency lists. The entry node is its own immediate dominator.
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
        return DomTree {
            idom,
            rpo,
            rpo_index,
            children: vec![Vec::new(); count],
        };
    }

    // Entry dominates itself.
    idom[entry as usize] = entry;

    let mut changed = true;
    let mut passes = 0u32;
    while changed {
        passes += 1;
        if passes > MAX_PASSES {
            // Safety valve — should not happen on well-formed CFGs.
            break;
        }
        changed = false;
        for &node in &rpo[1..] {
            let mut best = NONE;
            for &pred in &predecessors[node as usize] {
                if idom[pred as usize] == NONE {
                    continue;
                }
                best = if best == NONE {
                    pred
                } else {
                    intersect(&idom, &rpo_index, pred, best)
                };
            }
            if best != NONE && idom[node as usize] != best {
                idom[node as usize] = best;
                changed = true;
            }
        }
    }

    // Build children lists in RPO order.
    let mut children = vec![Vec::new(); count];
    for &node in &rpo[1..] {
        let parent = idom[node as usize];
        if parent != NONE {
            children[parent as usize].push(node);
        }
    }

    DomTree {
        idom,
        rpo,
        rpo_index,
        children,
    }
}

/// Walk up from both nodes until they meet — the nearest common dominator.
fn intersect(idom: &[u32], rpo_index: &[u32], mut a: u32, mut b: u32) -> u32 {
    while a != b {
        while rpo_index[a as usize] > rpo_index[b as usize] {
            a = idom[a as usize];
        }
        while rpo_index[b as usize] > rpo_index[a as usize] {
            b = idom[b as usize];
        }
    }
    a
}

// ---------------------------------------------------------------------------
// Dominance frontiers
// ---------------------------------------------------------------------------

/// Compute dominance frontiers for every node.
///
/// DF(x) = { y : x dominates a predecessor of y, and x does not strictly
/// dominate y }. Each frontier list is sorted by RPO position.
pub fn frontiers(tree: &DomTree, predecessors: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let count = predecessors.len();
    let mut result = vec![Vec::new(); count];

    for &node in &tree.rpo {
        let preds = &predecessors[node as usize];
        // Count reachable predecessors (those with a valid idom).
        let reachable = preds
            .iter()
            .filter(|&&p| tree.idom[p as usize] != NONE)
            .count();

        let is_entry = tree.idom[node as usize] == node;

        // A join point has 2+ reachable predecessors. The entry with one
        // recorded predecessor is also a join (implicit edge from outside).
        if reachable < 2 && !(is_entry && reachable == 1) {
            continue;
        }

        let stop = if is_entry {
            NONE
        } else {
            tree.idom[node as usize]
        };

        for &pred in preds {
            if tree.idom[pred as usize] == NONE {
                continue;
            }
            let mut runner = pred;
            while runner != stop {
                let frontier = &mut result[runner as usize];
                // Avoid duplicates — frontiers are built in RPO order so the
                // last entry is a sufficient duplicate check.
                if frontier.last() != Some(&node) {
                    frontier.push(node);
                }
                if tree.idom[runner as usize] == runner {
                    break;
                }
                runner = tree.idom[runner as usize];
            }
        }
    }

    result
}

/// Build predecessor lists from successor lists.
pub fn predecessors_from_successors(successors: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut result = vec![Vec::new(); successors.len()];
    for (node, edges) in successors.iter().enumerate() {
        for &target in edges {
            if (target as usize) < result.len()
                && !result[target as usize].contains(&(node as u32))
            {
                result[target as usize].push(node as u32);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpo_of_diamond() {
        //  0 -> {1, 2}, 1 -> 3, 2 -> 3
        let succ = vec![vec![1, 2], vec![3], vec![3], vec![]];
        let rpo = reverse_postorder(&succ, 0);
        assert_eq!(rpo[0], 0);
        assert!(rpo.contains(&1));
        assert!(rpo.contains(&2));
        assert_eq!(*rpo.last().unwrap(), 3);
    }

    #[test]
    fn diamond_dominators() {
        let succ = vec![vec![1, 2], vec![3], vec![3], vec![]];
        let pred = predecessors_from_successors(&succ);
        let tree = compute(&succ, &pred, 0);
        assert_eq!(tree.idom[0], 0);
        assert_eq!(tree.idom[1], 0);
        assert_eq!(tree.idom[2], 0);
        assert_eq!(tree.idom[3], 0);
        assert!(tree.dominates(0, 3));
        assert!(!tree.dominates(1, 3));
        assert!(!tree.dominates(2, 3));
    }

    #[test]
    fn diamond_loop_frontiers() {
        // 0 -> 1 -> {2, 3} -> 4 -> 1, 4 -> 5; node 6 unreachable
        let succ = vec![
            vec![1],
            vec![2, 3],
            vec![4],
            vec![4],
            vec![1, 5],
            vec![],
            vec![5],
        ];
        let pred = predecessors_from_successors(&succ);
        let tree = compute(&succ, &pred, 0);
        assert_eq!(tree.idom[1], 0);
        assert_eq!(tree.idom[2], 1);
        assert_eq!(tree.idom[3], 1);
        assert_eq!(tree.idom[4], 1);
        assert_eq!(tree.idom[5], 4);
        assert_eq!(tree.idom[6], NONE);

        let df = frontiers(&tree, &pred);
        assert_eq!(df[2], [4]);
        assert_eq!(df[3], [4]);
        assert_eq!(df[4], [1]);
        assert!(df[0].is_empty());
        assert!(df[5].is_empty());
    }

    #[test]
    fn self_loop_entry_frontier() {
        let succ = vec![vec![0]];
        let pred = predecessors_from_successors(&succ);
        let tree = compute(&succ, &pred, 0);
        let df = frontiers(&tree, &pred);
        assert_eq!(df[0], [0]);
    }

    #[test]
    fn empty_graph() {
        let succ: Vec<Vec<u32>> = vec![];
        let pred = predecessors_from_successors(&succ);
        let tree = compute(&succ, &pred, 0);
        assert!(tree.rpo.is_empty());
    }
}
