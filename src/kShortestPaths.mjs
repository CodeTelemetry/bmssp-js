import { MinHeap } from "./heap.mjs";

/**
 * Canonical order of two paths with the same endpoints: the composite
 * [length, hops, id] key of tieBreak.mjs, with its id component widened to the
 * whole node sequence, compared from the target back to the source. The path
 * the engine's canonical predecessors spell out is the minimum of this order.
 * @param {{ path: number[], distance: number }} a
 * @param {{ path: number[], distance: number }} b
 * @returns {number} Negative when a comes first, positive when b does
 */
function comparePaths(a, b) {
  if (a.distance !== b.distance) return a.distance - b.distance;
  if (a.path.length !== b.path.length) return a.path.length - b.path.length;
  let i = a.path.length - 1;
  while (i > 0 && a.path[i] === b.path[i]) i -= 1;
  return a.path[i] - b.path[i];
}

/**
 * The k shortest loopless paths (#222): Yen's algorithm with Lawler's rule,
 * running every search on the BMSSP engine.
 *
 * Any path other than the shortest one follows an already returned path up to
 * some SPUR NODE and leaves it there. So each returned path is expanded at its
 * spur nodes: keep the path up to the spur node (the ROOT), remove the edges
 * already taken from that root, remove the root's other nodes so the rest
 * cannot loop back, and let the engine find the shortest way to the target.
 * Those results are the candidates; the best one is the next path.
 *
 * - Lawler's rule: a path is only expanded from the spur node where it left its
 *   parent onwards. Earlier roots belong to the parent, which already covers
 *   them. Every search therefore looks at paths no other search looks at, and
 *   the candidates never contain duplicates.
 * - Removal: an edge of weight Infinity never wins a relaxation, so writing
 *   Infinity into the CSR weights removes an edge without rebuilding the graph.
 *   Removing a node's outgoing edges is enough to keep it off every path.
 * - Same sums as a plain run: a search starts at the root's length instead of
 *   0, so each distance is added up from the source on, with the same rounding
 *   as in calculateShortestPaths().
 * - Bound: once k paths are known, nothing longer than the worst of the k best
 *   can be returned. That length bounds the search (the paper's B).
 *
 * At most 1 + (k - 1)(n - 1) searches, each one BMSSP run plus its O(n) reset.
 *
 * @param {import("./bmssp.mjs").BMSSP} engine - A private instance: its edge
 *   weights and result Maps are overwritten
 * @param {number} source - A node in the graph
 * @param {number} target - A node in the graph
 * @param {number} k - Maximum number of paths, a positive integer
 * @returns {Array<{ path: number[], distance: number }>} In canonical order;
 *   fewer than k entries when the graph has fewer loopless paths
 */
function kShortestPaths(engine, source, target, k) {
  const { offsets, targets, weights } = engine.csr;
  const originalWeights = weights.slice();
  const results = [];
  const candidates = new MinHeap(comparePaths);
  // The k smallest distances found so far, the largest of them on top
  const kBest = new MinHeap((a, b) => b - a);

  // Complete the root path[0..i] and file the result as a candidate.
  // distances[j] is the length up to path[j]; `taken` holds the next nodes
  // whose edges are removed at path[i].
  const search = (path, distances, i, taken) => {
    const cutoff = kBest.size < k ? Infinity : kBest.peekMin().value;
    // The engine's bound is strict: step just above the cutoff to keep ties
    const bound = cutoff * (1 + Number.EPSILON) + Number.MIN_VALUE;
    engine.calculateShortestPathsFrom([[path[i], distances[i]]], { bound });
    const spurPath = engine.reconstructPath(target);
    if (spurPath.length === 0) return;

    const distance = engine.shortestPaths.get(target);
    const candidate = {
      path: [...path.slice(0, i), ...spurPath],
      distance,
      distances: [
        ...distances.slice(0, i),
        ...spurPath.map((id) => engine.shortestPaths.get(id)),
      ],
      spurIndex: i,
      taken,
    };
    candidates.insert(candidate, candidate);
    kBest.insert(candidate, distance);
    if (kBest.size > k) kBest.extractMin();
  };

  search([source], [0], 0, new Set());
  while (!candidates.isEmpty()) {
    const { path, distance, distances, spurIndex, taken } =
      candidates.extractMin().key;
    results.push({ path, distance });
    if (results.length === k) break;

    weights.set(originalWeights);
    for (let i = 0; i < path.length - 1; i += 1) {
      const node = engine.indexOf.get(path[i]);
      const start = offsets[node];
      const end = offsets[node + 1];
      if (i >= spurIndex) {
        // Earlier paths took edges only from the root this path was found on.
        // Their set is not needed here again, so the new candidate keeps it.
        const removed = i === spurIndex ? taken : new Set();
        removed.add(path[i + 1]);
        for (let e = start; e < end; e += 1) {
          if (removed.has(engine.ids[targets[e]])) weights[e] = Infinity;
        }
        search(path, distances, i, removed);
      }
      // path[i] is part of every longer root: remove the node
      weights.fill(Infinity, start, end);
    }
  }
  return results;
}

export { kShortestPaths };
