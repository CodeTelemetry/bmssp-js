import { describe, test, expect, jest } from "@jest/globals";
import { BMSSP, Graph, dijkstra } from "../index.mjs";
import { makeRng, sparseRandom, grid } from "../benchmarks/generators.mjs";
import { edgesOf } from "./helpers.mjs";

// #222 — kShortestPaths(source, target, k): Yen's algorithm on the BMSSP
// engine.
//
// Ground truth is an independent oracle that shares no code with the engine:
// enumerate the loopless paths by depth-first search and sort them in the
// documented order. Every random check carries its seed, so a red run is
// reproducible. FUZZ_ROUNDS multiplies the random round counts, as in
// fuzz.test.mjs:
//   FUZZ_ROUNDS=25 npm test -- test/kShortestPaths.test.mjs

const ROUNDS = Math.max(1, Math.floor(Number(process.env.FUZZ_ROUNDS) || 1));
const FUZZ_TIMEOUT = 120_000;

// The example of Yen's algorithm on Wikipedia, with C..H numbered 0..5
const YEN = [
  [0, 1, 3],
  [0, 2, 2],
  [1, 3, 4],
  [2, 1, 1],
  [2, 3, 2],
  [2, 4, 3],
  [3, 4, 2],
  [3, 5, 1],
  [4, 5, 2],
];

// Its seven loopless paths from 0 to 5, by hand. The three of length 8 show
// the tie-break: fewer edges first, then the smaller ID before the target.
const YEN_PATHS = [
  { path: [0, 2, 3, 5], distance: 5 },
  { path: [0, 2, 4, 5], distance: 7 },
  { path: [0, 1, 3, 5], distance: 8 },
  { path: [0, 2, 1, 3, 5], distance: 8 },
  { path: [0, 2, 3, 4, 5], distance: 8 },
  { path: [0, 1, 3, 4, 5], distance: 11 },
  { path: [0, 2, 1, 3, 4, 5], distance: 11 },
];

// The documented order: distance, then number of edges, then node IDs read
// from the target backwards.
function byCanonicalOrder(a, b) {
  if (a.distance !== b.distance) return a.distance - b.distance;
  if (a.path.length !== b.path.length) return a.path.length - b.path.length;
  const [x, y] = [a, b].map(({ path }) => [...path].reverse());
  const differs = x.findIndex((id, i) => id !== y[i]);
  return x[differs] - y[differs];
}

// from -> Map(to -> weight), keeping the cheapest of parallel edges
function cheapestEdges(edges) {
  const cheapest = new Map();
  for (const [from, to, weight] of edges) {
    if (!cheapest.has(from)) cheapest.set(from, new Map());
    const row = cheapest.get(from);
    row.set(to, Math.min(weight, row.get(to) ?? Infinity));
  }
  return cheapest;
}

// Oracle: every loopless path from source to target that is not longer than
// `limit`. Without a limit this enumerates everything; with one, the exact
// distances to the target (Dijkstra on the reversed graph) cut the branches
// that cannot make it, which keeps larger graphs feasible.
function allPaths(edges, source, target, limit = Infinity) {
  const cheapest = cheapestEdges(edges);
  const nodeIDs = new Set(edges.flatMap(([from, to]) => [from, to]));
  const reversed = edges.map(([from, to, weight]) => [to, from, weight]);
  const toTarget =
    limit === Infinity ? new Map() : dijkstra(reversed, nodeIDs, target);
  const found = [];
  const walk = (path, distance) => {
    const node = path.at(-1);
    if (node === target) {
      found.push({ path, distance });
      return;
    }
    for (const [to, weight] of cheapest.get(node) ?? []) {
      const next = distance + weight;
      if (path.includes(to) || next + (toTarget.get(to) ?? 0) > limit) continue;
      walk([...path, to], next);
    }
  };
  walk([source], 0);
  return found.sort(byCanonicalOrder);
}

function pick(rng, items) {
  return items[Math.floor(rng() * items.length)];
}

// Seeded Fisher-Yates shuffle (copy)
function shuffled(items, rng) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

// Small random multigraph over unevenly spaced IDs. Self-loops, parallel
// edges, isolated nodes and unreachable targets all occur.
function randomCase(rng, weight) {
  const ids = [-7, -1.5, 0, 2, 3, 10, 64].slice(0, 3 + Math.floor(rng() * 5));
  const edges = [];
  const edgeCount = Math.floor(rng() * 6 * ids.length);
  for (let i = 0; i < edgeCount; i += 1) {
    edges.push([pick(rng, ids), pick(rng, ids), weight(rng)]);
  }
  const graph = new Graph();
  for (const id of ids) graph.addVertex(id);
  for (const edge of edges) graph.addEdge(...edge);
  const [source, target] = shuffled(ids, rng);
  return { graph, edges, source, target };
}

describe("#222 kShortestPaths on known graphs", () => {
  test("returns the seven loopless paths of Yen's example in order", () => {
    const g = new BMSSP(YEN);
    expect(allPaths(YEN, 0, 5)).toEqual(YEN_PATHS);
    for (let k = 1; k <= 7; k += 1) {
      expect(g.kShortestPaths(0, 5, k)).toEqual(YEN_PATHS.slice(0, k));
    }
  });

  test("returns every loopless path when k is larger than their number", () => {
    const g = new BMSSP(YEN);
    expect(g.kShortestPaths(0, 5, 8)).toEqual(YEN_PATHS);
    expect(g.kShortestPaths(0, 5, Number.MAX_SAFE_INTEGER)).toEqual(YEN_PATHS);
  });

  test("breaks ties by edge count, then by node ID from the target back", () => {
    const g = new BMSSP([
      [0, 1, 1],
      [1, 5, 1],
      [5, 9, 1],
      [0, 2, 1],
      [2, 4, 1],
      [4, 9, 1],
      [0, 7, 2],
      [7, 9, 1],
    ]);
    const paths = [
      { path: [0, 7, 9], distance: 3 },
      { path: [0, 2, 4, 9], distance: 3 }, // 4 < 5, although 2 > 1
      { path: [0, 1, 5, 9], distance: 3 },
    ];
    expect(g.kShortestPaths(0, 9, 3)).toEqual(paths);
    expect(g.kShortestPaths(0, 9, 2)).toEqual(paths.slice(0, 2));
  });

  test("stays loopless around a zero-weight cycle", () => {
    const g = new BMSSP([
      [0, 1, 0],
      [1, 0, 0],
      [1, 2, 0],
      [2, 1, 0],
      [0, 2, 0],
    ]);
    expect(g.kShortestPaths(0, 2, 5)).toEqual([
      { path: [0, 2], distance: 0 },
      { path: [0, 1, 2], distance: 0 },
    ]);
  });

  test("counts parallel edges as one path and ignores self-loops", () => {
    const g = new BMSSP([
      [0, 1, 5],
      [0, 1, 3],
      [0, 1, 3],
      [1, 1, 0],
      [1, 2, 1],
      [0, 2, 10],
      [0, 2, 12],
    ]);
    expect(g.kShortestPaths(0, 2, 5)).toEqual([
      { path: [0, 1, 2], distance: 4 },
      { path: [0, 2], distance: 10 },
    ]);
  });

  test("follows edge direction; an undirected graph needs both directions", () => {
    const triangle = [
      [0, 1, 1],
      [2, 1, 1],
      [2, 0, 5],
    ];
    const reversed = triangle.map(([from, to, weight]) => [to, from, weight]);
    expect(new BMSSP(triangle).kShortestPaths(0, 2, 3)).toEqual([]);
    expect(
      new BMSSP([...triangle, ...reversed]).kShortestPaths(0, 2, 3),
    ).toEqual([
      { path: [0, 1, 2], distance: 2 },
      { path: [0, 2], distance: 5 },
    ]);
  });

  test("adds inexact weights from the source on, like a plain run", () => {
    const g = new BMSSP([
      [0, 1, 0.1],
      [1, 3, 0.1],
      [1, 2, 0.2],
      [2, 3, 0.3],
    ]);
    const [, second] = g.kShortestPaths(0, 3, 2);
    expect(second.path).toEqual([0, 1, 2, 3]);
    expect(second.distance).toBe(0.1 + 0.2 + 0.3);
    expect(second.distance).not.toBe(0.1 + (0.2 + 0.3));
  });

  test("leaves out a path whose length overflows, like a plain run", () => {
    const g = new BMSSP([
      [0, 1, 1e308],
      [1, 2, 1e308],
      [0, 2, 1],
    ]);
    expect(g.kShortestPaths(0, 2, 2)).toEqual([{ path: [0, 2], distance: 1 }]);
  });
});

describe("#222 kShortestPaths input cases", () => {
  test("source === target gives only the one-node path, even on a cycle", () => {
    const g = new BMSSP([
      [0, 1, 0],
      [1, 0, 0],
      [0, 0, 0],
    ]);
    expect(g.kShortestPaths(0, 0, 3)).toEqual([{ path: [0], distance: 0 }]);
  });

  test("an unreachable target gives no paths", () => {
    const g = new BMSSP(new Graph().addEdge(0, 1, 1).addVertex(7));
    expect(g.kShortestPaths(1, 0, 3)).toEqual([]);
    expect(g.kShortestPaths(0, 7, 3)).toEqual([]);
    expect(g.kShortestPaths(7, 0, 3)).toEqual([]);
    expect(g.kShortestPaths(7, 7, 3)).toEqual([{ path: [7], distance: 0 }]);
  });

  test("rejects a source or target outside the graph", () => {
    const g = new BMSSP(YEN);
    for (const id of [99, "0", undefined, null, NaN]) {
      expect(() => g.kShortestPaths(id, 5, 1)).toThrow(
        "Start node not found in the graph",
      );
      expect(() => g.kShortestPaths(0, id, 1)).toThrow(
        "Target node not found in the graph",
      );
    }
    expect(() => new BMSSP([]).kShortestPaths(0, 0, 1)).toThrow(
      "Start node not found in the graph",
    );
  });

  test("rejects a k that is not a positive integer", () => {
    const g = new BMSSP(YEN);
    for (const k of [0, -1, 1.5, NaN, Infinity, "3", 3n, null, undefined]) {
      expect(() => g.kShortestPaths(0, 5, k)).toThrow(
        "k must be a positive integer",
      );
    }
  });

  test("leaves the instance and its latest results untouched", () => {
    const g = new BMSSP(YEN);
    g.calculateShortestPaths(2);
    const snapshot = () => ({
      shortestPaths: [...g.shortestPaths],
      hops: [...g.hops],
      preds: [...g.preds],
      nodeIDs: [...g.nodeIDs],
      edges: edgesOf(g),
      labels: Object.values(g.labels).map((label) => [...label]),
    });
    const before = snapshot();
    const paths = g.kShortestPaths(0, 5, 7);
    expect(snapshot()).toEqual(before);
    expect(g.reconstructPath(5)).toEqual([2, 3, 5]);

    // The result belongs to the caller: changing it affects nothing else
    paths[0].path.push(42);
    paths.pop();
    expect(g.kShortestPaths(0, 5, 7)).toEqual(YEN_PATHS);
  });
});

describe("#222 kShortestPaths cost", () => {
  test("searches new spur nodes only, bounded once k paths are known", () => {
    const search = jest.spyOn(BMSSP.prototype, "calculateShortestPathsFrom");
    new BMSSP(YEN).kShortestPaths(0, 5, 3);
    const bounds = search.mock.calls.map(([, { bound }]) => bound);
    search.mockRestore();
    // One search for the first path, three for its spur nodes 0, 2 and 3, and
    // two for the second path, [0, 2, 4, 5], which left the first at node 2.
    // The first three find lengths 5, 8 and 7, so the others stop at 8.
    expect(bounds).toHaveLength(1 + 3 + 2);
    expect(bounds.slice(0, 3)).toEqual([Infinity, Infinity, Infinity]);
    for (const bound of bounds.slice(3)) expect(bound).toBeCloseTo(8, 9);
  });
});

describe("#222 kShortestPaths vs. the enumeration oracle", () => {
  const WEIGHTS = [
    ["ties, weights 0-2", (rng) => Math.floor(rng() * 3)],
    ["all weights zero", () => 0],
    ["integers up to 1e6", (rng) => 1 + Math.floor(rng() * 1e6)],
    ["eighths", (rng) => Math.floor(rng() * 16) / 8],
    ["inexact floats", (rng) => rng()],
  ];

  test.each(WEIGHTS)(
    "small random multigraphs, every path: %s",
    (name, weight) => {
      let severalPaths = 0;
      for (let round = 0; round < 300 * ROUNDS; round += 1) {
        const seed = 222_000 + round;
        const { graph, edges, source, target } = randomCase(
          makeRng(seed),
          weight,
        );
        const expected = allPaths(edges, source, target);
        const g = new BMSSP(graph);
        const total = expected.length;
        for (const k of [1, 2, 3, 5, total, total + 1]) {
          if (k === 0) continue;
          const paths = g.kShortestPaths(source, target, k);
          expect({ seed, k, paths }).toEqual({
            seed,
            k,
            paths: expected.slice(0, k),
          });
        }
        if (total > 1) severalPaths += 1;
      }
      // Guard against a vacuous run: many graphs must have a real choice
      expect(severalPaths).toBeGreaterThan(75 * ROUNDS);
    },
    FUZZ_TIMEOUT,
  );

  test(
    "larger graphs: the ten shortest paths, with and without ties",
    () => {
      for (let round = 0; round < 12 * ROUNDS; round += 1) {
        const seed = 222_500 + round;
        const rng = makeRng(seed);
        let edges =
          round % 2 === 0 ? sparseRandom(300, 3, seed) : grid(10, seed);
        if (round % 4 > 1) {
          edges = edges.map(([from, to]) => [from, to, Math.floor(rng() * 10)]);
        }
        const g = new BMSSP(edges);
        // The farthest node the source reaches
        const [[target]] = [...dijkstra(edges, g.nodeIDs, 0)]
          .filter(([, distance]) => distance < Infinity)
          .sort((a, b) => b[1] - a[1]);
        const paths = g.kShortestPaths(0, target, 10);
        expect({ seed, found: paths.length }).toEqual({ seed, found: 10 });
        const expected = allPaths(edges, 0, target, paths[9].distance);
        expect({ seed, paths }).toEqual({
          seed,
          paths: expected.slice(0, 10),
        });
      }
    },
    FUZZ_TIMEOUT,
  );
});

describe("#222 kShortestPaths properties where enumeration is infeasible", () => {
  // Weights 0-2 on graphs of up to 900 nodes: far too many equal paths to
  // list, so check the contract itself
  const CASES = [
    ["sparse", sparseRandom(900, 3, 222_601)],
    ["grid", grid(18, 222_602)],
  ].map(([name, edges], i) => {
    const rng = makeRng(222_610 + i);
    return [name, edges.map(([u, v]) => [u, v, Math.floor(rng() * 3)])];
  });

  test.each(CASES)("%s: valid, loopless, distinct and ordered", (_, edges) => {
    const g = new BMSSP(edges);
    const target = g.nodeIDs.size - 1;
    const cheapest = cheapestEdges(edges);
    const paths = g.kShortestPaths(0, target, 20);
    expect(paths).toHaveLength(20);
    paths.forEach(({ path, distance }, i) => {
      expect(path[0]).toBe(0);
      expect(path.at(-1)).toBe(target);
      expect(new Set(path).size).toBe(path.length);
      let length = 0;
      for (let j = 1; j < path.length; j += 1) {
        length += cheapest.get(path[j - 1]).get(path[j]);
      }
      expect(distance).toBe(length);
      // Strictly ascending in the documented order, so no path repeats
      if (i > 0) {
        expect(byCanonicalOrder(paths[i - 1], paths[i])).toBeLessThan(0);
      }
    });
  });

  test.each(CASES)("%s: starts with the engine's own path", (_, edges) => {
    const g = new BMSSP(edges);
    const target = g.nodeIDs.size - 1;
    g.calculateShortestPaths(0);
    expect(g.kShortestPaths(0, target, 1)).toEqual([
      {
        path: g.reconstructPath(target),
        distance: g.shortestPaths.get(target),
      },
    ]);
  });

  test.each(CASES)("%s: a smaller k gives a prefix", (_, edges) => {
    const g = new BMSSP(edges);
    const target = g.nodeIDs.size - 1;
    const paths = g.kShortestPaths(0, target, 12);
    for (let k = 1; k < 12; k += 1) {
      expect(g.kShortestPaths(0, target, k)).toEqual(paths.slice(0, k));
    }
  });

  test.each(CASES)("%s: the order of the edges is irrelevant", (_, edges) => {
    const target = new BMSSP(edges).nodeIDs.size - 1;
    const paths = new BMSSP(edges).kShortestPaths(0, target, 10);
    for (const seed of [222_621, 222_622, 222_623]) {
      const g = new BMSSP(shuffled(edges, makeRng(seed)));
      expect({ seed, paths: g.kShortestPaths(0, target, 10) }).toEqual({
        seed,
        paths,
      });
    }
  });
});
