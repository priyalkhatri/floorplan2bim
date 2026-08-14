"""Turn a 1-pixel-wide skeleton into a graph of polylines.

This is the bridge from raster to vector. The skeleton of the wall mask is a
pixel set; what we want is a set of centreline polylines that meet at shared
nodes. The procedure:

1. Classify every skeleton pixel by its 8-neighbour count.
   ``deg == 1`` is an endpoint, ``deg == 2`` is interior, ``deg >= 3`` is a junction.
2. Junction pixels touching each other form one logical node (a skeleton
   junction is usually a 2-4 pixel clump, not a single pixel).
3. Walk every ``deg == 2`` run between nodes to produce a polyline.
4. Any component that is a pure cycle (a closed loop with no junction, e.g. a
   room ring drawn as one rectangle) has no node at all, so we cut it at an
   arbitrary but *deterministic* pixel - the lexicographically smallest - to
   turn it into a walkable chain.

Determinism matters here: everything is iterated in sorted order so the same
mask always produces the same chains in the same order, which is what makes the
whole pipeline reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.morphology import skeletonize

Pixel = tuple[int, int]  # (row, col)

_NEIGHBOURS: tuple[Pixel, ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


@dataclass
class Chain:
    """A polyline of skeleton pixels running between two nodes."""

    pixels: list[Pixel]
    node_a: int
    node_b: int

    @property
    def length_px(self) -> float:
        total = 0.0
        for (r1, c1), (r2, c2) in zip(self.pixels, self.pixels[1:]):
            total += ((r2 - r1) ** 2 + (c2 - c1) ** 2) ** 0.5
        return total


@dataclass
class SkeletonGraph:
    nodes: list[tuple[float, float]]  # (row, col) centroid of each node cluster
    chains: list[Chain]


def build_skeleton_graph(mask: np.ndarray) -> SkeletonGraph:
    """Skeletonise ``mask`` (non-zero = foreground) and extract its graph."""
    skel = skeletonize(mask > 0)
    pixels = {(int(r), int(c)) for r, c in zip(*np.nonzero(skel))}
    if not pixels:
        return SkeletonGraph(nodes=[], chains=[])

    adjacency = {p: _neighbours(p, pixels) for p in pixels}
    degrees = {p: len(n) for p, n in adjacency.items()}

    node_pixels = {p for p, d in degrees.items() if d != 2}
    node_of_pixel: dict[Pixel, int] = {}
    nodes: list[tuple[float, float]] = []

    # -- cluster touching node pixels into single nodes -------------------- #
    for pixel in sorted(node_pixels):
        if pixel in node_of_pixel:
            continue
        index = len(nodes)
        cluster: list[Pixel] = []
        stack = [pixel]
        node_of_pixel[pixel] = index
        while stack:
            current = stack.pop()
            cluster.append(current)
            for nb in adjacency[current]:
                if nb in node_pixels and nb not in node_of_pixel:
                    node_of_pixel[nb] = index
                    stack.append(nb)
        nodes.append(
            (sum(p[0] for p in cluster) / len(cluster), sum(p[1] for p in cluster) / len(cluster))
        )

    # -- walk chains out of every node ------------------------------------- #
    chains: list[Chain] = []
    visited_edges: set[frozenset[Pixel]] = set()

    for pixel in sorted(node_of_pixel, key=lambda p: (node_of_pixel[p], p)):
        start_node = node_of_pixel[pixel]
        for first in sorted(adjacency[pixel]):
            edge = frozenset((pixel, first))
            if edge in visited_edges:
                continue
            path = [pixel]
            prev, current = pixel, first
            visited_edges.add(edge)
            while True:
                path.append(current)
                if current in node_of_pixel:
                    break
                nxt = next((n for n in sorted(adjacency[current]) if n != prev), None)
                if nxt is None:
                    break
                visited_edges.add(frozenset((current, nxt)))
                prev, current = current, nxt
            end_node = node_of_pixel.get(current, start_node)
            if len(path) >= 2:
                chains.append(Chain(pixels=path, node_a=start_node, node_b=end_node))

    # -- handle pure cycles (components with no node at all) --------------- #
    #
    # A component with no degree-1 or degree-3+ pixel is a closed loop - a room
    # ring drawn as one unbroken rectangle. It has no natural place to start, so
    # we cut it at its lexicographically smallest pixel (deterministic).
    #
    # The guard below is not theoretical: a single isolated pixel has degree 0,
    # so it is *not* a node under the `deg != 2` test either, lands here, and
    # indexing its empty neighbour list crashed the whole conversion on the first
    # real plan we tried. Speckle produces these constantly.
    covered = {p for chain in chains for p in chain.pixels}
    remaining = sorted(pixels - covered)
    while remaining:
        seed = remaining[0]
        component = _flood(seed, adjacency)
        if len(component) >= 3 and all(adjacency[p] for p in component):
            cut = min(component)
            index = len(nodes)
            nodes.append((float(cut[0]), float(cut[1])))
            loop = _walk_cycle(cut, adjacency)
            if len(loop) >= 3:
                chains.append(Chain(pixels=loop, node_a=index, node_b=index))
        remaining = sorted(set(remaining) - component)

    return SkeletonGraph(nodes=nodes, chains=chains)


# --------------------------------------------------------------------------- #
def _neighbours(p: Pixel, pixels: set[Pixel]) -> list[Pixel]:
    r, c = p
    return [(r + dr, c + dc) for dr, dc in _NEIGHBOURS if (r + dr, c + dc) in pixels]


def _flood(seed: Pixel, adjacency: dict[Pixel, list[Pixel]]) -> set[Pixel]:
    seen = {seed}
    stack = [seed]
    while stack:
        current = stack.pop()
        for nb in adjacency[current]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return seen


def _walk_cycle(start: Pixel, adjacency: dict[Pixel, list[Pixel]]) -> list[Pixel]:
    """Walk a closed loop once, returning to the start."""
    neighbours = sorted(adjacency.get(start, ()))
    if not neighbours:
        return []
    path = [start]
    prev = start
    current = neighbours[0]
    guard = 0
    limit = len(adjacency) + 8
    while current != start and guard < limit:
        path.append(current)
        nxt = next((n for n in sorted(adjacency[current]) if n != prev), None)
        if nxt is None:
            break
        prev, current = current, nxt
        guard += 1
    path.append(start)
    return path


def prune_short_spurs(graph: SkeletonGraph, min_length_px: float) -> SkeletonGraph:
    """Remove dangling chains shorter than ``min_length_px``.

    Skeletonisation grows a short whisker wherever a wall end is not perfectly
    square, and every whisker would otherwise become a phantom stub wall.
    A chain is a spur only if one of its endpoints has degree 1 in the *chain*
    graph, so a short wall between two real junctions is never removed.
    """
    degree: dict[int, int] = {}
    for chain in graph.chains:
        degree[chain.node_a] = degree.get(chain.node_a, 0) + 1
        degree[chain.node_b] = degree.get(chain.node_b, 0) + 1

    kept = [
        chain
        for chain in graph.chains
        if not (
            chain.length_px < min_length_px
            and (degree.get(chain.node_a, 0) == 1 or degree.get(chain.node_b, 0) == 1)
        )
    ]
    return SkeletonGraph(nodes=graph.nodes, chains=kept)
