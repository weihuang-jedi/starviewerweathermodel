"""
models/graph.py
---------------
Graph helpers for the icosahedral mesh: horizontal edge loading, vertical
(level-to-level) edges, and the shared pentagon helpers used by the GNN, the
pentagon filter, the loss and the forecast runner. The 12 pentagons are always
nodes 0-11; validate_pentagon_latitudes() checks that a mesh honours this.
"""

import os
from typing import Optional, Union

import numpy as np
import torch

# An icosahedral mesh built by graph/build_icosahedral_mesh.py keeps the 12
# vertices of the base icosahedron as nodes 0-11 (subdivision only appends new
# midpoint nodes), so the pentagons are identified by index, not by degree.
NUM_PENTAGONS = 12

# |latitude| of the 12 icosahedron vertices in the mesh orientation used by
# build_icosahedral_mesh.py: (0, phi, +-1)-type vertices give 0, 31.7175 and
# 58.2825 degrees.
PENTAGON_ABS_LATITUDES = (0.0, 31.7175, 58.2825)
PENTAGON_LAT_TOLERANCE_DEG = 0.01

DeviceLike = Optional[Union[str, torch.device]]


def pentagon_indices(num_nodes: int, device: DeviceLike = None) -> torch.Tensor:
    """Return the node indices of the 12 pentagons (always 0..11) as a LongTensor."""
    if num_nodes < NUM_PENTAGONS:
        raise ValueError(
            f"[ERROR] An icosahedral mesh has at least {NUM_PENTAGONS} nodes; "
            f"got num_nodes={num_nodes}."
        )
    return torch.arange(NUM_PENTAGONS, dtype=torch.long, device=device)


def pentagon_mask(num_nodes: int, device: DeviceLike = None) -> torch.Tensor:
    """Return a BoolTensor [num_nodes] that is True on the 12 pentagon nodes."""
    mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    mask[pentagon_indices(num_nodes, device=device)] = True
    return mask


def validate_pentagon_latitudes(lats) -> None:
    """Check that nodes 0-11 sit at the icosahedron vertex latitudes.

    Raises ValueError if any of the first 12 nodes has |lat| outside
    {0, 31.7175, 58.2825} (within 0.01 deg), i.e. the mesh node ordering does
    not keep the 12 pentagons first and index-based pentagon handling would hit
    the wrong nodes.
    """
    lats = np.asarray(lats, dtype=np.float64).ravel()
    if lats.size < NUM_PENTAGONS:
        raise ValueError(
            f"[ERROR] Need at least {NUM_PENTAGONS} node latitudes to validate the "
            f"pentagon ordering; got {lats.size}."
        )
    abs_lat = np.abs(lats[:NUM_PENTAGONS])
    ref = np.asarray(PENTAGON_ABS_LATITUDES)
    dist = np.min(np.abs(abs_lat[:, np.newaxis] - ref[np.newaxis, :]), axis=1)
    bad = np.where(~(dist <= PENTAGON_LAT_TOLERANCE_DEG))[0]
    if bad.size:
        raise ValueError(
            "[ERROR] Mesh nodes 0-11 are not the 12 icosahedron pentagons: node(s) "
            f"{bad.tolist()} have latitude(s) {lats[bad].round(4).tolist()} (expected "
            f"|lat| in {list(PENTAGON_ABS_LATITUDES)} +- {PENTAGON_LAT_TOLERANCE_DEG} "
            "deg). Rebuild the mesh with graph/build_icosahedral_mesh.py so the "
            "original icosahedron vertices come first."
        )


def generate_or_load_edge_index(num_nodes: int, edge_file: str = "") -> torch.Tensor:
    """Loads existing edge connectivity or constructs a synthetic k-NN edge graph."""
    if edge_file and os.path.exists(edge_file):
        print(f"[GRAPH] Loading precomputed edge topology from '{edge_file}'...")
        edge_index = torch.load(edge_file, weights_only=True)
        if isinstance(edge_index, dict) and "edge_index" in edge_index:
            edge_index = edge_index["edge_index"]
        return edge_index.to(torch.long)

    print(
        f"[GRAPH] Generating synthetic icosahedral mesh graph for {num_nodes} nodes..."
    )
    phi = np.linspace(0, np.pi, int(np.sqrt(num_nodes)))
    theta = np.linspace(0, 2 * np.pi, int(np.sqrt(num_nodes)))
    phi_m, theta_m = np.meshgrid(phi, theta)

    x = np.sin(phi_m) * np.cos(theta_m)
    y = np.sin(phi_m) * np.sin(theta_m)
    z = np.cos(phi_m)
    coords = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T[:num_nodes]

    from scipy.spatial import cKDTree

    tree = cKDTree(coords)
    _, indices = tree.query(coords, k=7)

    src_list, dst_list = [], []
    for i, neighbors in enumerate(indices):
        for n in neighbors[1:]:
            src_list.append(i)
            dst_list.append(n)

    return torch.tensor([src_list, dst_list], dtype=torch.long)


def generate_vertical_edge_index(num_nodes: int, num_levels: int) -> torch.Tensor:
    """
    Generates bidirectional vertical edges for a 3D grid [Levels * Nodes].
    Connects (level k, node i) with (level k+1, node i).
    Returns edge_index of shape [2, 2 * num_nodes * (num_levels - 1)].
    """
    edges_src = []
    edges_dst = []

    for k in range(num_levels - 1):
        level_k_offset = k * num_nodes
        level_k_plus_1_offset = (k + 1) * num_nodes

        nodes_k = torch.arange(num_nodes, dtype=torch.long) + level_k_offset
        nodes_k_plus_1 = (
            torch.arange(num_nodes, dtype=torch.long) + level_k_plus_1_offset
        )

        # Upward edges (k -> k+1)
        edges_src.append(nodes_k)
        edges_dst.append(nodes_k_plus_1)

        # Downward edges (k+1 -> k)
        edges_src.append(nodes_k_plus_1)
        edges_dst.append(nodes_k)

    edge_index_vert = torch.stack([torch.cat(edges_src), torch.cat(edges_dst)], dim=0)

    return edge_index_vert
