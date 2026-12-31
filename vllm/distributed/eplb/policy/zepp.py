# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zepp expert placement for expert-parallel load balancing.

Replica counts follow greedy `argmax(load / replicas)`. Replicas of one
expert prefer distinct nodes. Leftover physical slots are filled so every
EPLB slot holds a logical expert. After the first placement, an intra-node
swap repairs a node whose busiest rank exceeds `1 + slack` times the node
mean, and the swap is kept when it moves no more slots than a full replan.

The load window is a global logical-expert histogram, so node affinity is
split evenly and the remainder is assigned to node 0. Routing then prefers a
replica on the local rank, then a replica on the same node. The per-step
`(1 +/- slack)` water-fill in the Zepp reference router needs a demand
all-gather on every MoE forward; this policy keeps that collective off the
steady-state path and routes from the committed placement.

Adapted from Zepp (https://github.com/andronius-yang/zepp).
"""

from __future__ import annotations

import heapq

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, EplbStats
from .default import DefaultEplbPolicy

SHARE_BITS = 20
ROUTER_SLACK = 0.25
SWAP_MAX_MOVES = 8


def _logical_loads(window: torch.Tensor) -> torch.Tensor:
    loads = window.detach().to(device="cpu", dtype=torch.float64)
    if loads.ndim == 3:
        loads = loads.sum(0)
    if loads.ndim != 2:
        raise ValueError(
            "expert load window must be [layers, experts] or [samples, layers, experts]"
        )
    return loads


def _replica_counts(
    load: np.ndarray, max_replicas: int, total_slots: int
) -> np.ndarray:
    num_experts = int(load.shape[0])
    if total_slots < num_experts:
        raise ValueError("fewer physical slots than logical experts")
    counts = np.ones(num_experts, dtype=np.int64)
    heap = [
        (-(int(load[expert]) << SHARE_BITS), expert) for expert in range(num_experts)
    ]
    heapq.heapify(heap)
    extra = total_slots - num_experts
    while extra > 0 and heap:
        _, expert = heapq.heappop(heap)
        if counts[expert] >= max_replicas:
            continue
        counts[expert] += 1
        extra -= 1
        if counts[expert] < max_replicas:
            share = (int(load[expert]) << SHARE_BITS) // int(counts[expert])
            heapq.heappush(heap, (-share, expert))
    return counts


def _assign_nodes(
    hist: np.ndarray,
    counts: np.ndarray,
    slots_per_node: int,
) -> np.ndarray:
    """`ion[expert, node]` with at most one replica of an expert per node."""
    num_nodes, num_experts = hist.shape
    load = hist.sum(0)
    share = (load << SHARE_BITS) // np.maximum(counts, 1)
    order = sorted(
        range(num_experts),
        key=lambda expert: (-int(share[expert]), expert),
    )
    free = [slots_per_node] * num_nodes
    node_load = [0] * num_nodes
    hosted: list[list[int]] = [[] for _ in range(num_experts)]
    for expert in order:
        for _ in range(int(counts[expert])):
            best_node = -1
            best_affinity = -1
            best_load = 0
            for node in range(num_nodes):
                if free[node] <= 0 or node in hosted[expert]:
                    continue
                affinity = int(hist[node, expert])
                if affinity > best_affinity or (
                    affinity == best_affinity
                    and (best_node < 0 or node_load[node] < best_load)
                ):
                    best_node = node
                    best_affinity = affinity
                    best_load = node_load[node]
            if best_node < 0:
                break
            hosted[expert].append(best_node)
            free[best_node] -= 1
            node_load[best_node] += int(share[expert])
    ion = np.zeros((num_experts, num_nodes), dtype=bool)
    for expert, nodes in enumerate(hosted):
        if not nodes:
            raise RuntimeError(f"logical expert {expert} received no replica")
        ion[expert, nodes] = True
    return ion


def _snake_ranks(
    ion: np.ndarray,
    load: np.ndarray,
    counts: np.ndarray,
    ranks_per_node: int,
) -> tuple[list[int], list[int]]:
    experts, nodes = np.nonzero(ion)
    share = (load << SHARE_BITS) // np.maximum(counts, 1)
    share_max = int(share.max()) + 2 if share.size else 2
    order_key = (nodes * share_max + (share_max - 1 - share[experts])) * ion.shape[
        0
    ] + experts
    order = np.argsort(order_key, kind="stable")
    placed_experts: list[int] = []
    placed_ranks: list[int] = []
    seen = [0] * int(ion.shape[1])
    for index in order.tolist():
        expert = int(experts[index])
        node = int(nodes[index])
        position = seen[node]
        seen[node] += 1
        lane = position % ranks_per_node
        if (position // ranks_per_node) % 2 == 1:
            lane = ranks_per_node - 1 - lane
        placed_experts.append(expert)
        placed_ranks.append(node * ranks_per_node + lane)
    return placed_experts, placed_ranks


def _fill_empty_slots(
    p2l: np.ndarray,
    load: np.ndarray,
    ranks: int,
    slots_per_rank: int,
    max_replicas: int,
) -> None:
    replica_count = np.bincount(p2l[p2l >= 0], minlength=load.shape[0])
    for rank in range(ranks):
        start = rank * slots_per_rank
        hosted = {
            int(expert) for expert in p2l[start : start + slots_per_rank] if expert >= 0
        }
        empty = [slot for slot in range(start, start + slots_per_rank) if p2l[slot] < 0]
        if not empty:
            continue
        candidates = sorted(
            range(load.shape[0]),
            key=lambda expert: (
                expert in hosted,
                replica_count[expert] >= max_replicas,
                -(int(load[expert]) / max(int(replica_count[expert]), 1)),
                expert,
            ),
        )
        for slot in empty:
            chosen = None
            for expert in candidates:
                if expert in hosted or replica_count[expert] >= max_replicas:
                    continue
                chosen = expert
                break
            if chosen is None:
                for expert in candidates:
                    if expert not in hosted:
                        chosen = expert
                        break
            if chosen is None:
                chosen = int(np.argmax(load))
            p2l[slot] = chosen
            hosted.add(chosen)
            replica_count[chosen] += 1


def solve_placement(
    hist: np.ndarray,
    ranks_per_node: int,
    slots_per_rank: int,
    max_replicas: int,
) -> np.ndarray:
    """Physical-to-logical map for one layer, shape `[ranks * slots]`."""
    num_nodes, num_experts = hist.shape
    ranks = num_nodes * ranks_per_node
    total_slots = ranks * slots_per_rank
    replica_cap = max(1, min(num_nodes, max_replicas, total_slots))
    load = hist.sum(0)
    counts = _replica_counts(load, replica_cap, total_slots)
    ion = _assign_nodes(hist, counts, ranks_per_node * slots_per_rank)
    realized = np.maximum(ion.sum(1), 1)
    experts, rank_ids = _snake_ranks(ion, load, realized, ranks_per_node)
    p2l = np.full(total_slots, -1, dtype=np.int64)
    occupied = [0] * ranks
    for expert, rank in zip(experts, rank_ids, strict=True):
        slot = occupied[rank]
        if slot >= slots_per_rank:
            continue
        p2l[rank * slots_per_rank + slot] = expert
        occupied[rank] += 1
    _fill_empty_slots(p2l, load, ranks, slots_per_rank, max(max_replicas, 1))
    if np.any(p2l < 0):
        raise RuntimeError("placement left an empty physical slot")
    return p2l


def _rank_loads(
    mapping: np.ndarray,
    load: np.ndarray,
    ranks: int,
    slots_per_rank: int,
) -> np.ndarray:
    counts = np.maximum(np.bincount(mapping[mapping >= 0], minlength=load.shape[0]), 1)
    safe = np.clip(mapping, 0, None)
    weight = np.where(mapping >= 0, load[safe] // counts[safe], 0)
    return weight.reshape(ranks, slots_per_rank).sum(1)


def _node_out_of_band(
    rank_load: np.ndarray, ranks_per_node: int, slack: float
) -> np.ndarray:
    loads = rank_load.reshape(-1, ranks_per_node)
    total = loads.sum(1)
    peak = loads.max(1)
    return peak.astype(np.float64) * ranks_per_node > (1.0 + slack) * total.astype(
        np.float64
    )


def swap_within_nodes(
    mapping: np.ndarray,
    load: np.ndarray,
    ranks_per_node: int,
    slots_per_rank: int,
    slack: float = ROUTER_SLACK,
    cap: int = SWAP_MAX_MOVES,
) -> np.ndarray | None:
    """Intra-node swaps, or `None` when every node is inside the band."""
    ranks = mapping.shape[0] // slots_per_rank
    current = mapping.astype(np.int64, copy=True)
    counts = np.maximum(np.bincount(current[current >= 0], minlength=load.shape[0]), 1)
    rank_load = _rank_loads(current, load, ranks, slots_per_rank)
    if not _node_out_of_band(rank_load, ranks_per_node, slack).any():
        return None
    original = current.copy()
    num_nodes = ranks // ranks_per_node
    for _ in range(32):
        node_loads = rank_load.reshape(num_nodes, ranks_per_node)
        order = np.argsort(-node_loads, axis=1, kind="stable")
        pairs = ranks_per_node // 2
        if pairs == 0:
            break
        moved = False
        out = _node_out_of_band(rank_load, ranks_per_node, slack)
        for node in range(num_nodes):
            if not out[node]:
                continue
            for pair in range(pairs):
                heavy = node * ranks_per_node + int(order[node, pair])
                light = node * ranks_per_node + int(
                    order[node, ranks_per_node - 1 - pair]
                )
                if rank_load[heavy] - rank_load[light] <= 1:
                    continue
                best = None
                best_gain = 0
                heavy_slots = range(
                    heavy * slots_per_rank, (heavy + 1) * slots_per_rank
                )
                light_slots = range(
                    light * slots_per_rank, (light + 1) * slots_per_rank
                )
                heavy_hosted = set(int(current[slot]) for slot in heavy_slots)
                light_hosted = set(int(current[slot]) for slot in light_slots)
                for heavy_slot in heavy_slots:
                    heavy_expert = int(current[heavy_slot])
                    if heavy_expert < 0 or heavy_expert in light_hosted:
                        continue
                    heavy_weight = int(load[heavy_expert] // counts[heavy_expert])
                    for light_slot in light_slots:
                        light_expert = int(current[light_slot])
                        if (
                            light_expert < 0
                            or light_expert in heavy_hosted
                            or light_expert == heavy_expert
                        ):
                            continue
                        light_weight = int(load[light_expert] // counts[light_expert])
                        if heavy_weight <= light_weight:
                            continue
                        new_heavy = rank_load[heavy] - heavy_weight + light_weight
                        new_light = rank_load[light] - light_weight + heavy_weight
                        gain = max(rank_load[heavy], rank_load[light]) - max(
                            new_heavy, new_light
                        )
                        if gain > best_gain:
                            best_gain = int(gain)
                            best = (heavy_slot, light_slot, heavy_expert, light_expert)
                if best is None:
                    continue
                heavy_slot, light_slot, heavy_expert, light_expert = best
                current[heavy_slot] = light_expert
                current[light_slot] = heavy_expert
                rank_load = _rank_loads(current, load, ranks, slots_per_rank)
                moved = True
        if not moved:
            break
        moved_slots = int(
            (current != original).reshape(ranks, slots_per_rank).sum(1).max()
        )
        if moved_slots > cap:
            return None
    if np.array_equal(current, original):
        return None
    return current


def locality_physical_ids(
    physical_to_logical: torch.Tensor,
    ep_rank: int,
    num_ranks: int,
    ranks_per_node: int,
    num_logical_experts: int,
) -> torch.Tensor:
    """Preferred physical replica of each logical expert on one EP rank.

    A replica on this rank wins, then a replica on the same node. `-1`
    means the rank hashes across every replica of that expert.

    Args:
        physical_to_logical: `[layers, physical]` or `[physical]`.
        ep_rank: This rank in the expert-parallel group.
        num_ranks: Expert-parallel size.
        ranks_per_node: Ranks that share a node.
        num_logical_experts: Logical expert count.

    Returns:
        `[layers, num_logical_experts]` physical ids, or a 1-D row when the
        input map is 1-D.

    """
    mapping = physical_to_logical.detach().to(device="cpu", dtype=torch.int64)
    per_layer = mapping.ndim == 1
    if per_layer:
        mapping = mapping.unsqueeze(0)
    if mapping.ndim != 2 or num_ranks < 1 or mapping.shape[1] % num_ranks:
        raise ValueError("physical map width must divide the expert-parallel size")
    if ranks_per_node < 1 or num_ranks % ranks_per_node:
        raise ValueError("ranks must divide evenly across nodes")
    slots_per_rank = mapping.shape[1] // num_ranks
    my_node = ep_rank // ranks_per_node
    preferred = torch.full(
        (mapping.shape[0], num_logical_experts), -1, dtype=torch.int64
    )
    tier = torch.full_like(preferred, 2)
    for slot in range(mapping.shape[1]):
        rank = slot // slots_per_rank
        if rank == ep_rank:
            slot_tier = 0
        elif rank // ranks_per_node == my_node:
            slot_tier = 1
        else:
            continue
        for layer in range(mapping.shape[0]):
            expert = int(mapping[layer, slot])
            if expert < 0 or expert >= num_logical_experts:
                continue
            if slot_tier < int(tier[layer, expert]):
                tier[layer, expert] = slot_tier
                preferred[layer, expert] = slot
    if per_layer:
        return preferred.squeeze(0)
    return preferred


class ZeppEplbPolicy(AbstractEplbPolicy):
    """Place replicas for node locality and repair imbalance with swaps."""

    gates_itself = True

    def __init__(self) -> None:
        self._placed = False

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loads = _logical_loads(stats.global_expert_load_window)
        num_layers, num_experts = loads.shape
        num_replicas = int(stats.num_replicas)
        num_ranks = int(stats.num_gpus)
        num_nodes = int(stats.num_nodes)
        if num_ranks < 1 or num_replicas < num_experts or num_replicas % num_ranks:
            raise ValueError(
                "Zepp requires equal rank capacity and at least one slot per expert"
            )
        if num_nodes < 1 or num_ranks % num_nodes:
            raise ValueError("Zepp requires ranks to divide evenly across nodes")
        slots_per_rank = num_replicas // num_ranks
        ranks_per_node = num_ranks // num_nodes
        max_replicas = num_replicas - num_experts + 1
        old = (
            None
            if old_global_expert_indices is None
            else old_global_expert_indices.detach().cpu().numpy()
        )
        if old is not None and old.shape != (num_layers, num_replicas):
            raise ValueError("current expert placement must be [layers, num_replicas]")
        placed = []
        for layer in range(num_layers):
            layer_load = loads[layer].clamp(min=0).round().to(torch.int64).numpy()
            hist = np.broadcast_to(
                layer_load // num_nodes, (num_nodes, num_experts)
            ).copy()
            hist[0] += layer_load - hist.sum(0)
            candidate = solve_placement(
                hist, ranks_per_node, slots_per_rank, max_replicas
            )
            if old is not None and self._placed:
                swapped = swap_within_nodes(
                    old[layer], layer_load, ranks_per_node, slots_per_rank
                )
                if (
                    swapped is None
                    and _node_out_of_band(
                        _rank_loads(old[layer], layer_load, num_ranks, slots_per_rank),
                        ranks_per_node,
                        ROUTER_SLACK,
                    ).any()
                ):
                    placed.append(candidate)
                    continue
                if swapped is None:
                    placed.append(old[layer].astype(np.int64, copy=True))
                    continue
                if int((old[layer] != swapped).sum()) <= int(
                    (old[layer] != candidate).sum()
                ):
                    placed.append(swapped)
                    continue
            placed.append(candidate)
        self._placed = True
        phy2log = np.stack(placed, axis=0)
        if old is not None:
            phy2log = DefaultEplbPolicy.preserve_intragpu_slots(phy2log, num_ranks, old)
        return torch.from_numpy(np.asarray(phy2log, dtype=np.int64))
