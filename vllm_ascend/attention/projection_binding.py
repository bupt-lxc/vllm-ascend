# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Projection-reference binding helpers for attention implementations."""

from collections.abc import Mapping

from torch import nn

MLA_PROJECTION_NAMES = (
    "fused_qkv_a_proj",
    "q_b_proj",
    "q_proj",
    "kv_a_proj_with_mqa",
    "o_proj",
    "g_proj",
)

INDEXER_PROJECTION_NAMES = ("wq_b", "wk_weights_proj")


def rebind_mla_projections(impl: object, wrappers: Mapping[int, nn.Module]) -> None:
    """Refresh direct MLA/SFA references once after vLLM installs LoRA wrappers."""
    # The backend stores either q_proj or q_b_proj as q_proj. Match by identity
    # so aliases and gates attached later in model construction work as well.
    for name in MLA_PROJECTION_NAMES:
        projection = getattr(impl, name, None)
        if projection is not None and (wrapper := wrappers.get(id(projection))) is not None:
            setattr(impl, name, wrapper)


def rebind_indexer_projections(indexer: object, wrappers: Mapping[int, nn.Module]) -> None:
    """Refresh direct indexer wrapper and backend references after vLLM installs LoRA wrappers."""
    for target in (indexer, getattr(indexer, "impl", None)):
        if target is None:
            continue
        for name in INDEXER_PROJECTION_NAMES:
            projection = getattr(target, name, None)
            if projection is None:
                continue
            wrapper = wrappers.get(id(projection))
            if wrapper is not None and wrapper is not projection:
                setattr(target, name, wrapper)
