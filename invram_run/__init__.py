# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""`invram-run`: Free local single-GPU `.g8d` inference runner."""
from __future__ import annotations

import os

# Prevent CUDA allocator fragmentation OOMs on physical 12 GB GPUs (must be set before `import torch`).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.2.18rc1"

try:
    from invram_run._engine.serving.prefix_ring import (  # type: ignore
        PrefixHashRing,
        compute_prefix_match_len,
        hash_prefix_blocks,
    )
except ImportError:
    PrefixHashRing = None  # type: ignore
    compute_prefix_match_len = None  # type: ignore
    hash_prefix_blocks = None  # type: ignore

__all__ = [
    "__version__",
    "PrefixHashRing",
    "compute_prefix_match_len",
    "hash_prefix_blocks",
]
