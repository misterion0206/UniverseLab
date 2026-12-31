"""Versioned exact counts for consecutive, unsampled grid states."""
from collections import deque
from itertools import pairwise

import numpy as np


def measure(frames, *, end):
    """Take a contiguous suffix through end. A partial 16-step window is missing."""
    tail = deque(frames, maxlen=17)
    if type(end) is not int or end < 0 or len(tail) != min(end + 1, 17):
        raise ValueError("Need every frame from max(0, end-16) through end")
    shape = tail[0].shape
    if not tail[0].size or len(shape) != 2 or any(a.shape != shape for a in tail):
        raise ValueError("Inconsistent grid")
    changes = [int(np.count_nonzero(a != b)) for a, b in pairwise(tail)]
    results = []
    for width in (1, 16):
        available = end >= width
        numerator = sum(changes[-width:]) if available else None
        denominator = int(tail[0].size) * width if available else None
        results.append(dict(metric=f"activity_{width}", version=1, end=end, transitions=width,
                            changed=numerator, denominator=denominator,
                            value=numerator / denominator if available else None,
                            missing=None if available else "insufficient-history"))
    return tuple(results)
