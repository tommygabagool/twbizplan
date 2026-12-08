"""mythvid: turn an obscure myth into a 60-second vertical video.

Run an episode with:  python make_video.py episodes/<slug>
"""

import os
import sys
import time

__version__ = "0.1.0"

_T0 = time.time()


def log(msg: str) -> None:
    """Print a timestamped progress line (stderr, so stdout stays clean)."""
    print(f"[{time.time() - _T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def cache_root() -> str:
    """Shared cache for models and downloads (override with MYTHVID_CACHE)."""
    root = os.environ.get("MYTHVID_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "mythvid")
    os.makedirs(root, exist_ok=True)
    return root
