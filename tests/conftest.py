import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("tests", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

# fits run inline in tests (fast, ordered); test_select covers the parallel runner explicitly
os.environ.setdefault("KT_JOBS", "1")
# window / shared-array cache in a throwaway dir, never data/cache
os.environ.setdefault("KT_CACHE", tempfile.mkdtemp(prefix="kt-cache-"))
