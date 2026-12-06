import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("RLGENAI_SKIP_APP", "1")  # never load a model at import time in tests
