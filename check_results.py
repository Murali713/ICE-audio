"""Compare results/ with the values of the paper in reference_results/.

    python check_results.py [relative tolerance]     (default 0.02)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
tolerance = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
failed = False
for reference in sorted((ROOT / "reference_results").rglob("*")):
    if not reference.is_file():
        continue
    name = reference.relative_to(ROOT / "reference_results")
    path = ROOT / "results" / name
    if not path.exists():
        print(f"{str(name):34s} not computed")
        failed = True
        continue
    if reference.suffix != ".csv":
        same = reference.read_text() == path.read_text()
        failed |= not same
        print(f"{str(name):34s} {'ok' if same else 'DIFFERENT'}")
        continue
    a, b = pd.read_csv(reference), pd.read_csv(path)
    same, difference = a.shape == b.shape and list(a.columns) == list(b.columns), 0.0
    if same:
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
                u, v = a[c].to_numpy(float), b[c].to_numpy(float)
                same &= bool((np.isnan(u) == np.isnan(v)).all())
                if np.isfinite(u).any():
                    difference = max(difference, np.nanmax(np.abs(u - v)) / (np.nanmean(np.abs(u)) or 1.0))
            else:
                same &= bool((a[c].astype(str) == b[c].astype(str)).all())
    ok = same and difference <= tolerance
    failed |= not ok
    print(f"{str(name):34s} {'ok' if ok else 'DIFFERENT'}   largest difference / mean value = {difference:.1e}")
sys.exit(failed)
