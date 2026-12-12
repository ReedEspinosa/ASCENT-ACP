"""Leave-one-flight-out residual patterns (ERROR_MODEL.md Sect. 6.1f).

For each flight, the group pattern is rebuilt from the other flights of its calibration group
(same source run and settings as the stored set), and saved as data/patterns/loo_<day>.npz.
A flight whose group has fewer than 30 other cycles gets no pattern at all (M2 has one flight;
M4 is 0916 plus 9 cycles). Use with POLNEPH_PATTERN_TAG='loo_{day}'.

python scripts/holdout_patterns.py [run_dir]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import calib, ingest, patterns  # noqa: E402

run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else patterns.OUT / "run_v4"
days = [d for d in ingest.seac4rs_days() if d != "20130808"]      # as the stored set (0808 is low quality)
for day in ingest.seac4rs_days():
    out = patterns.build([d for d in days if d != day], tag=f"loo_{day}", run_dir=run_dir)
    grp = calib.SEAC4RS_FLIGHT_GROUP[day]
    n = int(out.get(f"{grp}_ncycles", 0))
    print(f"{day} {grp}: pattern from {n} cycles of other flights" + ("" if n else "  -> none"))
