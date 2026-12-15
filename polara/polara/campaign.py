"""Campaign build: every PI-Neph flight -> humidified states -> per-cycle netCDF.

python -m polara.campaign <run_name> <out.nc> [--workers K] [--days D ...] [--force] [--water frh|dash]

The three steps of a product build, each run exactly as by hand (PLAN Sect. 11),
from the directory that holds this package:

    POLARA_OUT=<run_name> python -m polara.run <day>     for every PI-Neph flight day
    python -m polara.humidify output/<run_name>
    python -m polara.export output/<run_name> <out.nc>

A day whose output/<run_name>/seac4rs_<day>.npz exists is skipped unless --force,
so an interrupted build resumes where it stopped. The ``polara`` stage of
ASCENT_ACP.run calls this module.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from .humidify import HUM_PREFIX, WATER_DEFAULT

ROOT = Path(__file__).resolve().parents[1]


def _call(args, env):
    print("  $", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, "-m", *[str(a) for a in args]], cwd=ROOT, env=env, check=True)


def build(run_name, out_nc, workers=1, days=None, force=False, water=WATER_DEFAULT):
    """Run the three steps; return the path of the per-cycle file."""
    if not run_name:
        raise ValueError("a run name is needed (the directory of the run under output/)")
    from . import ingest
    days = list(days) if days else ingest.seac4rs_days()
    run_dir = ROOT / "output" / run_name
    env = dict(os.environ, POLARA_OUT=run_name)
    t0 = time.time()
    for day in days:
        if (run_dir / f"seac4rs_{day}.npz").exists() and not force:
            print(f"  {day}: retrieved already ({run_dir.name}/seac4rs_{day}.npz)", flush=True)
            continue
        _call(["polara.run", day, "--workers", workers], env)
    _call(["polara.humidify", run_dir, "--workers", workers, "--water", water], env)
    out_nc = Path(out_nc)
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    _call(["polara.export", run_dir, out_nc, "--water", water], env)
    print(f"  POLARA build {run_name}: {len(days)} days in {time.time() - t0:.0f} s -> {out_nc}", flush=True)
    return out_nc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_name", help="directory of the run under output/")
    ap.add_argument("out", help="per-cycle netCDF to write")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--days", nargs="*", default=None, help="YYYYMMDD flight days (default: all)")
    ap.add_argument("--force", action="store_true", help="redo days that are retrieved already")
    ap.add_argument("--water", choices=sorted(HUM_PREFIX), default=WATER_DEFAULT,
                    help=f"source of the water content (humidify.py; default {WATER_DEFAULT})")
    a = ap.parse_args()
    build(a.run_name, a.out, a.workers, a.days, a.force, a.water)


if __name__ == "__main__":
    main()
