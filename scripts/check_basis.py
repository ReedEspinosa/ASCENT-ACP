#!/usr/bin/env python
"""Measurement-basis report for one or more campaign configs (V9).

For each config: which merged columns are archived at STP and will be
converted to ambient T, P, which are already ambient, where each label comes
from (source header or config override) and with what standard state; what
is still unresolved (the run would stop); how complete the static pressure
and temperature are; and how the pipeline's factor compares with the
factors the archives ship themselves (LARGE ``stdPT``, AMS ``StdtoVol``,
NOAA ``stp_to_amb_corr``).

    python scripts/check_basis.py configs/seac4rs_2013_uhsas_full.json [...]
        [--columns] [--csv DIR]

Read-only: nothing is converted or written unless --csv is given. The
counting-noise and remote-sensing tests of a label (is a column that says
STP really STP?) are in scripts/campaign_intake.py (checks B1, B2).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ASCENT_ACP import basis, netcdf_export, pipeline, varmap  # noqa: E402
from ASCENT_ACP.config import PipelineConfig  # noqa: E402

# columns in which an archive reports its own STP<->ambient factor, and how
# each relates to F = (P/P_ref)(T_ref/T)
_ARCHIVED_FACTORS = [
    ("stdPT", "LARGE stdPT (x_amb = x_STP / stdPT)", lambda v: 1.0 / v),
    ("StdtoVol_AMS_60s", "AMS StdtoVol (ambient m3 per standard m3)", lambda v: 1.0 / v),
    ("stp_to_amb_corr", "NOAA stp_to_amb_corr (x_amb = x_STP * corr)", lambda v: v),
]


def _pct(x):
    return f"{100.0 * x:.2f}%"


def report(cfg_path, show_columns=False, csv_dir=None):
    cfg = PipelineConfig.from_json(cfg_path)
    print(f"\n{'=' * 78}\n{cfg_path}: {cfg.campaign} {cfg.year} "
          f"(basis.target = {cfg.basis.target})\n{'=' * 78}")
    df, meta = pipeline.load_inputs(cfg)
    colmeta, headers, _, assigned = netcdf_export.column_meta(cfg, df, meta)
    if not headers:
        print(f"  NO source headers found in {cfg.merge.icartt_dir!r}: the basis of "
              "every column is unknown and the run would stop.")
        return False
    table = basis.column_table(df.columns, colmeta, assigned, cfg, strict=False,
                               has_data=df.notna().any().to_dict())

    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 60)
    print("\nPer-volume columns by family and instrument:")
    print(basis.summary(table).to_string(index=False))
    notes = table.loc[table["note"].astype(bool), ["instrument", "note"]].drop_duplicates()
    for _, r in notes.iterrows():
        print(f"\n  note [{r['instrument']}]: {r['note']}")
    labelled_stp_passed = table[(table["label"] == "STP") & ~table["extensive"]]
    print(f"\n  {int(table['convert'].sum())} columns to convert; "
          f"{int((table['extensive'] & (table['label'] == 'ambient')).sum())} per-volume "
          f"columns already ambient; {len(labelled_stp_passed)} STP-labelled columns "
          "without per-volume units pass through (ratios, flags, factors).")
    if show_columns:
        print("\nEvery per-volume column:")
        print(table[table["extensive"]][["instrument", "units", "label", "label_source",
                                         "convert", "T_ref_K", "P_ref_hPa"]].to_string())

    unresolved = table.attrs["unresolved"]
    if unresolved:
        print(f"\n  UNRESOLVED ({len(unresolved)}; the run stops until the config "
              "resolves them):")
        for u in unresolved:
            print("   -", u)

    ok = not unresolved
    if cfg.basis.target == "ambient":
        try:
            p_raw = pd.to_numeric(df[varmap.resolve(df, basis.pt_suffixes(cfg)[0])], errors="coerce")
            p, t = basis.static_pt(df, cfg)
        except (basis.BasisError, KeyError, ValueError) as e:
            print(f"\n  STATIC P/T: {e}")
            return False
        f = basis.factor(p, t)
        fa = basis.archived_factor(df, table, cfg)
        n_fb = int((f.isna() & fa.notna()).sum()) if fa is not None else 0
        print(f"\nStatic pressure/temperature ({', '.join(basis.pt_suffixes(cfg))}):")
        print(f"  rows {len(df)}; P or T missing before gap filling "
              f"{_pct(1 - float((p_raw.notna()).mean()))} (P only), after filling gaps "
              f"<= {cfg.basis.max_gap_s} s {_pct(float(f.isna().mean()))}")
        q = f.quantile([0.01, 0.1, 0.5, 0.9, 0.99]).round(3).tolist()
        print(f"  F = (P/1013.25)(273.15/T): 1/10/50/90/99th percentiles {q}")
        conv = list(table.index[table["convert"]])
        if conv:
            has = df[conv].apply(pd.to_numeric, errors="coerce").notna()
            f_all = f if fa is None else f.fillna(fa)
            lost = has.any(axis=1) & f_all.isna()
            print(f"  rows with STP data but no static P/T: "
                  f"{int((has.any(axis=1) & f.isna()).sum())}; filled from the archived "
                  f"factor ({', '.join(e['variable'] for e in cfg.basis.archived_factor_variables) or 'none configured'}): "
                  f"{n_fb}; left without a factor (fill): {int(lost.sum())} "
                  f"({_pct(float(lost.mean()))})")
            if lost.any():
                d = lost.groupby(df.index.normalize()).sum()
                print("    by date: " + ", ".join(f"{k.strftime('%Y-%m-%d')} {int(v)}"
                                                 for k, v in d[d > 0].items()))
            per = (has & f_all.isna().to_numpy()[:, None]).sum() / has.sum().clip(lower=1)
            worst = per.sort_values(ascending=False).head(3)
            print("  worst columns: " + "; ".join(f"{c.split('_')[-1]} {_pct(v)}"
                                                  for c, v in worst.items()))
        print("\nPipeline factor vs factors shipped in the archive (ratio = archive / pipeline):")
        any_f = False
        for sfx, label, to_f in _ARCHIVED_FACTORS:
            for col in table.index[table["variable"] == sfx]:
                v = pd.to_numeric(df[col], errors="coerce")
                v = v.where(v > 0)
                r = (to_f(v) / f).replace([np.inf, -np.inf], np.nan).dropna()
                if len(r) < 100:
                    continue
                any_f = True
                inst = table.at[col, "instrument"] if col in table.index else "?"
                qs = r.quantile([0.05, 0.5, 0.95])
                print(f"  {inst:22s} {label}: median {qs[0.5]:.4f} "
                      f"[5-95%: {qs[0.05]:.4f}, {qs[0.95]:.4f}], n {len(r)}")
        if not any_f:
            print("  (no factor columns in this archive)")
    if csv_dir:
        out = Path(csv_dir) / f"basis_{Path(cfg_path).stem}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.drop(columns=[]).to_csv(out)
        print(f"\n  table written to {out}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--columns", action="store_true", help="list every per-volume column")
    ap.add_argument("--csv", default=None, help="directory for the full per-column tables")
    args = ap.parse_args(argv)
    ok = all([report(c, args.columns, args.csv) for c in args.configs])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
