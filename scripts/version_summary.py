#!/usr/bin/env python
"""One table per campaign file: what a new product version holds, next to the
previous version of the same file.

    python scripts/version_summary.py configs/seac4rs_2013_full.json [...] \
        [--previous V8] [--out report.md]

For each config: the file of ``output.version`` and, if it exists, the file
of ``--previous`` in the same directory. Reported per file: flights, hours on
the time axis, 60 s windows, windows with a retrieval, medians over the
retrieved windows (RRI, IRI, kappa, dry modeled scattering and absorption at
the mid wavelength, the ambient-to-STP factor), the measurement basis, and
whether CO and the POLARA group are present. Windows are matched between the
two files by (flight date, window start time), and the medians of the ratio
new/old over the windows both retrieved are given for the same quantities.

Reads both the nested (/windowed/retrievals/isara, V9 on) and the flat layout.
"""
import argparse
import sys
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ASCENT_ACP.config import PipelineConfig          # noqa: E402
from ASCENT_ACP.netcdf_export import output_filename  # noqa: E402


def _ret_group(d, parent="windowed"):
    g = d[parent + "/retrievals"]
    return g["isara"] if "isara" in g.groups else g


def _arr(v):
    a = np.ma.filled(v[:].astype(float), np.nan) if np.ma.isMaskedArray(v[:]) else np.asarray(v[:], float)
    return a


def _first(group, names):
    for n in names:
        if n in group.variables:
            return group.variables[n]
    return None


def read(path):
    """Per-window table of one product file."""
    out = {"path": str(path)}
    with netCDF4.Dataset(path) as d:
        wo, wr = d["windowed/observations"], _ret_group(d)
        wi = _arr(wo["window_index"])                       # (flight, time)
        sec = np.asarray(d["time"][:], float)
        dates = [str(x) for x in d["flight_date"][:]]
        out["n_flights"] = wi.shape[0]
        out["hours"] = float(np.isfinite(wi).sum() + (wi == -1).sum()) / 3600.0
        obs = d["observations"]
        valid_any = None
        for name in ("row_qc_flag",):
            if name in obs.variables:
                rq = np.ma.filled(obs[name][:], -1)
                valid_any = rq >= 0
        out["hours"] = float(valid_any.sum()) / 3600.0 if valid_any is not None else np.nan
        ok = wi >= 0
        fl, tt = np.nonzero(ok)
        ids = wi[ok].astype(np.int64)
        uniq, first = np.unique(ids, return_index=True)     # first second of each window
        out["n_windows"] = len(uniq)
        key = [(dates[fl[i]], int(sec[tt[i]] // 60)) for i in first]
        wl = np.asarray(d["wavelength"][:], float)
        j = int(np.argmin(np.abs(wl - 550.0)))
        cols = {}

        def take(v, k=None):
            if v is None:
                return np.full(len(uniq), np.nan)
            a = _arr(v)
            a = a[..., k] if a.ndim == 3 else a
            return a[ok][first]

        cols["rri"] = take(_first(wr, ["refractive_index_real"]))
        cols["iri"] = take(_first(wr, ["refractive_index_imag"]))
        cols["kappa"] = take(_first(wr, ["kappa"]))
        cols["sca_dry"] = take(_first(wr, ["scattering_dry_modeled", "scattering_dry_calculated"]), j)
        cols["abs_dry"] = take(_first(wr, ["absorption_dry_modeled", "absorption_dry_calculated"]), j)
        cols["sca_amb"] = take(_first(wr, ["scattering_ambient_modeled", "scattering_ambient_calculated"]), j)
        cols["qc"] = take(_first(wo, ["window_qc_flag"]))
        cols["stp_factor"] = take(_first(wo, ["ambient_to_stp_factor", "stp_factor_mean"]))
        out["wavelength"] = float(wl[j])
        out["cols"], out["key"] = cols, key
        out["basis"] = str(getattr(d, "measurement_basis", "as archived (not stated)"))
        tg = d["observations"].groups.get("trace_gas")
        out["co"] = bool(tg is not None and any("CO" in n.upper() for n in tg.variables))
        out["layout"] = "nested" if "isara" in d["windowed/retrievals"].groups else "flat"
        pol = d["windowed/retrievals"].groups.get("polara")
        if pol is not None:
            p = {"n": len(pol.dimensions["cycle"])}
            p["in_window"] = int((np.ma.filled(pol["window_index"][:], -1) >= 0).sum())
            for n in ("refractive_index_real", "ssa", "scattering", "kappa"):
                if n in pol.variables:
                    a = _arr(pol[n])
                    a = a[:, 1] if a.ndim == 2 else a
                    p[n] = (float(np.nanmedian(a)), int(np.isfinite(a).sum()))
            p["version"] = str(getattr(pol, "algorithm_version", ""))
            p["states"] = [s for s in ("dry", "wet", "ambient") if f"scattering_{s}" in pol.variables]
            out["polara"] = p
    return out


def _med(a):
    a = np.asarray(a, float)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else float("nan")


def table(new, old):
    c = new["cols"]
    got = np.isfinite(c["rri"])
    rows = [("flights", new["n_flights"], old and old["n_flights"]),
            ("hours with data (row QC defined)", f"{new['hours']:.1f}", old and f"{old['hours']:.1f}"),
            ("60 s windows", new["n_windows"], old and old["n_windows"]),
            ("windows passing QC", int((c["qc"] == 0).sum()), old and int((old["cols"]["qc"] == 0).sum())),
            ("windows with a retrieval", int(got.sum()), old and int(np.isfinite(old["cols"]["rri"]).sum()))]
    names = (("rri", "RRI", "{:.4f}"), ("iri", "IRI", "{:.5f}"), ("kappa", "kappa", "{:.3f}"),
             ("sca_dry", f"dry modeled scattering {new['wavelength']:.0f} nm (Mm-1)", "{:.2f}"),
             ("abs_dry", f"dry modeled absorption {new['wavelength']:.0f} nm (Mm-1)", "{:.3f}"),
             ("sca_amb", f"ambient modeled scattering {new['wavelength']:.0f} nm (Mm-1)", "{:.2f}"),
             ("stp_factor", "ambient-to-STP factor", "{:.3f}"))
    for k, label, fmt in names:
        o = old and fmt.format(_med(old["cols"][k][np.isfinite(old["cols"]["rri"])]))
        rows.append((f"median {label}", fmt.format(_med(c[k][got])), o))
    lines = ["| | new | previous |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {'' if c_ in (None, False) else c_} |" for a, b, c_ in rows]
    lines.append(f"| measurement basis | {new['basis']} | {old['basis'] if old else ''} |")
    lines.append(f"| CO in trace_gas | {'yes' if new['co'] else 'no'} | {('yes' if old['co'] else 'no') if old else ''} |")
    lines.append(f"| retrieval group layout | {new['layout']} | {old['layout'] if old else ''} |")
    if old:
        io = {k: i for i, k in enumerate(old["key"])}
        pair = [(i, io[k]) for i, k in enumerate(new["key"]) if k in io]
        if pair:
            a, b = np.array(pair).T
            both = np.isfinite(c["rri"][a]) & np.isfinite(old["cols"]["rri"][b])
            lines += ["", f"Windows present in both files: {len(pair)}; retrieved in both: {int(both.sum())}; "
                          f"retrieved only in the new file: {int((np.isfinite(c['rri']) ).sum() - both.sum())}.",
                      "", "| new / previous, windows retrieved in both | median | p10 | p90 |", "|---|---|---|---|"]
            for k, label, _ in names[:6]:
                x, y = c[k][a][both], old["cols"][k][b][both]
                r = x / y if k in ("sca_dry", "abs_dry", "sca_amb", "iri") else x - y
                r = r[np.isfinite(r)]
                kind = "ratio" if k in ("sca_dry", "abs_dry", "sca_amb", "iri") else "difference"
                if len(r):
                    lines.append(f"| {label} ({kind}) | {np.median(r):.4f} | {np.percentile(r, 10):.4f} | "
                                 f"{np.percentile(r, 90):.4f} |")
    p = new.get("polara")
    if p:
        lines += ["", f"POLARA ({p['version']}): {p['n']} cycles, {p['in_window']} in a 60 s window; "
                      + "; ".join(f"median {n} {p[n][0]:.4g} (n = {p[n][1]})" for n in
                                  ("refractive_index_real", "ssa", "scattering", "kappa") if n in p)
                      + f"; humidified states present: {', '.join(p['states']) or 'none'}."]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--previous", default="V8")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    lines = []
    for c in args.configs:
        cfg = PipelineConfig.from_json(c)
        new = Path(cfg.paths.output_dir) / output_filename(cfg)
        lines += [f"## {cfg.campaign} {cfg.year} ({cfg.psd.variant_name}), {cfg.output.version}", ""]
        if not new.is_file():
            lines += [f"No file: {new}", ""]
            continue
        prev = None
        cand = sorted(new.parent.glob(f"ISARA_{cfg.campaign}_{cfg.year}_*_{cfg.window.window_s}s_{args.previous}.nc"))
        same = [p for p in cand if p.name == new.name.replace(cfg.output.version, args.previous)]
        if same or len(cand) == 1:
            prev = (same or cand)[0]
        lines.append(f"New: `{new.name}`" + (f"; previous: `{prev.name}`" if prev else "; no previous file"))
        lines.append("")
        lines += table(read(new), read(prev) if prev else None) + [""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
