#!/usr/bin/env python
"""Campaign intake checks (CAMPAIGN_INTAKE.md Sect. 3, Tiers 0-2).

Reads one campaign config, its source ICARTT headers, its merged 1 Hz frame
and (for Tier 2) a results bundle, and writes a one-page report: one row per
check with the value found, whether it crosses the provisional threshold,
and the correction that finding points to (CAMPAIGN_INTAKE.md Sect. 4).

    python scripts/campaign_intake.py --config configs/<campaign>_full.json
        [--bundle <results>.pkl] [--compare-bundle <other sizer>.pkl]
        [--tiers 0 1 2] [--out report.md] [--windows-per-flight 25]

Tier 0 needs only the headers, Tier 1 the merged frame, Tier 2 a bundle
(default: the config's own output bundle; a first retrieval with the V8
form is enough). Tier 3 (remote-sensing references) and the checks that
need campaign-specific external data stay manual; they appear in the report
as "manual" rows naming the one-off script that did them for the first six
campaigns (processing_logs/discrepancy_checks_20261208/).

Read-only. Thresholds are provisional, set from SEAC4RS, KORUS-AQ,
DISCOVER-AQ 2013CA/2013TX/2014 and ACTIVATE 2020-22. A flag is a prompt to
look, not a verdict: run a new kind of check on a campaign whose answer is
known before believing it on the new one.
"""

import argparse
import json
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ASCENT_ACP import basis, families, filtering, fit_state as fs, icartt_headers as ih  # noqa: E402
from ASCENT_ACP import isara_bridge, netcdf_export, pipeline, sizebins, varmap, windows  # noqa: E402
from ASCENT_ACP import uncertainty_propagation as up  # noqa: E402
from ASCENT_ACP.config import PipelineConfig  # noqa: E402

ONE_OFF = "processing_logs/discrepancy_checks_20261208"

# Provisional thresholds (CAMPAIGN_INTAKE.md Sect. 3)
T = {
    "placeholder_rows": 10,            # H3: a data file with this many rows or fewer
    "overlap_ok": (0.80, 1.25),        # N1, A5: SMPS/OPC number ratio
    "las_step": 0.05,                  # N2: band excess as a share of the reference number
    "drift_spread": 0.20,              # N4, A1: between-flight spread of the amplitude
    "drift_r": 0.60,                   # N4: |r(flight median, date)|
    "saturation_slope": 0.15,          # N5: d ln(amp) / d ln(count rate) within flights
    "amplitude_ok": (0.85, 1.20),      # A1
    "tercile_ratio": 1.15,             # A2: amplitude, high / low coarse-share tercile
    "pressure_slope": (-0.8, -0.4),    # A3: range seen in every campaign so far
    "channel_dev": 0.15,               # A4: one channel against the other two, per flight
    "channel_agree": 0.10,             # A4: the other two must agree this well
    "curvature": 0.03,                 # A4: |550 nm hold-out| beyond the controls' ~0.013
    "flag_share": 0.30,                # A6
    "two_sizer_product": 0.03,         # A7
    "two_sizer_iri": 0.10,             # A7
}

KEYWORDS = {
    "size cut": r"impactor|cyclone|\bcut[- ]?(?:off|point|size)?\b|PM\s?1\b|PM\s?2\.5|D50",
    "inlet": r"isokinetic|\bCVI\b|counterflow|shroud|inlet (?:loss|efficien|transmission)",
    "drying / humidity": r"\bdr[iy]er\b|nafion|humidif|heated|RH\s*[<>]|relative humidity (?:below|above|less|greater)",
    "flow / dilution": r"\bleak|dilut|flow (?:calibrat|correct|rate)|sample volume",
    "caveat": r"saturat|coinciden|contaminat|suspect|do not use|caution|unreliable|placeholder|preliminary",
}


@dataclass
class Row:
    id: str
    tier: int
    question: str
    value: str
    flag: str            # FLAG | ok | info | n/a | manual
    action: str = ""
    detail: str = ""


# --------------------------------------------------------------------------- #
# small statistics helpers (from the one-off scripts' btutil.py / common.py)
# --------------------------------------------------------------------------- #
def fe_slope(y, x, g, nboot=300):
    """Slope of y on x with a fixed effect per group g, and a group-bootstrap
    95% interval; None with fewer than 20 points or 4 groups."""
    d = pd.DataFrame({"y": np.asarray(y, float), "x": np.asarray(x, float), "g": np.asarray(g)})
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d[d.groupby("g").y.transform("size") >= 2]
    if len(d) < 20 or d.g.nunique() < 4:
        return None

    def k_of(s):
        a = s.y - s.groupby("g").y.transform("mean")
        b = s.x - s.groupby("g").x.transform("mean")
        return float((a * b).sum() / (b * b).sum())

    groups = d.g.unique()
    parts = {p: d[d.g == p] for p in groups}
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(nboot):
        pick = rng.choice(len(groups), len(groups))
        boot.append(k_of(pd.concat([parts[groups[j]].assign(g=i) for i, j in enumerate(pick)])))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return k_of(d), float(lo), float(hi)


def segments(alt):
    """(level-leg id, profile id) Series for one flight's window-mean
    altitude series (time-indexed): level legs are >= 3 consecutive windows
    climbing less than 0.5 m/s, profiles are monotonic runs above 2 m/s
    spanning more than 600 m."""
    t = pd.Series(alt.index.asi8 / 1e9, index=alt.index)
    vz = (alt.shift(-1) - alt.shift(1)) / (t.shift(-1) - t.shift(1))
    level = vz.abs() < 0.5
    run = (level != level.shift()).cumsum()
    leg = pd.Series(np.where(level, run, np.nan), index=alt.index)
    leg[(leg.map(leg.value_counts()) < 3).to_numpy()] = np.nan
    sign = np.sign(vz).where(vz.abs() > 2.0, 0.0)
    run2 = (sign != sign.shift()).cumsum()
    prof = pd.Series(np.where(sign != 0, run2, np.nan), index=alt.index)
    span = prof.map(alt.groupby(prof).agg(lambda a: a.max() - a.min()))
    prof[(span < 600.0).to_numpy()] = np.nan
    return leg, prof


def _q(x, fmt="{:.2f}"):
    x = pd.Series(x).dropna()
    if not len(x):
        return "n/a"
    return (fmt + " [" + fmt + ", " + fmt + "]").format(x.median(), x.quantile(0.1), x.quantile(0.9))


def _window_means(df, cols, valid=None, min_count=10):
    """60 s means of numeric columns (merge fill values removed) over the
    row-QC-valid seconds, indexed by window centre; NaN where fewer than
    ``min_count`` samples."""
    x = df[list(cols)].apply(pd.to_numeric, errors="coerce")
    x = x.where(x > -777)
    if valid is not None:
        x = x[valid.to_numpy(bool)]
    g = x.groupby(pd.Grouper(freq="60s", label="left"))
    m = g.mean().where(g.count() >= min_count)
    m.index = m.index + pd.Timedelta(seconds=30)
    return m.dropna(how="all")


# --------------------------------------------------------------------------- #
class Intake:
    def __init__(self, cfg, bundle=None, compare=None, per_flight=25):
        self.cfg, self.rows = cfg, []
        self.bundle_path, self.compare_path, self.per_flight = bundle, compare, per_flight
        self._df = self._table = self._headers = self._bundle = None

    def add(self, *a, **k):
        self.rows.append(Row(*a, **k))

    # ---------------------------------------------------------------- inputs
    @property
    def headers(self):
        if self._headers is None:
            m = self.cfg.merge
            self._headers = ih.scan_headers(m.icartt_dir, m.filename_regex, m.instruments or None)
        return self._headers

    @property
    def df(self):
        if self._df is None:
            self._df, self._meta = pipeline.load_inputs(self.cfg)
        return self._df

    @property
    def table(self):
        if self._table is None:
            colmeta, _, _, assigned = netcdf_export.column_meta(self.cfg, self.df, self._meta)
            self._table = basis.column_table(self.df.columns, colmeta, assigned, self.cfg, strict=False)
            self._assigned = assigned
        return self._table

    @property
    def bundle(self):
        if self._bundle is None:
            path = self.bundle_path or (Path(self.cfg.paths.output_dir)
                                        / netcdf_export.output_filename(self.cfg).replace(".nc", ".pkl"))
            if not Path(path).exists():
                self._bundle = {}
            else:
                with open(path, "rb") as f:
                    self._bundle = pickle.load(f)
                self._bundle["path"] = str(path)
        return self._bundle

    def _select(self):
        """The pipeline's own selection on the archived values: row QC
        (cloud, inlet, signal, SSA) and the 60 s windows that pass window QC
        (enough valid seconds, steady Angstrom exponent, optics present)."""
        if getattr(self, "_good", None) is None:
            cfg, df = self.cfg, self.df
            self._grid = sizebins.build_grid(df, cfg.psd)
            self._df_psd, _ = sizebins.apply_optical_fallback(df, self._grid, cfg.psd)
            optical = filtering.derive_optical_columns(df, cfg)
            masks = filtering.row_qc(df, optical, cfg)
            wdf = windows.aggregate(self._df_psd, optical, masks, self._grid, cfg)
            self._valid = masks["valid"]
            self._good = wdf.index[wdf["window_qc_flag"] == 0]

    @property
    def valid(self):
        self._select()
        return self._valid

    @property
    def good(self):
        self._select()
        return self._good

    def means(self, cols, frame=None):
        """60 s means over the valid seconds of the QC-passing windows: the
        data a retrieval would use."""
        m = _window_means(self.df if frame is None else frame, cols, self.valid)
        return m.reindex(self.good).dropna(how="all")

    def sizer_tables(self):
        """{tag: bin-table csv} of every optical sizer in the merged frame:
        the configured primary and fallback, plus a LAS or UHSAS that is
        merged but not used, when the package has a bin table of its size."""
        out = dict(self.optical_tags())
        data = Path(sizebins.__file__).parent / "data"
        for tag in ("LAS", "UHSAS"):
            if tag in out:
                continue
            try:
                n = len(varmap.resolve_bins(self.df, tag))
            except (KeyError, ValueError):
                continue
            for f in sorted(data.glob(f"{self.cfg.campaign}*{tag}*bins.csv")):
                if len(sizebins.load_bins(str(f))["dpg"]) == n:
                    out[tag] = str(f)
                    break
        return out

    def factor(self):
        """F = (P/1013.25)(273.15/T) at 1 Hz, or None without static P, T."""
        try:
            return basis.factor(*basis.static_pt(self.df, self.cfg))
        except (basis.BasisError, KeyError, ValueError):
            return None

    def optical_tags(self):
        p = self.cfg.psd
        out = [(p.optical_instrument_tag, p.las_bins_csv)]
        if p.fallback_instrument_tag:
            out.append((p.fallback_instrument_tag, p.fallback_bins_csv))
        return out

    def retrieved(self):
        """Retrieved windows of the bundle whose PSD is the primary sizer's."""
        res = self.bundle.get("results")
        if res is None:
            return None
        fb = res.get("psd_fallback_mean", pd.Series(0.0, index=res.index)).fillna(0.0)
        return res[(res["retrieval_qc_flag"] == 0) & (fb <= 0.5)]

    # ================================================================ Tier 0
    def h0_basis_labels(self):
        """H0: what basis does each file family claim?"""
        if not self.headers:
            self.add("H0", 0, "Basis claimed per file family", "no headers found", "n/a",
                     "set merge.icartt_dir / filename_regex")
            return
        rows = []
        fammap = families.load_family_map(self.cfg.campaign, self.cfg.paths.family_map_json or None) or {}
        keys = sorted(fammap.get("title_to_family", {}), key=len, reverse=True)
        for tok, h in sorted(self.headers.items()):
            fam = next((fammap["title_to_family"][k] for k in keys if h.title_clean.startswith(k)), "")
            labels = {}
            for v in h.variables:
                if basis.is_extensive(v.units):
                    c = ih.measurement_conditions(v, h.data_info, h.other_comments)
                    labels[c] = labels.get(c, 0) + 1
            if not labels:
                continue
            try:
                pi = open(h.path, errors="replace").readlines()[1].strip()
            except (OSError, IndexError):
                pi = "?"
            rows.append({"token": tok, "pi": pi, "fam": fam, "labels": labels,
                         "main": max(labels, key=labels.get)})
        t = pd.DataFrame(rows)
        odd, lines = [], []
        for pi, g in t.groupby("pi"):
            # cloud probes count per ambient volume by construction: they neither
            # vote on, nor are judged against, the group's aerosol products
            known = g[g.main.isin(["STP", "ambient"]) & (g.fam != "cloud_probes")]
            major = known.main.mode().iloc[0] if len(known) else None
            for _, r in g.iterrows():
                mark = ""
                if r.main == "unspecified":
                    mark = "  <- no basis stated"
                elif major and r.main != major and len(known) > 2 and r.fam != "cloud_probes":
                    mark = f"  <- differs from the rest of this PI's files ({major})"
                    odd.append(r.token)
                lines.append(f"{r.token} [{pi[:28]}]: {r.labels}{mark}")
        ovs = self.cfg.merge.basis_overrides
        ov = [f"{o['instrument_regex']} -> {o['basis']}" for o in ovs]
        covered = lambda tok: any(re.search(o["instrument_regex"], tok) for o in ovs)  # noqa: E731
        unstated = [r.token for _, r in t.iterrows() if r.main == "unspecified"]
        open_ = [x for x in unstated + odd if not covered(x)]
        flag = "FLAG" if open_ else ("info" if unstated or odd else "ok")
        self.add("H0", 0, "Basis claimed per file family",
                 f"{int((t.main == 'STP').sum())} STP, {int((t.main == 'ambient').sum())} ambient, "
                 f"{len(unstated)} unstated ({', '.join(unstated) or 'none'}); odd one out: "
                 f"{', '.join(odd) or 'none'}; not covered by an override: {', '.join(open_) or 'none'}", flag,
                 ("run B1 (and B2 if an ambient reference exists) before accepting the label; "
                  "override with the evidence in merge.basis_overrides" if flag == "FLAG" else "")
                 + (f" [configured overrides: {'; '.join(ov)}]" if ov else ""),
                 "\n".join(lines))

    def h1_keywords(self):
        """H1: what do the headers say about inlets and treatment?"""
        if not self.headers:
            return
        hits, lines = {}, []
        for tok, h in sorted(self.headers.items()):
            text = " ".join([h.data_info, h.other_comments]
                            + [f"{v.standard} {v.description}" for v in h.variables])
            for key, rx in KEYWORDS.items():
                m = re.search(rx, text, re.IGNORECASE)
                if m:
                    hits.setdefault(key, []).append(tok)
                    s = text[max(0, m.start() - 70):m.end() + 90].replace("\n", " ")
                    lines.append(f"{tok} [{key}]: ...{s}...")
        self.add("H1", 0, "Inlet, cut, drying and caveat statements in the headers",
                 "; ".join(f"{k}: {len(v)} files" for k, v in hits.items()) or "none found",
                 "info" if hits else "ok",
                 "set the cut model from any cut device; list flagged flights; note drying limits",
                 "\n".join(lines))

    def h3_placeholders(self):
        """H3: are the files real or placeholders?"""
        m = self.cfg.merge
        d = Path(m.icartt_dir)
        if not d.is_dir():
            return
        rx = re.compile(m.filename_regex)
        keep = {i.upper() for i in m.instruments}
        small, n_files = {}, 0
        for p in sorted(d.iterdir()):
            mm = rx.match(p.name)
            if not mm or (keep and mm.group("instr").upper() not in keep):
                continue
            n_files += 1
            try:
                with open(p, errors="replace") as f:
                    n_header = int(f.readline().split(",")[0])
                    n_rows = sum(1 for _ in f) - (n_header - 1)
            except (OSError, ValueError):
                continue
            if n_rows <= T["placeholder_rows"]:
                small.setdefault(mm.group("instr"), []).append(f"{mm.group('date')} ({n_rows} rows)")
        self.add("H3", 0, "Placeholder data files",
                 "; ".join(f"{k}: {len(v)} files" for k, v in small.items()) or f"none in {n_files} files",
                 "FLAG" if small else "ok",
                 "exclude those files from every test and note the gap" if small else "",
                 "\n".join(f"{k}: {', '.join(v)}" for k, v in small.items()))

    # ================================================================ Tier 1
    def h2_units(self):
        """H2: are units and labels what they claim? (range checks on the data)"""
        df, ch, cfg = self.df, self.cfg.channels, self.cfg
        notes, flag = [], False
        alt = pd.to_numeric(df[varmap.resolve(df, ch.alt_suffix)], errors="coerce").where(lambda v: v > -777)
        amax = float(alt.max()) * ch.alt_scale_to_m
        if amax > 15000.0:
            notes.append(f"altitude reaches {amax:.0f} m after scaling: the column is probably in feet")
            flag = True
        else:
            notes.append(f"altitude max {amax:.0f} m (scale {ch.alt_scale_to_m:g})")
        p_sfx, t_sfx = basis.pt_suffixes(cfg)
        for sfx, lo, hi, what in ((p_sfx, 100.0, 1100.0, "static pressure [hPa]"),
                                  (t_sfx, -95.0, 55.0, "static temperature [degC]")):
            if not sfx:
                notes.append(f"{what}: no column configured")
                flag = True
                continue
            v = pd.to_numeric(df[varmap.resolve(df, sfx)], errors="coerce").where(lambda x: x > -777)
            med = float(v.median())
            bad = not (lo < med < hi)
            flag |= bad
            notes.append(f"{what} median {med:.1f}" + (" OUTSIDE the expected range" if bad else ""))
        tab = self.table
        kelvin = []
        for col in tab.index[tab["units"].astype(str).str.lower().isin(["degc", "c", "deg c", "celsius"])]:
            v = pd.to_numeric(df[col], errors="coerce").where(lambda x: x > -777)
            if v.notna().sum() > 100 and v.median() > 150.0:
                kelvin.append(col.split("_")[-1])
        if kelvin:
            notes.append(f"labelled degC but look like kelvin: {', '.join(kelvin)}")
            flag = True
        col = varmap.resolve(df, ch.n_fcdp_suffix, required=False)
        if col is not None and cfg.filters.use_fcdp:
            u = str(tab.at[col, "units"]) if col in tab.index else ""
            per_m3 = bool(re.search(r"(?<![c])m\^?-?3|/m", u.replace(" ", ""))) and "cm" not in u
            if per_m3 != (cfg.filters.fcdp_n_scale_to_cm3 < 1e-3):
                notes.append(f"FCDP number units '{u}' do not match filters.fcdp_n_scale_to_cm3 "
                             f"= {cfg.filters.fcdp_n_scale_to_cm3:g}")
                flag = True
        self.add("H2", 1, "Units and ranges of the columns the pipeline relies on",
                 "; ".join(notes), "FLAG" if flag else "ok",
                 "fix the config scale factors (alt_scale_to_m, fcdp_*_scale) or the parser" if flag else "")

    def b1_counting_noise(self):
        """B1: sizer basis from 1 Hz counting noise (one-off: drivers/poisson_veff.py).

        For Poisson counts in a sample volume v per second, mean/variance of
        the concentration is v. Processing that multiplies by a factor
        changes v_eff: an archive on the STP basis from a mass-flow
        controlled sizer has v_eff independent of F, an ambient one has
        v_eff proportional to 1/F."""
        F = self.factor()
        if F is None:
            self.add("B1", 1, "Sizer basis from counting noise", "no static P/T configured", "n/a")
            return
        F = F.dropna()
        m = self.cfg.merge
        rx = re.compile(m.filename_regex)
        for tag, csv in self.optical_tags():
            try:
                cols = varmap.resolve_bins(self.df, tag)
            except (KeyError, ValueError):
                continue
            b = sizebins.load_bins(csv)
            if len(b["dpg"]) != len(cols):
                self.add("B1", 1, f"Sizer basis from counting noise ({tag})", "bin table mismatch", "n/a")
                continue
            token = self.table.at[cols[0], "instrument"]
            label = self.table.at[cols[0], "label"]
            names = [self.table.at[c, "variable"] for c in cols]
            D = np.asarray(b["dpg"], float)
            dlog = np.log10(np.asarray(b["dpu"], float) / np.asarray(b["dpl"], float))
            best = None
            for dmin, dmax in ((0.30, 0.60), (0.45, 1.01)):
                sel = (D > dmin) & (D <= dmax)
                if not sel.any():
                    continue
                blocks = []
                for p in sorted(Path(m.icartt_dir).iterdir()):
                    mm = rx.match(p.name)
                    if not mm or mm.group("instr").upper() != str(token).upper():
                        continue
                    r = _veff_blocks(p, [n for n, s in zip(names, sel) if s], dlog[sel])
                    if r is None or not len(r):
                        continue
                    day = pd.Timestamp(pd.to_datetime(mm.group("date"), format=m.date_format), tz="UTC")
                    r["day"] = day
                    idx = day + pd.to_timedelta(r["t"] + 15, unit="s")
                    r["F"] = F.reindex(idx, method="nearest", tolerance=pd.Timedelta(seconds=20)).to_numpy()
                    blocks.append(r)
                if not blocks:
                    continue
                R = pd.concat(blocks)
                R["v"] = R.m / R.s2
                g = R[(R.m * R.v > 0.3) & (R.m * R.v < 30.0) & R.F.between(0.2, 1.1)]   # ~0.3-30 counts/s
                if best is None or len(g) > len(best[0]):
                    best = (g, dmin, dmax)
            if best is None or len(best[0]) < 200 or best[0].F.std() < 0.03:
                n = 0 if best is None else len(best[0])
                self.add("B1", 1, f"Sizer basis from counting noise ({tag}, label {label})",
                         f"{n} usable blocks or too little pressure range", "n/a",
                         "needs sparse bins and a range of F; try another size range")
                continue
            g, dmin, dmax = best
            days = g.day.unique()
            rng = np.random.default_rng(0)
            slope = float(np.polyfit(np.log(g.F), np.log(g.v), 1)[0])
            boot = []
            for _ in range(200):
                s = pd.concat([g[g.day == d] for d in rng.choice(days, len(days))])
                boot.append(np.polyfit(np.log(s.F), np.log(s.v), 1)[0])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            says = "STP" if slope > -0.5 else "ambient"
            conclusive = (hi < -0.5) or (lo > -0.5)
            flag = "FLAG" if conclusive and says != label else ("ok" if conclusive else "info")
            self.add("B1", 1, f"Sizer basis from counting noise ({tag}, label {label})",
                     f"d ln v_eff / d ln F = {slope:+.2f} [{lo:+.2f}, {hi:+.2f}] over {len(g)} blocks, "
                     f"D {dmin:.2f}-{dmax:.2f} um, v_eff median {g.v.median():.2f} cm3/s: behaves as {says}"
                     + ("" if conclusive else " (interval spans -0.5: inconclusive)")
                     + (" (far from both 0 and -1: narrow pressure range or another dependence)"
                        if min(abs(slope), abs(slope + 1.0)) > 0.5 else ""), flag,
                     "basis override with this as the reason (0 = STP, -1 = ambient)" if flag == "FLAG" else "",
                     f"per-flight v_eff median {g.groupby('day').v.median().min():.2f}-"
                     f"{g.groupby('day').v.median().max():.2f} cm3/s; F 5-95% "
                     f"{g.F.quantile(.05):.2f}-{g.F.quantile(.95):.2f}")

    def n1_overlap(self):
        """N1: SMPS / optical-sizer number in their overlap (one-off: opc_smps.py)."""
        df = self.df
        try:
            S = self.means(varmap.resolve_bins(df, "SMPS"))
        except (KeyError, ValueError):
            self.add("N1", 1, "SMPS / optical-sizer overlap", "no SMPS columns", "n/a")
            return
        sb = sizebins.load_bins(self.cfg.psd.smps_bins_csv)
        lo_ok, hi_ok = T["overlap_ok"]
        for tag, csv in self.sizer_tables().items():
            try:
                O = self.means(varmap.resolve_bins(df, tag)).reindex(S.index)
            except (KeyError, ValueError):
                continue
            ob = sizebins.load_bins(csv)
            parts, flag, detail = [], False, []
            for lo, hi in ((0.14, 0.20), (0.20, 0.26)):
                r = sizebins.overlap_ratio(sb, S.to_numpy(), ob, O.to_numpy(), lo, hi)
                if r is None:
                    parts.append(f"{lo:.2f}-{hi:.2f} um: no overlap")
                    continue
                r = pd.Series(r, index=S.index).dropna()
                fl = r.groupby(r.index.normalize()).median()
                med = float(r.median())
                bad = not (lo_ok <= med <= hi_ok)
                flag |= bad and (lo, hi) == (0.14, 0.20)
                parts.append(f"{lo:.2f}-{hi:.2f} um: {med:.2f}, flights {fl.min():.2f}-{fl.max():.2f}")
                detail.append(f"{lo:.2f}-{hi:.2f} um by flight: "
                              + ", ".join(f"{d.strftime('%m-%d')} {v:.2f}" for d, v in fl.items()))
            self.add("N1", 1, f"SMPS / {tag} number ratio in the overlap", "; ".join(parts),
                     "FLAG" if flag else ("ok" if any("flights" in p for p in parts) else "n/a"),
                     ("a sizer-specific deficit: feeds R of the anchored PSD correction (computed per "
                      "flight by the pipeline); identify which sizer with N3" if flag else ""),
                     "\n".join(detail))

    def n2_las_step(self):
        """N2: LAS pile-up below / dip above the Mie-resonance onset, against a
        UHSAS on the same aircraft (one-off: l0_l1_las_kink.py; nominal diameters)."""
        tags = self.sizer_tables()
        if not {"LAS", "UHSAS"} <= set(tags):
            self.add("N2", 1, "LAS resonance step (LAS vs UHSAS, 0.29-0.75 um)",
                     "needs a LAS and a UHSAS in the merged frame", "n/a")
            return
        df = self.df
        L = self.means(varmap.resolve_bins(df, "LAS"))
        U = self.means(varmap.resolve_bins(df, "UHSAS")).reindex(L.index)
        lb, ub = sizebins.load_bins(tags["LAS"]), sizebins.load_bins(tags["UHSAS"])
        Dl, Du = np.asarray(lb["dpg"], float), np.asarray(ub["dpg"], float)
        dlog = np.log10(np.asarray(lb["dpu"], float) / np.asarray(lb["dpl"], float))
        ok = L.notna().sum(axis=1).ge(10) & U.notna().sum(axis=1).ge(10)
        if ok.sum() < 30:
            self.add("N2", 1, "LAS resonance step (LAS vs UHSAS, 0.29-0.75 um)",
                     f"{int(ok.sum())} windows with both sizers", "n/a")
            return
        ml, mu = L[ok].mean().to_numpy(), U[ok].mean().to_numpy()
        good = np.isfinite(mu) & (mu > 0)
        ui = np.exp(np.interp(np.log(Dl), np.log(Du[good]), np.log(mu[good]), left=np.nan, right=np.nan))
        dn = (ml - ui) * dlog
        lo, hi = (Dl > 0.29) & (Dl < 0.41), (Dl > 0.42) & (Dl < 0.75)
        ref = np.nansum(ui[lo | hi] * dlog[lo | hi])
        a, b = np.nansum(dn[lo]) / ref, np.nansum(dn[hi]) / ref
        missized = a > T["las_step"] and b < -T["las_step"] and abs(a + b) < 0.5 * (abs(a) + abs(b))
        number = not missized and abs(a + b) > 0.25
        p = self.cfg.psd
        cal = {p.optical_instrument_tag: p.optical_cal_ri, p.fallback_instrument_tag: p.fallback_cal_ri}
        note = ""
        if cal.get("LAS") and cal.get("UHSAS") and cal["LAS"] != cal["UHSAS"]:
            note = (f" Nominal diameters; the two are calibrated with different RI (LAS {cal['LAS']:g}, "
                    f"UHSAS {cal['UHSAS']:g}), which shifts their size scales against each other.")
        self.add("N2", 1, "LAS resonance step (LAS minus UHSAS, share of the UHSAS number in 0.29-0.75 um)",
                 f"0.29-0.41 um {a:+.2f}, 0.42-0.75 um {b:+.2f}, net {a + b:+.2f} ({int(ok.sum())} windows)",
                 "FLAG" if missized or number else "ok",
                 ("LAS mis-sizing (pile-up below the resonance onset, dip above, number conserved): "
                  "PSD-shape caveat on the LAS, no number correction." if missized else
                  "the two sizers differ in number over this range, not a pure mis-sizing: find which "
                  "one with N1 and N3." if number else "") + note)

    def n3_number_references(self):
        """N3: common-mode number loss. Only the SMPS/CN ratio is automated."""
        df = self.df
        cn = [c for c in df.columns if re.search(r"CN_?gt_?10nm$|CNgt10nm_stdPT$|_CN10$", c)]
        try:
            sc = varmap.resolve_bins(df, "SMPS")
        except (KeyError, ValueError):
            sc = []
        if cn and sc:
            sb = sizebins.load_bins(self.cfg.psd.smps_bins_csv)
            dlog = np.log10(np.asarray(sb["dpu"], float) / np.asarray(sb["dpl"], float))
            S = self.means(sc)
            n_smps = (S * dlog).sum(axis=1, min_count=len(sc) - 3)
            c = self.means(cn[:1]).iloc[:, 0].reindex(S.index)
            j = pd.DataFrame({"s": n_smps, "c": c}).dropna()
            j = j[(j.c > 50) & (j.s > 0)]
            r = j.s / j.c
            fl = r.groupby(r.index.normalize()).median()
            self.add("N3a", 1, f"SMPS-integrated number / CN > 10 nm ({sb['dpl'][0] * 1e3:.0f}-"
                               f"{sb['dpu'][-1] * 1e3:.0f} nm)",
                     f"{_q(r)}; flights {fl.min():.2f}-{fl.max():.2f} ({len(j)} windows)", "info",
                     "context only: the CN count is dominated by sizes below 100 nm and is not a "
                     "reference for the optically active sizes")
        self.add("N3b", 1, "Sizers against references outside them (common-mode loss)", "not automated",
                 "manual",
                 "composition volume (AMS or PILS) / sizer volume with the pipeline's RI remap, and "
                 "sizer N(>Dcrit) / CCN with composition kappa; all below 0.75 means a common factor C "
                 f"(psd.common_factor, with the references as its note). Scripts: {ONE_OFF}/drivers/"
                 "mass_closure_daq.py, sizer_tests/c2_ccn_pils_kappa.py, sizer_tests/k9_ccn_height.py")

    def _proxy(self):
        """60 s amplitude proxy: measured scattering / Mie on the archived PSD
        (impactor weighted) at a fixed CRI of 1.52 + 0.005i, plus the optical
        sizer's number. Needs no retrieval."""
        if getattr(self, "_proxy_cache", None) is not None:
            return self._proxy_cache
        df, cfg = self.df, self.cfg
        self._select()
        grid = self._grid
        wv = 550 if "550" in cfg.channels.sca_suffixes else int(sorted(cfg.channels.sca_suffixes, key=int)[0])
        sca = varmap.resolve(df, cfg.channels.sca_suffixes[str(wv)])
        W = self.means([sca, *grid.columns], frame=self._df_psd)
        W = W[W[sca] > 3.0]
        if len(W) > 3000:
            W = W.iloc[np.sort(np.random.default_rng(0).choice(len(W), 3000, replace=False))]
        isara_bridge.import_isara(cfg.paths.isara_code_dir)
        up._import_sphere_optics(cfg.paths.isara_code_dir)
        D = np.asarray(grid.dpg_um, float)
        pen = np.asarray(grid.penetration, float) if grid.penetration is not None else np.ones(len(D))
        opt = np.asarray(grid.instrument == cfg.psd.optical_instrument_tag)
        dlog = np.log10(np.asarray(grid.dpu_um, float) / np.asarray(grid.dpl_um, float))
        N = W[list(grid.columns)].to_numpy(float)
        mie = np.full(len(W), np.nan)
        for i, n in enumerate(N):
            g = np.isfinite(n) & (n > 0)
            if (g & opt).sum() >= 10:              # an SMPS-only PSD has no optical signal to compare
                mie[i] = up._coeffs(D[g], n[g] * pen[g], 1.52, 0.005, [wv])[wv][0]
        out = pd.DataFrame({"amp": W[sca].to_numpy() / mie, "sca": W[sca].to_numpy(),
                            "n_opt": np.nansum(N[:, opt] * dlog[opt], axis=1)}, index=W.index)
        out = out.replace([np.inf, -np.inf], np.nan).dropna()
        out["flight"] = out.index.normalize()
        self._proxy_cache, self._proxy_wv = out, wv
        return out

    def n4_drift(self):
        """N4: does the sizer-optics amplitude drift between flights?"""
        P = self._proxy()
        fl = P.groupby("flight").amp.median()
        fl = fl[P.groupby("flight").size() >= 10]
        if len(fl) < 4:
            self.add("N4", 1, "Amplitude proxy by flight", f"{len(fl)} flights with data", "n/a")
            return
        spread = float(fl.std() / fl.mean())
        days = (fl.index - fl.index[0]).days.to_numpy(float)
        r = float(np.corrcoef(days, fl.to_numpy())[0, 1])
        flag = spread > T["drift_spread"] or abs(r) > T["drift_r"]
        self.add("N4", 1, f"Amplitude proxy by flight (nephelometer {self._proxy_wv} nm / Mie on the "
                          "archived PSD, CRI 1.52+0.005i)",
                 f"campaign {_q(P.amp)}; flight medians {fl.min():.2f}-{fl.max():.2f}, spread "
                 f"{spread:.2f}, r(date) {r:+.2f}", "FLAG" if flag else "ok",
                 "check against a second sizer or composition before any correction; per-flight "
                 f"diameter-factor fit: {ONE_OFF}/sizer_tests/u1_uhsas_scale.py" if flag else "",
                 "by flight: " + ", ".join(f"{d.strftime('%m-%d')} {v:.2f}" for d, v in fl.items()))

    def n5_saturation(self):
        """N5: amplitude against the optical sizer's count rate at fixed
        scattering, within flights (one-off: s1_s3_saturation.py)."""
        P = self._proxy()
        P = P[(P.n_opt > 0) & (P.amp > 0)]
        d = pd.DataFrame({"y": np.log(P.amp), "n": np.log(P.n_opt), "s": np.log(P.sca), "g": P.flight})
        d = d[d.groupby("g").y.transform("size") >= 5]
        if len(d) < 100 or d.g.nunique() < 4:
            self.add("N5", 1, "Saturation: amplitude vs count rate", "too few windows", "n/a")
            return
        Z = d[["y", "n", "s"]] - d.groupby("g")[["y", "n", "s"]].transform("mean")

        def fit(z):
            return np.linalg.lstsq(z[["n", "s"]].to_numpy(), z.y.to_numpy(), rcond=None)[0]

        b = fit(Z)
        groups, rng, boot = d.g.unique(), np.random.default_rng(1), []
        parts = {p: Z[d.g == p] for p in groups}
        for _ in range(200):
            boot.append(fit(pd.concat([parts[p] for p in rng.choice(groups, len(groups))])))
        lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
        flag = b[0] > T["saturation_slope"] and lo[0] > 0
        self.add("N5", 1, "Saturation: ln(amplitude) on ln(optical-sizer number) at fixed scattering, "
                          "within flights",
                 f"{b[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}] on number, {b[1]:+.2f} "
                 f"[{lo[1]:+.2f}, {hi[1]:+.2f}] on scattering ({len(d)} windows)",
                 "FLAG" if flag else "ok",
                 "a count-rate (coincidence) correction would be justified: positive on number with "
                 "about zero on scattering is the saturation signature" if flag else
                 "no saturation (a negative slope on number is expected: more particles at fixed "
                 "scattering means more modelled scattering)")

    def o1_second_reference(self):
        self.add("O1", 1, "Second optical reference on board (cavity ringdown, PI-Neph)", "not automated",
                 "manual",
                 "nephelometer + PSAP extinction against the reference, and its slope on ln F within "
                 f"profiles (flag: ratio outside 0.9-1.1 or |slope| > 0.3). Script: {ONE_OFF}/"
                 "sizer_tests/neph_drift_seac4rs.py, pineph_legs.py")

    # ================================================================ Tier 2
    def a1_amplitude(self):
        ok = self.retrieved()
        a = ok["psd_correction_amplitude"].dropna()
        fl = a.groupby(a.index.normalize()).median()
        spread = float(fl.std() / fl.mean()) if len(fl) > 2 else np.nan
        lo, hi = T["amplitude_ok"]
        flag = not (lo <= a.median() <= hi) or spread > T["drift_spread"]
        self.add("A1", 2, "Retrieved amplitude (nephelometer / Mie on the archived, RI-remapped PSD)",
                 f"{_q(a)} over {len(a)} windows; flight medians {fl.min():.2f}-{fl.max():.2f}, "
                 f"spread {spread:.2f}", "FLAG" if flag else "ok",
                 "decompose with N1-N4 (which sizer, common or specific, drifting or not) before "
                 "accepting" if flag else "",
                 "by flight: " + ", ".join(f"{d.strftime('%m-%d')} {v:.2f}" for d, v in fl.items()))

    def a2_cut(self):
        ok = self.retrieved()
        if "coarse_scattering_fraction" not in ok or ok["coarse_scattering_fraction"].notna().sum() < 60:
            self.add("A2", 2, "Cut mismatch: amplitude by coarse-share tercile",
                     "no coarse sizer configured (psd.coarse_instrument_tag)", "n/a")
            return
        d = ok[["psd_correction_amplitude", "coarse_scattering_fraction"]].dropna()
        q = pd.qcut(d["coarse_scattering_fraction"], 3, labels=["low", "mid", "high"])
        m = d["psd_correction_amplitude"].groupby(q, observed=True).median()
        ratio = float(m["high"] / m["low"])
        flag = ratio > T["tercile_ratio"]
        cut = json.loads(self.bundle["config_json"]).get("psd", {}).get(
            "impactor_d50_aero_um", self.cfg.psd.impactor_d50_aero_um)
        self.add("A2", 2, "Cut mismatch: amplitude by tercile of the coarse scattering share",
                 f"low {m['low']:.2f}, mid {m['mid']:.2f}, high {m['high']:.2f}; high/low {ratio:.2f} "
                 f"(coarse share terciles at {d['coarse_scattering_fraction'].quantile(1/3):.3f}, "
                 f"{d['coarse_scattering_fraction'].quantile(2/3):.3f}; cut model of this bundle: "
                 + (f"D50 {cut:g} um aerodynamic" if cut > 0 else "none (total inlet)") + ")",
                 "FLAG" if flag else "ok",
                 "the nephelometer sees more coarse particles than the cut model lets through: fit "
                 f"the effective D50 ({ONE_OFF}/sizer_tests/d12_effective_cut.py, d12_cut_fine.py), "
                 "set psd.impactor_d50_aero_um with psd.impactor_note, rename the variant" if flag else "")

    def a3_pressure(self):
        ok = self.retrieved()
        if "stp_factor_mean" in ok and ok["stp_factor_mean"].notna().any():
            F = 1.0 / ok["stp_factor_mean"]
        else:
            f = self.factor()
            if f is None:
                self.add("A3", 2, "Pressure dependence of the amplitude", "no static P/T", "n/a")
                return
            w = f.groupby(pd.Grouper(freq="60s", label="left")).mean()
            w.index = w.index + pd.Timedelta(seconds=30)
            F = w.reindex(ok.index)
        W = pd.DataFrame({"y": np.log(ok["psd_correction_amplitude"]), "x": np.log(F),
                          "alt": ok["alt_mean"], "flight": ok.index.normalize()}).dropna()
        segs = [segments(g["alt"]) for _, g in W.groupby("flight")]
        leg, prof = pd.concat([s[0] for s in segs]), pd.concat([s[1] for s in segs])
        parts, slopes = [], {}
        r = fe_slope(W.y, W.x, W.flight)
        slopes["windows"] = r
        L = W.assign(leg=leg).dropna(subset=["leg"]).groupby(["flight", "leg"]).agg(
            y=("y", "median"), x=("x", "mean")).reset_index()
        slopes["level legs"] = fe_slope(L.y, L.x, L.flight) if len(L) else None
        Pp = W.assign(prof=prof).dropna(subset=["prof"])
        slopes["profiles"] = fe_slope(Pp.y, Pp.x, Pp.flight.astype(str) + "_" + Pp.prof.astype(str)) if len(Pp) else None
        for k, r in slopes.items():
            parts.append(f"{k} {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]" if r else f"{k} n/a")
        best = slopes["profiles"] or slopes["level legs"]
        lo, hi = T["pressure_slope"]
        flag = bool(best) and (best[2] < lo or best[1] > hi)
        basis_sized = bool(best) and abs(best[0]) > 0.8
        self.add("A3", 2, "Pressure dependence: ln(amplitude) on ln F, within profiles and level legs",
                 "; ".join(parts) + f" (F 5-95% {np.exp(W.x.quantile(.05)):.2f}-{np.exp(W.x.quantile(.95)):.2f})",
                 "FLAG" if flag else ("ok" if best else "n/a"),
                 (("a slope near +-1 is the size of a basis error: re-check B1 and B2. " if basis_sized else "")
                  + "outside the -0.4 to -0.8 seen in every campaign so far: document (D11)") if flag else
                 "within the range seen everywhere (D11); the per-window fit absorbs it",
                 "between-window slopes mix instrument effects with vertical gradients; trust the "
                 "within-profile and level-leg estimates")

    def a4_channels(self):
        """A4: which nephelometer channel departs (one-off: t550_pairs.py and the
        K2 rule of d10_anchor_test.py)."""
        b = self.bundle
        ok = self.retrieved()
        cfgb = PipelineConfig._from_dict(json.loads(b["config_json"]))
        grid = b["grid"]
        W = [int(w) for w in cfgb.channels.dry_wvl_sca]
        ho = ok.get("curvature_err_550", pd.Series(dtype=float)).dropna()
        if len(W) < 3:
            self.add("A4", 2, "Nephelometer channel calibration", f"only {len(W)} scattering channels: "
                     "no hold-out and no way to tell one channel from the other", "n/a")
            return
        isara_bridge.import_isara(cfgb.paths.isara_code_dir)
        fs._worker_init(cfgb.paths.isara_code_dir, isara_bridge.build_sizing_state(grid, cfgb))
        cri = isara_bridge._cri_grid(cfgb)
        kp = np.arange(cfgb.isara.kappa_min, 1.4, 0.001)
        rng = np.random.default_rng(3)
        rows = []
        for day, g in ok.groupby(ok.index.normalize()):
            g = g.iloc[np.sort(rng.choice(len(g), min(self.per_flight, len(g)), replace=False))]
            for ts, row in g.iterrows():
                try:
                    it = fs._window_item(ts, row, grid, cfgb, cri, kp, None)
                    it["anchor"] = None          # the archived PSD, not the anchored one
                    sz = isara_bridge.select_sizing(fs._SIZING, it["psd_source"])
                    rri, iri = row["dry_RRI_unitless"], row["dry_IRI_unitless"]
                    d0, n0 = fs.psd_state({}, fs._base(it, sz, (rri, iri)))
                    c = fs.coeffs(d0, n0, rri, iri, row.get("iri_slope_unitless", 0.0), W, it["iri_ref_nm"])
                except Exception:  # noqa: BLE001 - a diagnostic over many windows
                    continue
                rows.append({"day": day, **{w: row[f"Sc{w}_dry_mean"] / c[w][0] for w in W}})
        R = pd.DataFrame(rows)
        if R.empty or R.day.nunique() < 3:
            self.add("A4", 2, "Nephelometer channel calibration", "too few windows", "n/a")
            return
        g = R.groupby("day")[W].median()
        dev = g / g.median() - 1.0
        bad = []
        for day, r in dev.iterrows():
            for w in W:
                others = [o for o in W if o != w]
                if abs(r[w] - r[others].mean()) > T["channel_dev"] and \
                        abs(r[others[0]] - r[others[1]]) < T["channel_agree"]:
                    bad.append((day.strftime("%Y-%m-%d"), w, r[w] - r[others].mean()))
        med = g.median()
        chord = med[W[1]] / np.exp(np.interp(np.log(W[1]), np.log([W[0], W[2]]),
                                             np.log([med[W[0]], med[W[2]]]))) - 1.0
        const = len(ho) > 50 and abs(ho.median()) > T["curvature"]
        qc = [f"{e.get('dates')} drop {e.get('drop_sca_nm')}" for e in self.cfg.channels.channel_qc]
        by = {}
        for d, w, _ in bad:
            by.setdefault(w, []).append(d[5:])
        self.add("A4", 2, "Nephelometer channels: measured / Mie on the archived PSD per channel and flight",
                 "campaign " + ", ".join(f"{w} nm {med[w]:.3f}" for w in W)
                 + f"; middle channel vs the chord of the outer two {chord:+.3f}"
                 + (f"; 550 nm hold-out {ho.median():+.3f}" if len(ho) else "")
                 + "; flagged: " + ("; ".join(f"{w} nm on {len(v)} of {len(g)} flights ({', '.join(v)})"
                                              for w, v in by.items()) or "none"),
                 "FLAG" if bad or const else "ok",
                 ("drop the flagged channel on those dates (channels.channel_qc), or campaign-wide if "
                  "it is flagged on a large share of flights. " if bad else "")
                 + ("a constant curvature beyond the controls (~ -0.013 / +0.01): one channel is "
                    "offset but which one is not identifiable without a reference; note it and check "
                    "the kappa sensitivity. " if const else "")
                 + (f"[configured channel_qc: {'; '.join(qc)}]" if qc else ""),
                 "per-flight deviation from the campaign median (channel minus the mean of the other "
                 "two):\n" + "\n".join(
                     f"{d.strftime('%m-%d')}: " + ", ".join(
                         f"{w} {r[w] - r[[o for o in W if o != w]].mean():+.2f}" for w in W)
                     for d, r in dev.iterrows()))

    def a5_subhinge(self):
        ok = self.retrieved()
        form = json.loads(self.bundle["config_json"]).get("isara", {}).get("psd_correction_form", "scale_slope")
        lo, hi = T["overlap_ok"]
        if form == "anchored" and "psd_anchor_overlap_ratio" in ok:
            R = ok["psd_anchor_overlap_ratio"].dropna()
            C = float(ok["psd_anchor_common_factor"].median()) if "psd_anchor_common_factor" in ok else 1.0
            fl = R.groupby(R.index.normalize()).median()
            flag = not (lo <= R.median() <= hi) or C != 1.0
            self.add("A5", 2, "PSD level at and below 0.2 um (anchored form: R and C)",
                     f"R (SMPS/optical overlap) {R.median():.2f}, flights {fl.min():.2f}-{fl.max():.2f}; "
                     f"C (common factor) {C:g}", "info" if flag else "ok",
                     "R outside 0.8-1.25 is a sizer-specific deficit already applied to the optical "
                     "bins; C != 1 must cite references outside the sizers (psd.common_factor_note)"
                     if flag else "")
        else:
            s = ok["psd_correction_scale"].dropna()
            self.add("A5", 2, "PSD factor below the 0.2 um hinge (V8 form: fitted scale)",
                     f"scale {_q(s)}", "FLAG" if not (lo <= s.median() <= hi) else "ok",
                     "in the V8 form the level below 0.2 um is an extrapolation of the optical fit; "
                     "compare with the SMPS overlap (N1) and the references (N3), then rerun with "
                     "isara.psd_correction_form = 'anchored'")

    def a6_shape(self):
        ok = self.retrieved()
        q = ok["fit_quality_flag"].fillna(0).astype(int)
        share = {name: float(((q & bit) > 0).mean()) for name, bit in
                 (("large slope", fs.FQ_LARGE_SLOPE), ("prior-limited PSD", fs.FQ_PSD_PRIOR_LIMITED),
                  ("large amplitude", fs.FQ_LARGE_AMPLITUDE), ("exact fit (0 dof)", fs.FQ_EXACT_FIT))}
        other = "psd_correction_curvature" if "psd_correction_curvature" in ok and \
            ok["psd_correction_curvature"].notna().any() else "psd_correction_scale"
        d = ok[["psd_correction_slope", other]].dropna()
        r = float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]) if len(d) > 20 else np.nan
        flag = max(share["large slope"], share["prior-limited PSD"]) > T["flag_share"]
        self.add("A6", 2, "Shape degeneracy of the PSD correction",
                 ", ".join(f"{k} {100 * v:.0f}%" for k, v in share.items())
                 + f"; r(slope, {other.split('_')[-1]}) {r:+.2f}; slope {_q(ok['psd_correction_slope'])}",
                 "FLAG" if flag else "ok",
                 "review the sizer shape (N2, N4): the optics cannot separate the correction's "
                 "parameters on many windows" if flag else "")

    def a7_two_sizers(self):
        if not self.compare_path:
            self.add("A7", 2, "Two optical sizers: do their fit states give the same products?",
                     "no second bundle given (--compare-bundle)", "n/a",
                     "run the same campaign with the other sizer as primary and compare")
            return
        with open(self.compare_path, "rb") as f:
            other = pickle.load(f)["results"]
        a, b = self.bundle["results"], other
        idx = a.index[(a["retrieval_qc_flag"] == 0)].intersection(b.index[b["retrieval_qc_flag"] == 0])
        if len(idx) < 30:
            self.add("A7", 2, "Two-sizer agreement", f"{len(idx)} common retrieved windows", "n/a")
            return
        parts, flag = [], False
        for col, name, lim in (("dry_cal_sca_coef_550_m-1", "scattering 550", T["two_sizer_product"]),
                               ("dry_cal_abs_coef_532_m-1", "absorption 532", T["two_sizer_product"]),
                               ("amb_cal_ext_coef_532_m-1", "ambient extinction 532", T["two_sizer_product"]),
                               ("dry_IRI_unitless", "IRI", T["two_sizer_iri"])):
            if col in a and col in b:
                r = float((a.loc[idx, col] / b.loc[idx, col]).median())
                flag |= abs(r - 1.0) > lim
                parts.append(f"{name} {r:.3f}")
        dk = float((a.loc[idx, "kappa_unitless"] - b.loc[idx, "kappa_unitless"]).median())
        self.add("A7", 2, f"Two-sizer agreement (this bundle / {Path(self.compare_path).name})",
                 ", ".join(parts) + f", kappa difference {dk:+.3f} ({len(idx)} windows)",
                 "FLAG" if flag else "ok",
                 "identify the sizer with the shape error using N1-N4" if flag else "")

    # ------------------------------------------------------------------ run
    def run(self, tiers):
        steps = {0: [self.h0_basis_labels, self.h1_keywords, self.h3_placeholders],
                 1: [self.h2_units, self.b1_counting_noise, self.n1_overlap, self.n2_las_step,
                     self.n3_number_references, self.n4_drift, self.n5_saturation,
                     self.o1_second_reference],
                 2: [self.a1_amplitude, self.a2_cut, self.a3_pressure, self.a4_channels,
                     self.a5_subhinge, self.a6_shape, self.a7_two_sizers]}
        for tier in sorted(tiers):
            if tier == 2 and self.retrieved() is None:
                self.add("A*", 2, "Tier 2 (after a first retrieval)", "no results bundle found", "n/a",
                         "run the retrieve stage, or pass --bundle")
                continue
            for step in steps[tier]:
                try:
                    step()
                except Exception as e:  # noqa: BLE001 - one failed check must not hide the others
                    self.add(step.__name__.split("_")[0].upper(), tier, (step.__doc__ or step.__name__)
                             .strip().splitlines()[0], f"check failed: {type(e).__name__}: {e}", "n/a",
                             "fix the check or run its one-off script")
        self.add("B2-B4", 3, "Remote-sensing references (basis of the optics, absolute level, column closure)",
                 "not automated", "manual",
                 f"data access differs per campaign; scripts: {ONE_OFF}/sizer_tests/b3_hsrl_v2.py. Run "
                 "the same code on a campaign of known basis first")
        return self.rows

    def report(self):
        cfg = self.cfg
        n_flag = sum(r.flag == "FLAG" for r in self.rows)
        out = [f"# Campaign intake: {cfg.campaign} {cfg.year} ({cfg.psd.variant_name})", "",
               f"Config `{getattr(self, 'cfg_path', '')}`; merged frame `{cfg.paths.input_pkl}`; bundle "
               f"`{self.bundle.get('path', 'none') if self._bundle is not None else 'not read'}`. "
               f"Generated {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} by `scripts/campaign_intake.py`. "
               "Checks and thresholds: `CAMPAIGN_INTAKE.md` Sect. 3; what each finding leads to: Sect. 4.",
               "", f"**{n_flag} of {len(self.rows)} checks flagged.** A flag is a prompt to look, not a verdict.",
               "", "| id | tier | check | result | flag | action |", "|---|---|---|---|---|---|"]
        for r in self.rows:
            out.append("| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in
                                         (r.id, r.tier, r.question, r.value, r.flag, r.action)) + " |")
        out += ["", "## Details", ""]
        for r in self.rows:
            if r.detail:
                out += [f"### {r.id}", "", "```", r.detail, "```", ""]
        return "\n".join(out)


def _veff_blocks(path, names, dlog, block=30):
    """(t, m, s2) per 30 s block of one raw ICARTT sizer file: mean and
    successive-difference variance of the number concentration summed over
    the bin variables ``names`` (as archived). Blocks with a gap or a
    missing value are skipped."""
    with open(path, errors="replace") as f:
        n = int(f.readline().split(",")[0])
    d = pd.read_csv(path, skiprows=n - 1, encoding="latin-1", skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    if not set(names) <= set(d.columns):
        return None
    t = pd.to_numeric(d.iloc[:, 0], errors="coerce").to_numpy()
    X = d[names].apply(pd.to_numeric, errors="coerce")
    X = X.where(X > -777)
    C = (X * dlog).sum(axis=1, min_count=len(names)).to_numpy()
    rows = []
    for i in range(0, len(C) - block, block):
        c, tt = C[i:i + block], t[i:i + block]
        if np.isnan(c).any() or (np.diff(tt) != 1).any():
            continue
        m, s2 = c.mean(), 0.5 * np.mean(np.diff(c) ** 2)
        if m > 0 and s2 > 0:
            rows.append((tt[0], m, s2))
    return pd.DataFrame(rows, columns=["t", "m", "s2"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--bundle", default=None, help="results bundle (.pkl) for Tier 2; default: the "
                                                   "config's own output bundle")
    ap.add_argument("--compare-bundle", default=None, help="bundle of the same campaign with the other "
                                                           "optical sizer as primary (check A7)")
    ap.add_argument("--tiers", nargs="+", type=int, default=[0, 1, 2], choices=[0, 1, 2])
    ap.add_argument("--windows-per-flight", type=int, default=25, help="windows sampled per flight in A4")
    ap.add_argument("--out", default=None, help="report path (default processing_logs/intake/"
                                                "intake_<config stem>.md)")
    args = ap.parse_args(argv)
    cfg = PipelineConfig.from_json(args.config)
    it = Intake(cfg, args.bundle, args.compare_bundle, args.windows_per_flight)
    it.cfg_path = args.config
    it.run(args.tiers)
    text = it.report()
    out = Path(args.out) if args.out else (Path(__file__).resolve().parent.parent / "processing_logs"
                                           / "intake" / f"intake_{Path(args.config).stem}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(text)
    print(f"\nreport written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
