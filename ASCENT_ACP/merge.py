"""Campaign-agnostic ICARTT -> merged-pickle stage.

Config-driven generalization of the former ``run_full_activate_merge.py``
wrapper: instrument set, filename pattern, source directory and timeline spacing
all come from ``MergeConfig``. The merge engine
(``icartt_read_and_merge.icartt_merger``) is called unchanged.

Memory-safe by construction: a year-long native-cadence master timeline would
exhaust RAM, so each flight date is merged on its own timeline and the
(already dropna'd) per-date frames are row-concatenated. The timeline of a
date runs from 00:00:00 UTC to 23:59:59, or to the end of that date's flight
when it lands after UTC midnight (``date_timeline``): ICARTT times count
seconds from midnight of the takeoff date and simply exceed 86400. Until
2026-12-11 every date stopped at 23:59:59, which dropped 70% of the KORUS-AQ
flight time and 8.5% of SEAC4RS.
"""

import argparse
import os
import pickle
import re
import time
import traceback
from pathlib import Path

import pandas as pd

import icartt_read_and_merge as ict
from icartt_read_and_merge.icartt_read_and_merge import _ALL_NINES, _merge_meta_dicts

from . import icartt_headers
from .config import PipelineConfig


def merged_pickle_path(cfg):
    """Pre-shift merged pickle path: input_pkl with any '_timeShifted' removed."""
    p = Path(cfg.paths.input_pkl)
    return p.with_name(p.name.replace("_timeShifted", ""))


def _staging_dir(cfg):
    return cfg.merge.staging_dir or f"/tmp/{cfg.campaign}_merge_staging"


def stage_files(cfg, year):
    """Symlink the configured instruments for ``year`` into staging; return dates.

    Files are matched by ``cfg.merge.filename_regex`` (named groups ``instr``,
    ``date``). A file is kept only if ``instr`` is in ``cfg.merge.instruments``
    (empty list = keep all) and ``date`` parses to the requested year.
    """
    staging = _staging_dir(cfg)
    os.makedirs(staging, exist_ok=True)
    for f in os.listdir(staging):
        os.unlink(os.path.join(staging, f))

    regex = re.compile(cfg.merge.filename_regex)
    # case-insensitive instrument match: some archives mix filename case
    # for the same instrument (DISCOVER-AQ 2011 discoveraq-large-scat vs
    # DISCOVERAQ-LARGE-SCAT are different flights of one instrument)
    keep_instr = {i.upper() for i in cfg.merge.instruments}
    # deployment labels may carry a suffix beyond the calendar year
    # (DISCOVER-AQ "2013TX"/"2013CA"); match on the 4-digit prefix -- the
    # per-deployment icartt_dir already scopes which files are visible
    ym = re.match(r"\d{4}", str(year))
    target_year = ym.group(0) if ym else str(year)
    matched = []
    for fname in sorted(os.listdir(cfg.merge.icartt_dir)):
        m = regex.match(fname)
        if not m:
            continue
        if keep_instr and m.group("instr").upper() not in keep_instr:
            continue
        dt = pd.to_datetime(m.group("date"), format=cfg.merge.date_format)
        if f"{dt.year}" != target_year:
            continue
        matched.append((m.group("instr").upper(), dt.strftime("%Y-%m-%d"), fname))
    keep, superseded = latest_revisions(matched)
    if superseded:
        print(f"Skipping {len(superseded)} superseded revisions: " + ", ".join(superseded))
    dates = set()
    for _, iso, fname in keep:
        os.symlink(os.path.join(cfg.merge.icartt_dir, fname),
                   os.path.join(staging, fname))
        dates.add(iso)
    print(f"Staged {len(keep)} files for {year} into {staging} ({len(dates)} flight dates)")
    return sorted(dates), staging


_TIMELINE_PAD_S = 300.0              # kept after the last marker record
_MAX_PAST_MIDNIGHT_S = 12 * 3600.0   # guard against a corrupt time column


def date_end_seconds(cfg, staging, iso):
    """Last record of the staged files dated ``iso``, in seconds after UTC
    midnight of ``iso`` (above 86400 when the flight lands the next day).

    Taken from the flight-marker instrument's files of that date; from all
    of the date's files where the marker has none. None if nothing is read.
    """
    regex = re.compile(cfg.merge.filename_regex)
    marker = (cfg.merge.flight_marker_instrument or "").upper()
    ends = {True: [], False: []}
    if not os.path.isdir(staging):
        return None
    for fname in sorted(os.listdir(staging)):
        m = regex.match(fname)
        if not m:
            continue
        if pd.to_datetime(m.group("date"), format=cfg.merge.date_format).strftime("%Y-%m-%d") != iso:
            continue
        path = os.path.join(staging, fname)
        try:
            n_header = int(open(path).readline().split(",")[0])
            t1 = icartt_headers._file_time_range(path, n_header)[1]
        except (ValueError, OSError):
            continue
        if t1 is not None and t1 == t1:
            ends[m.group("instr").upper() == marker].append(float(t1))
    use = ends[True] or ends[False]
    return max(use) if use else None


def date_timeline(cfg, staging, iso):
    """(directory, start, end) of the master timeline for flight date ``iso``.

    A date whose flight ends before UTC midnight keeps the one-day timeline
    on the shared staging directory. A date whose flight ends after midnight
    gets a timeline to its last record (+ ``_TIMELINE_PAD_S``) and a
    directory of its own that holds only that date's files: the merge engine
    selects files by the dates the timeline spans, and the next date's files
    belong to the next flight.
    """
    start, end = f"{iso} 00:00:00", f"{iso} 23:59:59"
    t1 = date_end_seconds(cfg, staging, iso)
    if t1 is None or t1 <= 86399.0:
        return staging, start, end
    t1 = min(t1 + _TIMELINE_PAD_S, 86400.0 + _MAX_PAST_MIDNIGHT_S)
    end = (pd.Timestamp(iso) + pd.Timedelta(seconds=int(-(-t1 // 1)))).strftime("%Y-%m-%d %H:%M:%S")
    regex = re.compile(cfg.merge.filename_regex)
    one = os.path.join(staging.rstrip("/") + "_bydate", iso.replace("-", ""))
    os.makedirs(one, exist_ok=True)
    for f in os.listdir(one):
        os.unlink(os.path.join(one, f))
    for fname in sorted(os.listdir(staging)):
        m = regex.match(fname)
        if m and pd.to_datetime(m.group("date"), format=cfg.merge.date_format).strftime("%Y-%m-%d") == iso:
            os.symlink(os.path.realpath(os.path.join(staging, fname)), os.path.join(one, fname))
    print(f"  {iso}: flight ends after UTC midnight; timeline to {end}", flush=True)
    return one, start, end


def _concat_dates(frames):
    """Row-concatenate per-date frames. Where two dates hold the same
    timestamp (one flight's tail after midnight and the next date's first
    records) the rows are combined, first non-missing value per column."""
    df = pd.concat(frames, axis=0).sort_index(kind="stable")
    dup = df.index.duplicated(keep=False)
    n_dup = int(df.index.duplicated().sum())
    if n_dup:
        print(f"WARNING: {n_dup} timestamps occur in two per-date frames; combined "
              "(first non-missing value per column)")
        merged = df[dup].groupby(level=0).first()
        df = pd.concat([df[~dup], merged], axis=0).sort_index(kind="stable")
    return df


_REVISION = re.compile(r"_R(\d+)(?=[_.])")


_LEG = re.compile(r"_L(\d+)(?=[_.])")


def latest_revisions(files):
    """Drop superseded ICARTT revisions (``_R<n>``) of the same flight.

    An archive can hold a preliminary R0 next to the final R1 of one flight
    (DISCOVER-AQ 2014 DACOM: ``..._R0.ict`` and ``..._R1_L1.ict``), and
    merging both would mix them. Per (instrument, date, leg) the highest
    revision is kept; a whole-day file and per-leg files of the same
    instrument and date count as the same flight(s), so whichever of the two
    forms has the lower revision is dropped. Legs with different revisions
    of their own are all kept. ``files`` is a list of (instrument, date,
    filename); returns (kept, superseded filenames). No revision token = -1.
    """
    def rev(fname):
        m = _REVISION.search(fname)
        return int(m.group(1)) if m else -1

    def leg(fname):
        m = _LEG.search(fname)
        return int(m.group(1)) if m else 0

    best, best_form = {}, {}
    for instr, iso, fname in files:
        k = (instr, iso, leg(fname))
        best[k] = max(best.get(k, -1), rev(fname))
        form = (instr, iso, leg(fname) > 0)       # whole-day vs per-leg files
        best_form[form] = max(best_form.get(form, -1), rev(fname))

    def keep(f):
        instr, iso, fname = f
        if rev(fname) != best[(instr, iso, leg(fname))]:
            return False
        other = best_form.get((instr, iso, not leg(fname) > 0))
        return other is None or rev(fname) >= other

    kept = [f for f in files if keep(f)]
    return kept, [f[2] for f in files if not keep(f)]


def apply_flag_masks(df, flag_masks):
    """Set values to NaN where their flag column is not an accepted value.

    ``flag_masks`` entries: {"value_regex", "flag_regex", "keep": [values],
    "reason"}; both regexes are searched in the merged column names and must
    each select columns of the same instrument title (same prefix). Flags
    interpolated onto the master timeline (non-integer between two values)
    count as not accepted. Returns the number of values masked per column.
    """
    out = {}
    for e in flag_masks or []:
        v_re, f_re = re.compile(e["value_regex"]), re.compile(e["flag_regex"])
        flags = [c for c in df.columns if f_re.search(c)]
        for vcol in [c for c in df.columns if v_re.search(c) and c not in flags]:
            # the flag column sharing the longest prefix with the value column
            fcol = max(flags, key=lambda c: len(os.path.commonprefix([c, vcol])), default=None)
            if fcol is None:
                continue
            flag = pd.to_numeric(df[fcol], errors="coerce")
            ok = pd.Series(False, index=df.index)
            for k in e["keep"]:
                ok |= (flag - float(k)).abs() < 1e-6
            bad = ~ok & df[vcol].notna()
            df.loc[bad, vcol] = float("nan")
            out[vcol] = int(bad.sum())
    return out


def run_merge(cfg, dates=None):
    """Merge ``cfg.year`` ICARTT files to the pre-shift pickle; return its path.

    ``dates`` (optional list of YYYY-MM-DD) restricts which flight dates to merge.
    Writes ``<merged>.pkl`` and ``<meta_pickle>``.
    """
    year = cfg.year
    all_dates, staging = stage_files(cfg, year)
    if dates:
        sel = set(dates)
        all_dates = [d for d in all_dates if d in sel]
    if not all_dates:
        raise RuntimeError(f"No flight dates to merge for {year}")

    step = cfg.merge.master_timeline_step_s
    exclude = [re.compile(p) for p in cfg.merge.exclude_regexes]
    frames, metas, failed = [], [], []
    for i, iso in enumerate(all_dates, 1):
        t0 = time.time()
        print(f"\n##### [{year}] {iso} ({i}/{len(all_dates)}) #####", flush=True)
        try:
            src, t_start, t_end = date_timeline(cfg, staging, iso)
            df, meta = ict.icartt_merger(
                icartt_directory=src,
                mode_input=cfg.merge.merge_mode,
                master_timeline=[t_start, t_end, step],
                pickle_directory=None,
                prefix_instr_name=cfg.merge.prefix_instr_name,
                n_workers=cfg.merge.n_workers,
            )
        except Exception:
            print(f"!!!!! [{year}] {iso} FAILED:\n{traceback.format_exc()}", flush=True)
            failed.append(iso)
            continue
        frames.append(df)
        metas.append(meta)
        print(f"##### [{year}] {iso} done: {df.shape[0]} x {df.shape[1]} "
              f"in {time.time() - t0:.0f} s", flush=True)

    if not frames:
        raise RuntimeError(f"No dates merged successfully for {year}")

    df_year = _concat_dates(frames)
    del frames
    if exclude:
        drop = [c for c in df_year.columns if any(p.search(c) for p in exclude)]
        if drop:
            print(f"[{year}] dropping {len(drop)} excluded columns")
            df_year = df_year.drop(columns=drop)
    _apply_masks(df_year, cfg, year)
    meta_year = _merge_meta_dicts(metas)

    out_pkl = merged_pickle_path(cfg)
    out_meta = Path(cfg.paths.meta_pickle)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    df_year.to_pickle(out_pkl)
    with open(out_meta, "wb") as f:
        pickle.dump(meta_year, f)
    print(f"\n===== [{year}] saved {out_pkl}: {df_year.shape[0]} x {df_year.shape[1]}, "
          f"{df_year.index.min()} .. {df_year.index.max()}")
    if failed:
        print(f"===== [{year}] FAILED dates: {failed}")
    return out_pkl


def apply_valid_ranges(df, valid_ranges):
    """Set values outside [min, max] to NaN in the columns each entry's
    ``column_regex`` selects; returns the number masked per column."""
    out = {}
    for e in valid_ranges or []:
        rx = re.compile(e["column_regex"])
        for col in [c for c in df.columns if rx.search(c)]:
            v = pd.to_numeric(df[col], errors="coerce")
            bad = pd.Series(False, index=df.index)
            if e.get("min") is not None:
                bad |= v < float(e["min"])
            if e.get("max") is not None:
                bad |= v > float(e["max"])
            if bad.any():
                df.loc[bad, col] = float("nan")
            out[col] = int(bad.sum())
    return out


def apply_date_masks(df, date_masks):
    """Set the columns each entry's ``column_regex`` selects to NaN on its
    ``dates`` (takeoff days); returns the number masked per (column regex,
    date). A row belongs to the UTC date 8 h before it, which keeps the hours
    after midnight with the flight that took off the evening before."""
    out = {}
    day = (df.index - pd.Timedelta(hours=8)).strftime("%Y-%m-%d")
    for e in date_masks or []:
        rx = re.compile(e["column_regex"])
        cols = [c for c in df.columns if rx.search(c)]
        if not cols:
            raise ValueError(f"date_masks: no column matches {e['column_regex']!r}")
        for d in e["dates"]:
            rows = day == d
            out[(e["column_regex"], d)] = int(df.loc[rows, cols].notna().sum().sum())
            df.loc[rows, cols] = float("nan")
    return out


def flag_residue(df):
    """{column: count} of cells that still hold a missing-data indicator or
    a detection-limit flag as a number: -7777, -8888 or an all-nines value
    of at least three digits (-999, -9999.99, ...). The merge engine removes
    these from each file against its own header (since 2026-12-14); a hit
    here means a file carries a code its header does not declare."""
    codes = [-7777.0, -8888.0, *_ALL_NINES]
    out = {}
    for col in df.columns:
        v = df[col]
        if not pd.api.types.is_numeric_dtype(v):
            continue
        n = int(v.isin(codes).sum())
        if n:
            out[col] = n
    return out


def _apply_masks(df, cfg, year):
    for col, n in apply_valid_ranges(df, cfg.merge.valid_ranges).items():
        print(f"[{year}] valid range: {n} values of {col} set to missing")
    for col, n in apply_flag_masks(df, cfg.merge.flag_masks).items():
        print(f"[{year}] flag mask: {n} values of {col} set to missing")
    for (rx, d), n in apply_date_masks(df, cfg.merge.date_masks).items():
        print(f"[{year}] date mask: {n} values of {rx} on {d} set to missing")
    for col, n in flag_residue(df).items():
        print(f"!!!!! [{year}] {n} values of {col} equal a missing-data or detection-limit "
              "code; its files use a code their headers do not declare")


def add_instruments(cfg, tokens, source_pkl, source_meta, force=False):
    """Add the columns of ``tokens`` (instrument tokens) to an existing
    merged frame without re-merging the other instruments.

    Each instrument is put on the per-date master timeline independently by
    the merge engine, so merging the new tokens alone and joining them onto
    the existing rows gives what a full re-merge would for those columns,
    and leaves every existing column bit-identical (which keeps a version
    regression clean). Reads ``source_pkl``/``source_meta`` and writes the
    config's merged pickle and meta pickle; refuses to overwrite either
    unless ``force``. Rows the new instruments have alone are dropped.
    """
    import copy

    out_pkl, out_meta = merged_pickle_path(cfg), Path(cfg.paths.meta_pickle)
    for p in (out_pkl, out_meta):
        if p.exists() and not force:
            raise FileExistsError(f"{p} exists; pass force=True (--force) to overwrite")
    if Path(source_pkl).resolve() == out_pkl.resolve():
        raise ValueError("source and output merged pickle are the same file; give the "
                         "config a new input_pkl/meta_pickle name")
    df = pd.read_pickle(source_pkl)
    with open(source_meta, "rb") as f:
        meta = pickle.load(f)

    sub = copy.deepcopy(cfg)
    sub.merge.instruments = list(tokens)
    year = cfg.year
    all_dates, staging = stage_files(sub, year)
    # a flight date is in the frame if any of its rows is, including the
    # hours after midnight of a flight that took off the day before
    have = set(df.index.normalize().strftime("%Y-%m-%d"))
    have |= set((df.index - pd.Timedelta(hours=12)).normalize().strftime("%Y-%m-%d"))
    dates = [d for d in all_dates if d in have]
    print(f"[{year}] adding {tokens}: {len(dates)} of {len(have)} merged dates have files "
          f"({len(all_dates) - len(dates)} file dates not in the merged frame)")
    exclude = [re.compile(p) for p in cfg.merge.exclude_regexes]
    frames, metas, failed = [], [meta], []
    for i, iso in enumerate(dates, 1):
        try:
            src, t_start, t_end = date_timeline(sub, staging, iso)
            d, m = ict.icartt_merger(
                icartt_directory=src, mode_input=cfg.merge.merge_mode,
                master_timeline=[t_start, t_end, cfg.merge.master_timeline_step_s],
                pickle_directory=None, prefix_instr_name=cfg.merge.prefix_instr_name,
                n_workers=cfg.merge.n_workers)
        except Exception:
            print(f"!!!!! [{year}] {iso} FAILED:\n{traceback.format_exc()}", flush=True)
            failed.append(iso)
            continue
        frames.append(d)
        metas.append(m)
        print(f"##### [{year}] {iso} ({i}/{len(dates)}): {d.shape[0]} x {d.shape[1]}", flush=True)
    if not frames:
        raise RuntimeError(f"No dates merged for {tokens}")
    add = _concat_dates(frames)
    add = add.drop(columns=[c for c in add.columns if any(p.search(c) for p in exclude)])
    clash = [c for c in add.columns if c in df.columns]
    if clash:
        raise ValueError(f"columns already in the merged frame: {clash[:5]}")
    _apply_masks(add, cfg, year)
    n_before = df.shape[1]
    df = df.join(add, how="left")
    for c in add.columns:
        print(f"[{year}] {c}: {int(df[c].notna().sum())} of {len(df)} rows")
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_pkl)
    with open(out_meta, "wb") as f:
        pickle.dump(_merge_meta_dicts(metas), f)
    print(f"===== [{year}] saved {out_pkl}: {df.shape[0]} x {df.shape[1]} "
          f"({df.shape[1] - n_before} new columns)")
    if failed:
        print(f"===== [{year}] FAILED dates: {failed}")
    return out_pkl


def main(argv=None):
    ap = argparse.ArgumentParser(description="ICARTT -> merged pickle (campaign-agnostic)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--dates", nargs="*", default=None, help="restrict to YYYY-MM-DD dates")
    ap.add_argument("--add", nargs="+", default=None, metavar="TOKEN",
                    help="add these instrument tokens to an existing merged pickle "
                         "(--from) instead of merging everything")
    ap.add_argument("--from", dest="source", default=None,
                    help="existing merged pickle to add to (its meta pickle is "
                         "<name>_meta.pickle next to it unless --from-meta)")
    ap.add_argument("--from-meta", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite the output of --add")
    args = ap.parse_args(argv)
    cfg = PipelineConfig.from_json(args.config)
    if args.add:
        if not args.source:
            ap.error("--add needs --from <existing merged pickle>")
        src_meta = args.from_meta or str(Path(args.source).with_name(
            Path(args.source).stem + "_meta.pickle"))
        add_instruments(cfg, args.add, args.source, src_meta, force=args.force)
    else:
        run_merge(cfg, dates=args.dates)


if __name__ == "__main__":
    main()
