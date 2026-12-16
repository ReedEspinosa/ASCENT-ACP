"""Merge-stage helpers: revision selection, flag and range masks, adding
instruments to an existing merged frame."""

import pickle

import numpy as np
import pandas as pd
import pytest

from ASCENT_ACP import merge
from ASCENT_ACP.config import PipelineConfig


def _names(files):
    return [f[2] for f in files]


def test_latest_revision_per_flight():
    files = [("DACOM", "2014-07-17", "X-DACOM_P3B_20140717_R0.ict"),          # preliminary, whole day
             ("DACOM", "2014-07-17", "X-DACOM_P3B_20140717_R1_L1.ict"),       # final, as a leg
             ("DACOM", "2014-07-22", "X-DACOM_P3B_20140722_R1_L1.ict"),
             ("DACOM", "2014-07-22", "X-DACOM_P3B_20140722_R1_L2.ict"),
             ("PDS", "2014-07-17", "X-PDS_P3B_20140717_R2.ict"),
             ("PDS", "2014-07-17", "X-PDS_P3B_20140717_R1.ict")]
    kept, dropped = merge.latest_revisions(files)
    assert sorted(dropped) == ["X-DACOM_P3B_20140717_R0.ict", "X-PDS_P3B_20140717_R1.ict"]
    assert len(kept) == 4


def test_legs_with_their_own_revisions_are_all_kept():
    files = [("OPT", "2021-05-13", "A-OPT_HU25_20210513_R1_L1.ict"),
             ("OPT", "2021-05-13", "A-OPT_HU25_20210513_R0_L2.ict"),
             ("OPT", "2021-05-13", "A-OPT_HU25_20210513_R0_L1.ict"),
             ("LAS", "2021-05-13", "A-LAS_HU25_20210513.ict")]
    kept, dropped = merge.latest_revisions(files)
    assert dropped == ["A-OPT_HU25_20210513_R0_L1.ict"]
    assert "A-LAS_HU25_20210513.ict" in _names(kept)


def _co_frame():
    idx = pd.date_range("2013-08-12 12:00", periods=8, freq="1s", tz="UTC")
    return pd.DataFrame({
        "Diode_X_CO_ppbv_DACOM": [100.0, 101.0, 102.0, 103.0, -999.9, 105.0, np.nan, 107.0],
        "Diode_X_CO_Flag_DACOM": [0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, np.nan],
        "Other_Y_CO_ppm": [0.1] * 8,
    }, index=idx)


def test_flag_mask_keeps_only_accepted_values():
    df = _co_frame()
    n = merge.apply_flag_masks(df, [{"value_regex": "_CO_ppbv_DACOM$", "flag_regex": "_CO_Flag_DACOM$",
                                     "keep": [0], "reason": "LGR fill"}])
    # interpolated flag (0.5), LGR (1) and unknown flag (NaN) are dropped
    assert n == {"Diode_X_CO_ppbv_DACOM": 3}
    assert df["Diode_X_CO_ppbv_DACOM"].isna().tolist() == [False, False, True, True, False, False, True, True]
    assert (df["Other_Y_CO_ppm"] == 0.1).all()
    assert df["Diode_X_CO_Flag_DACOM"].notna().sum() == 7           # the flag column itself is kept


def test_valid_range_removes_fill_values():
    df = _co_frame()
    n = merge.apply_valid_ranges(df, [{"column_regex": "_CO_ppbv", "min": 0.0, "max": 106.0}])
    assert n == {"Diode_X_CO_ppbv_DACOM": 2}
    assert np.isnan(df["Diode_X_CO_ppbv_DACOM"].iloc[4]) and np.isnan(df["Diode_X_CO_ppbv_DACOM"].iloc[7])


def test_add_instruments_joins_new_columns_only(tmp_path, monkeypatch):
    idx = pd.date_range("2013-08-12 12:00", periods=6, freq="1s", tz="UTC")
    old = pd.DataFrame({"Opt_Sc550": np.arange(6.0)}, index=idx)
    src, src_meta = tmp_path / "merged_V1.pkl", tmp_path / "merged_V1_meta.pickle"
    old.to_pickle(src)
    pickle.dump({"Data_Info": {"Opt": "x"}}, open(src_meta, "wb"))

    cfg = PipelineConfig(campaign="SEAC4RS", year="2013")
    cfg.paths.input_pkl = str(tmp_path / "merged_V2.pkl")
    cfg.paths.meta_pickle = str(tmp_path / "merged_V2_meta.pickle")
    cfg.merge.valid_ranges = [{"column_regex": "_CO_ppbv", "min": 0.0}]
    monkeypatch.setattr(merge, "stage_files", lambda c, year: (["2013-08-12", "2013-09-30"], "staging"))
    seen = {}

    def fake_merger(**kw):
        seen["instruments"] = kw["master_timeline"]
        add_idx = pd.date_range("2013-08-12 12:00:02", periods=6, freq="1s", tz="UTC")   # 2 rows beyond
        return (pd.DataFrame({"Diode_CO_ppbv": [90.0, -999.0, 92.0, 93.0, 94.0, 95.0]}, index=add_idx),
                {"Data_Info": {"Diode": "y"}})
    monkeypatch.setattr(merge.ict, "icartt_merger", fake_merger)
    monkeypatch.setattr(merge, "_merge_meta_dicts",
                        lambda metas: {"Data_Info": {k: v for m in metas for k, v in m["Data_Info"].items()}})

    out = merge.add_instruments(cfg, ["DACOM"], src, src_meta)
    new = pd.read_pickle(out)
    assert list(new.columns) == ["Opt_Sc550", "Diode_CO_ppbv"]
    pd.testing.assert_series_equal(new["Opt_Sc550"], old["Opt_Sc550"])       # existing data untouched
    assert new.index.equals(old.index)                                      # no rows added
    np.testing.assert_array_equal(new["Diode_CO_ppbv"].to_numpy(), [np.nan, np.nan, 90.0, np.nan, 92.0, 93.0])
    assert set(pickle.load(open(cfg.paths.meta_pickle, "rb"))["Data_Info"]) == {"Opt", "Diode"}
    pd.testing.assert_frame_equal(pd.read_pickle(src), old)                  # source file untouched
    # only the merged frame's own date is merged, and nothing is overwritten by default
    assert seen["instruments"][0].startswith("2013-08-12")
    with pytest.raises(FileExistsError):
        merge.add_instruments(cfg, ["DACOM"], src, src_meta)
    cfg.paths.input_pkl = str(src)
    with pytest.raises((ValueError, FileExistsError)):
        merge.add_instruments(cfg, ["DACOM"], src, src_meta, force=True)


# --------------------------------------------------------------------------- #
# flights that land after UTC midnight
# --------------------------------------------------------------------------- #
def _ict(path, t0, t1, step=60):
    """Minimal ICARTT file: one variable, times t0..t1 (s after midnight of the file date)."""
    header = ["5, 1001", "PI", "X", "var, 1", "Start_UTC, x"]
    rows = [f"{t}, 1.0" for t in range(int(t0), int(t1) + 1, step)]
    path.write_text("\n".join(header + rows) + "\n")


def _midnight_cfg(tmp_path, marker="HSK"):
    cfg = PipelineConfig(campaign="TEST", year="2016")
    cfg.merge.icartt_dir = str(tmp_path)
    cfg.merge.filename_regex = r"^T-(?P<instr>[A-Z]+)_DC8_(?P<date>\d{8})_R\d+(_L\d)?\.ict$"
    cfg.merge.flight_marker_instrument = marker
    cfg.merge.instruments = []
    cfg.merge.staging_dir = str(tmp_path / "staging")
    return cfg


def test_timeline_follows_a_flight_past_utc_midnight(tmp_path):
    src = tmp_path / "ict"
    src.mkdir()
    _ict(src / "T-HSK_DC8_20160501_R0.ict", 83100, 111360)      # 23:05 -> 06:56 next day
    _ict(src / "T-OPT_DC8_20160501_R0.ict", 83200, 111000)
    _ict(src / "T-HSK_DC8_20160502_R0.ict", 82800, 85000)       # next flight, lands before midnight
    _ict(src / "T-OPT_DC8_20160502_R0.ict", 82900, 84900)
    cfg = _midnight_cfg(tmp_path)
    cfg.merge.icartt_dir = str(src)
    dates, staging = merge.stage_files(cfg, "2016")
    assert dates == ["2016-05-01", "2016-05-02"]

    assert merge.date_end_seconds(cfg, staging, "2016-05-01") == 111360
    d, start, end = merge.date_timeline(cfg, staging, "2016-05-01")
    assert start == "2016-05-01 00:00:00"
    assert end == "2016-05-02 07:01:00"                          # last record + 300 s
    # a directory of its own with only that date's files, so that the engine,
    # which picks files by the dates the timeline spans, leaves the next flight out
    assert d != staging
    import os
    assert sorted(os.listdir(d)) == ["T-HSK_DC8_20160501_R0.ict", "T-OPT_DC8_20160501_R0.ict"]

    # a flight inside its UTC day keeps the one-day timeline and the shared directory
    assert merge.date_timeline(cfg, staging, "2016-05-02") == (
        staging, "2016-05-02 00:00:00", "2016-05-02 23:59:59")


def test_timeline_without_marker_file_uses_the_other_files(tmp_path):
    src = tmp_path / "ict"
    src.mkdir()
    _ict(src / "T-OPT_DC8_20160418_R0.ict", 83000, 99980)
    cfg = _midnight_cfg(tmp_path)
    cfg.merge.icartt_dir = str(src)
    _, staging = merge.stage_files(cfg, "2016")
    assert merge.date_timeline(cfg, staging, "2016-04-18")[2] == "2016-04-19 03:51:20"


def test_timeline_extension_is_capped(tmp_path):
    src = tmp_path / "ict"
    src.mkdir()
    _ict(src / "T-HSK_DC8_20160418_R0.ict", 83000, 400000, step=3600)   # corrupt time column
    cfg = _midnight_cfg(tmp_path)
    cfg.merge.icartt_dir = str(src)
    _, staging = merge.stage_files(cfg, "2016")
    assert merge.date_timeline(cfg, staging, "2016-04-18")[2] == "2016-04-19 12:00:00"


def test_concat_combines_rows_two_dates_share():
    i1 = pd.date_range("2016-05-01 23:59:58", periods=4, freq="1s", tz="UTC")     # into 05-02
    i2 = pd.date_range("2016-05-02 00:00:00", periods=3, freq="1s", tz="UTC")
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [np.nan] * 4}, index=i1)
    b = pd.DataFrame({"x": [np.nan, np.nan, 9.0], "y": [5.0, 6.0, 7.0]}, index=i2)
    out = merge._concat_dates([a, b])
    assert out.index.is_unique and out.index.is_monotonic_increasing and len(out) == 5
    assert out["x"].tolist() == [1.0, 2.0, 3.0, 4.0, 9.0]        # the flight in the air wins
    assert out["y"].tolist()[2:] == [5.0, 6.0, 7.0]              # and the other columns are kept


def test_takeoff_day_keeps_a_flight_together():
    from ASCENT_ACP import flights
    i1 = pd.date_range("2021-05-13 22:00", "2021-05-14 02:00", freq="1s", tz="UTC")
    i2 = pd.date_range("2021-05-14 15:00", "2021-05-14 16:00", freq="1s", tz="UTC")
    df = pd.DataFrame({"x": 1.0}, index=i1.append(i2))
    w = pd.DatetimeIndex(["2021-05-13 23:00:30", "2021-05-14 01:00:30", "2021-05-14 15:30:30"], tz="UTC")
    day = flights.takeoff_day(w, df, PipelineConfig())
    assert list(day.strftime("%Y-%m-%d")) == ["2021-05-13", "2021-05-13", "2021-05-14"]
    # a flight inside its UTC day: identical to the UTC date
    i3 = pd.date_range("2021-05-13 12:00", periods=600, freq="1s", tz="UTC")
    assert (flights.takeoff_day(i3[::60], pd.DataFrame({"x": 1.0}, index=i3), PipelineConfig())
            == i3[::60].normalize()).all()


# --------------------------------------------------------------------------- #
# missing-data indicators and detection-limit flags (ISSUES.md Sect. 1 and 2)
# --------------------------------------------------------------------------- #
def _ict_full(path, title, independent, variables, missing, rows, flags=True):
    """ICARTT FFI 1001 file with the full header: scale factors, missing
    values and the detection-limit flag lines."""
    head = ["PI", "Org", title, "MISSION", "1, 1", "2016, 05, 01, 2017, 01, 01", "1",
            independent, str(len(variables)), ", ".join(["1"] * len(variables)),
            ", ".join(str(m) for m in missing), *variables, "0"]
    normal = ["PI_CONTACT_INFO: none"]
    if flags:
        normal += ["ULOD_FLAG: -7777", "LLOD_FLAG: -8888"]
    names = [independent.split(",")[0]] + [v.split(",")[0] for v in variables]
    normal += [",".join(names)]
    head += [str(len(normal)), *normal]
    path.write_text("\n".join([f"{len(head) + 1}, 1001", *head, *rows]) + "\n")


def test_flags_do_not_reach_the_merged_frame(tmp_path):
    """A 60 s column with below-detection flags next to real values, and a
    1 Hz temperature that passes through -9.00: no flag, no ramp toward a
    flag, and the real -9.00 stays (the engine used to delete it)."""
    src = tmp_path / "ict"
    src.mkdir()
    t0 = 36000
    hsk = [f"{t0 + i}, {-8.5 - 0.25 * (i // 100)}" for i in range(600)]     # -8.5 ... -9.75
    hsk[300] = f"{t0 + 300}, -9999"                                        # declared missing
    _ict_full(src / "T-HSK_DC8_20160501_R0.ict", "Housekeeping", "Start_UTC, seconds",
              ["Static_Air_Temp, degC"], [-9999], hsk)
    slow_vals = [1.0, -8888, 3.0, 4.0, -9999, 6.0, -7777, 8.0, 9.0, 10.0]
    slow = [f"{t0 + 60 * k}, {v}" for k, v in enumerate(slow_vals)]
    _ict_full(src / "T-AMS_DC8_20160501_R0.ict", "Slow instrument", "Start_UTC, seconds",
              ["f60, 1"], [-9999], slow)

    cfg = _midnight_cfg(tmp_path)
    cfg.merge.icartt_dir = str(src)
    cfg.merge.n_workers = 1
    cfg.paths.input_pkl = str(tmp_path / "merged.pkl")
    cfg.paths.meta_pickle = str(tmp_path / "merged_meta.pickle")
    df = pd.read_pickle(merge.run_merge(cfg))

    assert merge.flag_residue(df) == {}
    f60 = df[[c for c in df.columns if c.endswith("f60")][0]].dropna()
    assert f60.min() >= 1.0 and f60.max() <= 10.0                # no ramp toward a flag
    sec = (f60.index - pd.Timestamp("2016-05-01", tz="UTC")).total_seconds() - t0
    got = dict(zip(sec.astype(int), f60))
    for k, v in enumerate(slow_vals):
        if v > 0:
            assert got[60 * k] == v                              # every real sample, at its time
    assert not any(60 < s < 120 for s in got)                    # nothing next to the flagged sample
    assert got[150] == pytest.approx(3.5)                        # interpolated between real samples

    temp = df[[c for c in df.columns if c.endswith("Static_Air_Temp")][0]]
    assert int((temp == -9.0).sum()) == 100                      # the real -9.00 block is intact
    assert int(temp.notna().sum()) == 599 and temp.min() == -9.75


def test_flag_residue_reports_codes_left_as_numbers():
    df = pd.DataFrame({"a": [1.0, -8888.0, -7777.0, 2.0], "b": [-999.0, 0.0, -9.0, -99.0],
                       "c": [1.0, 2.0, 3.0, 4.0], "d": ["x", "y", "z", "w"]})
    assert merge.flag_residue(df) == {"a": 2, "b": 1}


def test_date_masks_take_whole_flights_including_the_hours_after_midnight():
    idx = pd.DatetimeIndex(["2019-08-26 20:00", "2019-08-27 02:00", "2019-08-27 20:00"], tz="UTC")
    df = pd.DataFrame({"T_LAScold_bin00_stdPT": [1.0, 2.0, 3.0], "T_nLAScold_stdPT": [4.0, 5.0, 6.0]}, index=idx)
    e = {"column_regex": r"_LAScold_bin\d+_stdPT$", "dates": ["2019-08-26"], "reason": "x"}
    assert merge.apply_date_masks(df, [e]) == {(e["column_regex"], "2019-08-26"): 2}
    assert df["T_LAScold_bin00_stdPT"].isna().tolist() == [True, True, False]
    assert df["T_nLAScold_stdPT"].notna().all()
    with pytest.raises(ValueError):
        merge.apply_date_masks(df, [{"column_regex": "nothing", "dates": ["2019-08-26"]}])
