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
