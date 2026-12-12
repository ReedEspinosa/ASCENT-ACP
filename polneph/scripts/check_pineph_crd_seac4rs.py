"""PI-Neph beta per wavelength vs NOAA cavity-ringdown dry extinction minus PSAP absorption.

Checks the relative level of the three PI-Neph channels against an
independent instrument (TSI has no 700 nm on SEAC4RS). Uses each channel's
own slots, chamber RH < 40%, CRD > 20 Mm^-1. Both on a common STP basis.
CRD sits behind its own ~1.7 um impactor, so PI-Neph/CRD > 1 is expected
where there is coarse mode; the comparison between channels is the point.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import ingest  # noqa: E402


def main():
    rows = []
    for day in ingest.seac4rs_days():
        try:
            pin = ingest.read_pineph_seac4rs(day)
            crd = ingest.read_noaa_ext(day)
            opt = ingest.read_large_optical(day)
        except (FileNotFoundError, ValueError):
            continue
        t = crd["UTC"]
        out = {}
        for wl, col, acol in ((473, None, "Abs470_total"), (532, "ext_dry_532nm", "Abs532_total"),
                              (671, "ext_dry_662nm", None)):
            ch = pin[wl]
            if wl == 473:
                # interpolate CRD 405/532 to 473 with the 405/532 extinction Angstrom exponent
                e1, e2 = crd["ext_dry_405nm"], crd["ext_dry_532nm"]
                ae = -np.log(e1 / e2) / np.log(405 / 532)
                ext = e2 * (473 / 532) ** (-ae)
            elif wl == 671:
                ext = crd[col] * (671 / 662) ** (-(-np.log(crd["ext_dry_532nm"] / crd[col]) / np.log(532 / 662)))
            else:
                ext = crd[col]
            ab = np.interp(t, opt["UTC_mid"], opt[acol]) if acol else 0.5 * np.interp(t, opt["UTC_mid"], opt["Abs532_total"])
            sca = (ext - np.nan_to_num(ab)) * ingest.PI_NEPH_PER_LARGE
            ratio = []
            for a, b, s, rh in zip(ch.start, ch.end, ch.scat, ch.rh):
                sel = (t >= a) & (t < b) & np.isfinite(sca)
                if sel.sum() < 3 or not (rh < 40) or not np.isfinite(s):
                    continue
                m = sca[sel].mean()
                if m > 20:
                    ratio.append(s / m)
            out[wl] = np.median(ratio) if len(ratio) > 10 else np.nan
        rows.append((day, out))
        print(day, " ".join(f"{wl}: {v:.3f}" for wl, v in out.items()),
              f"| 671/532 {out[671] / out[532]:.3f}  473/532 {out[473] / out[532]:.3f}")
    r = np.array([[o[473], o[532], o[671]] for _, o in rows])
    rel = r / r[:, 1:2]
    med = np.nanmedian(rel, 0)
    print("median over flights 473/532/671:", np.round(np.nanmedian(r, 0), 3),
          " ratio-to-532:", np.round(med, 3))
    # spectral level factors: multiply PI-Neph F11 at wl by 1/(ratio_wl / ratio_532)
    import json
    fac = {}
    for (day, o), q in zip(rows, rel):
        fac[day] = {str(wl): float(1.0 / (v if np.isfinite(v) else m)) for wl, v, m in zip((473, 532, 671), q, med)}
        fac[day]["source"] = "crd" if np.isfinite(q).all() else "campaign_median"
    out = Path(__file__).resolve().parents[1] / "data" / "level"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"note": "PI-Neph spectral level factors relative to 532 nm from NOAA CRD dry extinction minus PSAP "
                       "absorption (check_pineph_crd_seac4rs.py); multiply archived F11 by the factor.",
               "campaign_median_ratio": dict(zip(("473", "532", "671"), map(float, med))),
               "factors": fac}, open(out / "seac4rs_crd_spectral.json", "w"), indent=1)


if __name__ == "__main__":
    main()
