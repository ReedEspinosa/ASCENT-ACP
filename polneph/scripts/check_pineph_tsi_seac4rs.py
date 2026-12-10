"""PI-Neph (R1) vs LARGE TSI scattering at 532 nm, SEAC4RS.

Uses only SCAT rows where 532 nm was actually measured (matched to the
P11-532 file times), averages TSI over each row's [Start, End] after a lag
scan, and puts PI-Neph (STP 1000 hPa) on the LARGE STP (1013.25 hPa).
"""
import glob
import re
import sys

import numpy as np

BASE = '/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/SEAC4RS'


def read_ict(path):
    lines = open(path).readlines()
    hl = int(lines[0].split(',')[0])
    cols = [c.strip() for c in lines[hl - 1].split(',')]
    d = np.genfromtxt(path, delimiter=',', skip_header=hl)
    d = np.atleast_2d(d)
    d[d <= -7777] = np.nan
    return {c: d[:, i] for i, c in enumerate(cols)}


def date_of(path):
    return re.search(r'_(\d{8})_', path).group(1)


def main(min_tsi=20.0, max_rh=40.0):
    rows = []
    for fs in sorted(glob.glob(f'{BASE}/SEAC4RS-PINEPH-SCAT_DC8_*.ict')):
        day = date_of(fs)
        fp = glob.glob(f'{BASE}/SEAC4RS-PINEPH-P11-532_DC8_{day}_*.ict')
        fl = glob.glob(f'{BASE}/SEAC4RS-LARGE-OPTICAL_DC8_{day}_*.ict')
        if not fp or not fl:
            continue
        s, p, o = read_ict(fs), read_ict(fp[0]), read_ict(fl[0])
        own = np.isin(s['Start_UTC'], p['Start_UTC'])
        t = o['UTC_mid']
        ae = -np.log(o['Sc450_total'] / o['Sc550_total']) / np.log(450 / 550)
        tsi = o['Sc550_total'] * (532 / 550) ** (-ae)
        best = None
        for lag in range(-40, 41, 2):
            tm = np.array([np.nanmean(tsi[(t >= a + lag) & (t < b + lag)])
                           if np.any((t >= a + lag) & (t < b + lag)) else np.nan
                           for a, b in zip(s['Start_UTC'][own], s['End_UTC'][own])])
            pin = s['SCAT_532'][own] * 1013.25 / 1000.0
            ok = np.isfinite(tm) & np.isfinite(pin) & (tm > min_tsi) & (s['RH'][own] < max_rh)
            if ok.sum() < 20:
                continue
            r = np.corrcoef(np.log(pin[ok]), np.log(tm[ok]))[0, 1]
            if best is None or r > best[0]:
                best = (r, lag, pin[ok] / tm[ok], tm[ok])
        if best is None:
            print(f'{day}: too few rows')
            continue
        r, lag, ratio, tm = best
        rows.append((day, lag, r, ratio, tm))
        print(f'{day}: n={len(ratio):4d} lag={lag:+3d}s r={r:.3f} '
              f'PIN/TSI median {np.median(ratio):.3f} '
              f'[p16 {np.percentile(ratio, 16):.3f}, p84 {np.percentile(ratio, 84):.3f}] '
              f'TSI median {np.median(tm):.0f} Mm-1')
    allr = np.concatenate([x[3] for x in rows])
    meds = np.array([np.median(x[3]) for x in rows])
    print(f'\npooled n={len(allr)} median {np.median(allr):.3f} '
          f'[p16 {np.percentile(allr, 16):.3f}, p84 {np.percentile(allr, 84):.3f}]; '
          f'flight medians {meds.min():.3f}-{meds.max():.3f}')
    allt = np.concatenate([x[4] for x in rows])
    allp = allr * allt
    for lo, hi in [(20, 40), (40, 80), (80, 160), (160, 1e4)]:
        m = (allt >= lo) & (allt < hi)
        print(f'  TSI {lo:4.0f}-{hi:5.0f} Mm-1: n={m.sum():4d} PIN/TSI median {np.median(allr[m]):.3f}')
    a, b = np.polyfit(allt, allp, 1)
    print(f'  pooled OLS PIN = {a:.3f} TSI {b:+.2f} Mm-1')
    for day, _, _, ratio, tm in rows:
        if len(tm) >= 50:
            a, b = np.polyfit(tm, ratio * tm, 1)
            print(f'  {day}: PIN = {a:.3f} TSI {b:+.2f}')


if __name__ == '__main__':
    main(*(float(a) for a in sys.argv[1:]))
