# V9 plan: one measurement basis (ambient T, P) for every product

Written 2026-12-08 (Reed + Claude). Status: **implemented 2026-12-11, not yet run** (Sect. 8 = as built;
configs are at version V9). The open basis question (item 5) was resolved 2026-12-09
(INSTRUMENT_DISCREPANCIES.md Sect. 8-9).

## 1. Decision

Every aerosol concentration and coefficient in the V9 files (inputs to the
retrieval, `/observations`, `/windowed`, all `*_modeled` products and their
uncertainties) is reported at ambient temperature and pressure.

Why ambient rather than STP:
- the products feed remote-sensing comparisons (HSRL extinction and
  backscatter profiles, AOD closure, polarimeter retrievals), which need
  ambient-condition coefficients; users can integrate directly;
- the "ambient" state is then ambient in RH and in T, P;
- cloud probes are natively ambient and the cloud mask keeps its
  thresholds;
- intensive products (CRI, SSA, kappa, Angstrom exponents, f(RH)) are
  basis-independent.

Cost: most source ICARTT files are STP, so converted values differ from
them by F = (P/1013.25 hPa)(273.15 K/T) (medians ~0.72-0.92, ~0.3 at DC-8
cruise). LARGE's own "_amb" products are ambient RH at STP (no density
term; checked on DISCOVER-AQ 2013TX/2014), so ours will differ from those
by F as well. Both facts go in the file metadata.

## 2. Conversion

- x_ambient = x_STP * (P/P_ref)(T_ref/T), with P, T the static pressure and
  temperature already named in each config (`rh_ambient_press_hpa_suffix`,
  `rh_ambient_temp_c_suffix`), and (P_ref, T_ref) the STP definition OF THAT
  INSTRUMENT (item 3).
- Applied once, right after loading the merged frame, to every column whose
  basis is STP and whose units are a concentration or coefficient (cm-3,
  m-3, dN/dlogDp, um2 cm-3, um3 cm-3, ug m-3, ng m-3, Mm-1, km-1). Ambient
  columns, mole fractions, ratios, flags, RH, T, P and navigation pass
  through unchanged.
- Row QC (cloud mask, thresholds) runs on the native values, so window
  selection does not depend on the conversion; windowing and the retrieval
  use converted values.
- Measurement sigmas: the relative terms scale with the value; the absolute
  noise terms (nephelometer, PSAP) are defined at instrument conditions and
  are scaled by the same factor.

## 3. Per-instrument basis table

New config block (per campaign), one entry per instrument or file family:

```
"basis": {
  "<instrument tag>": {"basis": "STP" | "ambient",
                       "T_ref_K": 273.15, "P_ref_hPa": 1013.25,
                       "source": "header" | "override",
                       "note": "..."}
}
```

- Default: the ICARTT header (`icartt_headers.measurement_conditions`) and
  the header's own STP definition. LARGE states 0 C / 1013 mb; AMS
  "ug sm-3" and other groups must be read per header (some use 293.15 K; a
  20 K mismatch is a 7% error). Unresolved definitions stop the run.
- Overrides need a reason in `note` that cites the evidence
  (INSTRUMENT_DISCREPANCIES.md test number).
- `scripts/check_basis.py`: prints the table, the label source, and the
  counting-noise and pairwise tests (INSTRUMENT_DISCREPANCIES.md Sect. 2) for
  a new campaign.

## 4. Missing P or T

Converting STP data needs P and T every second, now for most of the data.
Measure coverage per campaign first. Interpolate gaps up to 10 s linearly;
longer gaps leave the converted values as fill, with a row-QC bit
`missing_static_pt`.

## 5. Current basis status (2026-12-08)

| campaign | optics | sizers | composition | cloud probes | conversion |
|---|---|---|---|---|---|
| ACTIVATE 2020-22 | STP | STP | STP | ambient | all but cloud probes |
| KORUS-AQ | STP | STP | STP | - | all |
| SEAC4RS | STP (some unlabeled) | STP (some unlabeled) | STP | unlabeled | resolve the unlabeled columns |
| DISCOVER-AQ 2013CA | ambient | ambient (verified, counting noise) | ambient | - | none (PI-Neph STP: convert) |
| DISCOVER-AQ 2013TX, 2014 | **ambient (override; label says STP)** | ambient (verified, counting noise) | ambient | - | none |

The TX/2014 optics were the one open case (INSTRUMENT_DISCREPANCIES.md
Sect. 2, D9). Resolved 2026-12-09 by the HSRL-2 test (Sect. 8 B3): both
deployments behave as ambient, against their STP label, so the config
overrides them to ambient and the variables carry a comment citing the
test. The V8 retrievals there were therefore internally consistent; V9
converts nothing on DISCOVER-AQ (other than PI-Neph, which is STP).

## 6. Output changes

- `measurement_conditions = "ambient"` on every converted or native-ambient
  variable, plus `source_measurement_conditions` (the label or override)
  and `stp_reference` where converted. Remove the hard-coded "STP" strings
  in `netcdf_export.py` (~1195-1282).
- New variables: `ambient_to_stp_factor` (1/F, using LARGE's 273.15 K /
  1013.25 hPa) at 1 Hz under `/observations/state_nav` and as a window mean
  under `/windowed/observations`, so users can recover STP values.
- Root attribute and `NETCDF_OUTPUT_SPEC.md` v9 addendum stating the basis.
- The impactor penetration is unaffected (geometric, not a concentration).

## 6b. Also in V9: CO in the trace-gas group

- ACTIVATE already merges CO (cavity ringdown, `..._CO_ppm`). Add DACOM CO
  (ppbv) to the merge `instruments` list and the `trace_gas` family map for
  SEAC4RS, KORUS-AQ, DISCOVER-AQ 2013CA/TX/2014 (and DISCOVER-AQ 2011 and
  ASIA-AQ when they get V9 runs). Mole fractions need no basis conversion.
- Clock alignment: the trace-gas group is shifted per ICARTT file
  (AGENTS.md); check that the alignment stage picks the DACOM files up.
- Requires re-running the merge (and align) stages for those campaigns.
- Coverage on disk (2026-12-08; archive checked with
  `download_campaign_data.py --dry-run`): complete for every archived
  flight (SEAC4RS: the 18 missing DACOM files fetched 2026-12-08; all 19
  are valid ICARTT with `CO_ppbv_DACOM` plus a `CO_Flag_DACOM` column that
  the merge must use to mask flagged values).
  Flights without CO in the archive: ACTIVATE 2021 (10 days), KORUS-AQ
  (04-18, 04-21), DISCOVER-AQ 2013CA (01-28), 2013TX (09-29), 2014 (08-12),
  SEAC4RS (08-06, 08-08).

## 7. Run and validation

- Version V9 (every extensive value moves); full rerun of the nine V8
  configs (retrieve + export, ~2.5 h).
- Unit tests: conversion round trip; pass-through of non-concentration
  columns; QC on native values; the factor variable.
- Regression against V8 with `compare_nc_versions.py`: extensive variables
  scale by F (window means), intensive variables unchanged within noise,
  DISCOVER-AQ 2013CA unchanged except the PI-Neph columns.
- Re-run the discrepancy register's amplitude numbers on V9 (the TX/2014
  amplitudes change if their optics are converted).

## Addendum (2026-12-11): what else goes into the V9 rerun

Already in code and configs, to be produced by the same rerun:
nephelometer channel QC (K2), the anchored PSD correction (K3), the
ACTIVATE 2021/22 effective cut and PM3 variant name (K1), and the
header-derived measurement_conditions with the DAQ 2013TX/2014 optics
override (K0). See `CAMPAIGN_INTAKE.md` Sect. 2. Validation after the
rerun: closure flat across coarse terciles on ACTIVATE 2021/22, the K3
factor table reproduced on full campaigns, and the two-sizer comparison on
SEAC4RS.

## 8. As built (2026-12-11)

Code: `ASCENT_ACP/basis.py` (table, factor, conversion), `run.prepare_frame`
(row QC on archived values, then the conversion, used by the retrieve and
export stages and `scripts/reexport_nc.py`), `netcdf_export.ColumnMeta`
(labels), `merge.py` (DACOM). Report: `scripts/check_basis.py <configs>`.
Tests: `tests/test_basis.py`, `tests/test_merge_tools.py`.

### 8.1 Differences from the plan above

- **Config.** The existing `merge.basis_overrides` stays the one place where
  a label is overridden; entries gained an optional `column_regex` and the
  value `"unspecified"` (an acknowledged unknown: passed through as archived
  and labelled so). The new `basis` block holds the rest: `target`
  ("ambient" or "native"), the static P and T column suffixes,
  `max_gap_s`, `stp_references` (standard state of instruments whose header
  gives no numbers), `archived_factor_variables` and `noise_floor`.
- **What converts.** A column converts only if it is labelled STP and its
  units are per volume of air (`basis.is_extensive`). STP-labelled ratios
  (SSA, gamma, f(RH)), the factor columns themselves and particle densities
  pass through and are exported as `not_applicable`.
- **Standard states.** Every STP definition in the nine files is 273.15 K
  and 1013.25 hPa (headers round to 273 K, 1013 mb or 760 torr); none uses
  293.15 K. The KORUS-AQ LARGE sizer headers give no numbers, so the config
  supplies them (`basis.stp_references`, with the evidence).
- **Labels now read from more places.** Units (`ug sm-3`, `ng std m-3`,
  `Mm-1_STP`), the variable's own description (the CCN files ship
  `Number_Concentration_STP` "at 0 Celsius and 1 atm" next to
  `Number_Concentration` "at ambient conditions"), and a mole-fraction
  token in the name. Remaining unlabelled per-volume columns: the SEAC4RS
  FCDP (override: ambient, sample volume from true air speed) and the
  SEAC4RS PI-Neph GRASP PSD (override: STP, the basis of the PI-Neph phase
  matrix it is retrieved from; Reed, 2026-12-11). The PI-Neph standard
  state is 273.15 K and 1000 hPa (`inephConstants.m`), not 1013.25 hPa,
  so it has its own `basis.stp_references` entry.
- **Missing P or T.** Gaps are rare inside flights, but three flights have
  no housekeeping at all (KORUS-AQ 04-18, DISCOVER-AQ 2013TX 09-29 and
  2013CA 02-03). Where P or T is missing, LARGE's own `stdPT` is used
  (`basis.archived_factor_variables`; it equals (1013.25/P)(T/273.15) to
  within 0.5% wherever both exist), which keeps the 29 KORUS-AQ windows of
  04-18. The row-QC bit `missing_static_pt` (16) is set, and the row
  dropped, only when a retrieval input needed the missing factor; on
  DISCOVER-AQ the retrieval inputs are archived ambient, so those flights
  lose nothing (their SP2 or CCN-STP columns hold fill there).
- **Noise floors.** `basis.noise_floor = "scaled"` (default) multiplies the
  absolute nephelometer and PSAP noise terms by the window-mean factor, so
  every sigma is the STP-basis sigma times F and the fit weights are exactly
  those of a run on the archived values. `"instrument"` applies the floors
  unscaled, reading them as noise at instrument (near-ambient) conditions;
  that weights absorption less aloft. Measured on SEAC4RS 2013-08-12 (F
  0.67-0.87, 129 windows): PSAP sigma x1.17 (x1.33 in the lowest-F third),
  IRI +3.9% median, modeled absorption +3.8%, kappa and scattering
  unchanged. **Decided 2026-12-11 (Reed): V9 uses `"scaled"`**, so the
  basis change stays separate from any change in the fit weights.
  Counting noise of the sizers uses `density_ratio = 1/F` in both modes
  (their sample flow is mass-flow controlled: the counting-noise test of
  INSTRUMENT_DISCREPANCIES.md Sect. 2).
- **Factor variable.** `ambient_to_stp_factor` is written at 1 Hz under
  `/observations/state_nav` and as a window mean under
  `/windowed/observations`.

### 8.2 Checks on the real inputs (`scripts/check_basis.py`, all nine configs)

No unresolved column. Columns converted: ACTIVATE 94-95, KORUS-AQ 115,
SEAC4RS 159, DISCOVER-AQ 1-2 (SP2 and CCN-STP). LARGE `stdPT` over the
pipeline factor: 1.0000 [0.996, 1.004] on SEAC4RS, 1.0009 on KORUS-AQ,
0.9975 on ACTIVATE 2021/22.

The AMS factor is different. `StdtoVol_AMS_60s` on SEAC4RS is 0.949
[0.892, 0.974] of the pipeline factor, and agrees to 1.0004 [0.996, 1.004]
when the pipeline factor is computed with the TOTAL air temperature (static
T x (1 + 0.2 Mach^2)): the SEAC4RS AMS file's ambient factor was built on
total, not static, temperature, so ambient values derived with it are 5%
(up to 11% at cruise) low. KORUS-AQ's is 1.0002 (static). The pipeline uses
the static state for every instrument.

One-date regression (SEAC4RS 2013-08-12, same code and config, `target`
native vs ambient, scaled floors): identical windows (498, 130 pass QC, 129
retrieved); extensive values equal F x native within 0.6% (the within-window
covariance of F and the signal; one absorption window 4%); RRI, IRI, SSA
unchanged to 1e-4, kappa to 0.004; sigmas scale by F within 1%.

### 8.3 DACOM CO (Sect. 6b)

- `python -m ASCENT_ACP.merge --config <cfg> --add DACOM --from <old merged
  pickle>` merges only the new instrument and joins its columns onto the
  existing rows (`merge.add_instruments`); every existing column stays
  bit-identical, which keeps the V8 -> V9 regression clean. Done
  2026-12-11: new inputs `merged1sec_SEAC4RS_2013_V3`, `KORUSAQ_2016_V2`,
  `DISCOVERAQ_2013CA_V2`, `_2013TX_V2`, `_2014_V2` (the V8 inputs are
  untouched; the configs point at the new files).
- Columns: `CO_ppbv_DACOM` + `CO_Flag_DACOM` (SEAC4RS); `CO_ppbv`,
  `CH4_ppbv`, `N2O_ppbv` elsewhere (N2O is all missing on 2013CA and
  2013TX). Family `trace_gas`, mole fractions, no conversion.
- `merge.flag_masks`: SEAC4RS values with `CO_Flag_DACOM` = 1 (LGR gap
  fill) are removed (29226 values, 7%).
- `merge.valid_ranges` (minimum 0): the merge engine leaves these files'
  missing value in the data (-999.9 on KORUS-AQ: 27977 CO values; the
  ISSUES.md problem). The mask is applied to the DACOM columns only.
- `merge.latest_revisions`: DISCOVER-AQ 2014 holds a preliminary R0 next
  to the final R1 of eight flights; only the highest revision per flight is
  staged. For the existing instruments this changes nothing in the V8
  inputs; a future full re-merge of ACTIVATE 2022 would drop four
  superseded SUMMARY files.
- Clock alignment: none. The ACTIVATE shift table marks trace gases as not
  shifted, and the other campaigns have no alignment stage. The DACOM
  headers state that the data were registered to the DLH clock.
- A scratch staging directory whose path contains eight consecutive digits
  breaks the merge engine (it reads the date from the path); the default
  `/tmp/<campaign>_merge_staging` is fine.

### 8.4 The V9 run (2026-12-11/12)

All nine configs were run from `--from-stage retrieve` and exported from
main at `e4fd922` (SEAC4RS at `e050cc6`); every stage exited 0. Outputs:
`<campaign dir>/isara_output/ISARA_<CAMPAIGN>_<year>_<variant>_60s_V9.nc`
and `.pkl`. Logs, lane scripts and the full comparison with V8
(`V9_vs_V8_summary.md`, from `scripts/version_summary.py`) are in
`processing_logs/v9_run_20261211/`.

How it was run. Four lanes in parallel on eight cores, about 2 h 50 min in
all. BLAS must be pinned to one thread per process
(`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`): the
first, unpinned start was three times slower. To rebuild one file:

    python -m ASCENT_ACP.run --config configs/<c>_full.json --from-stage retrieve

and `--from-stage export` to rewrite the netCDF from the bundle alone.

What changed in the inputs on the way. The merge dropped everything after
UTC midnight of the takeoff day (`ISSUES.md` Sect. 3). `merge.py` now follows
a flight past midnight, and KORUS-AQ, SEAC4RS and DISCOVER-AQ 2013CA were
re-merged (`merged1sec_KORUSAQ_2016_V3`, `SEAC4RS_2013_V4`,
`DISCOVERAQ_2013CA_V3`; the older frames are kept). ASIA-AQ 2024 and
DISCOVER-AQ 2011 have no V9 product and their frames were not redone.

Results against V8 (new, with V8 in parentheses where it differs; the last
four columns are on the windows retrieved in both versions):

| file | hours | windows passing QC | retrieved | RRI diff. | IRI ratio | kappa diff. | dry scattering ratio |
|---|---|---|---|---|---|---|---|
| ACTIVATE 2020 total | 144.6 | 1999 | 1956 (1977) | +0.0005 | 1.08 | +0.0005 | 0.90 |
| ACTIVATE 2021 PM3 | 189.4 | 4518 | 4356 (4435) | -0.0005 | 0.80 | -0.0009 | 0.88 |
| ACTIVATE 2022 PM3 | 257.9 | 6256 | 6056 (6169) | -0.0006 | 0.84 | -0.0010 | 0.89 |
| KORUS-AQ 2016 total | 200.9 (64.0) | 5610 (697) | 5366 (695) | +0.0002 | 1.09 | +0.0058 | 0.81 |
| SEAC4RS 2013 submicron | 180.0 (164.7) | 3417 (3118) | 3395 (3115) | +0.0012 | 1.03 | +0.0023 | 0.80 |
| SEAC4RS 2013 submicronUHSAS | 180.0 (164.7) | 3417 (3118) | 3394 (3115) | +0.0005 | 1.07 | +0.0027 | 0.80 |
| DISCOVER-AQ 2013CA submicron | 91.5 (90.6) | 2296 (2279) | 2292 (2275) | -0.0001 | 1.03 | +0.0050 | 1.00 |
| DISCOVER-AQ 2013TX total | 78.4 | 2829 | 2785 (2802) | +0.0001 | 1.03 | +0.0011 | 1.00 |
| DISCOVER-AQ 2014 submicron | 98.3 | 3659 | 3633 (3517) | -0.0002 | 1.02 | -0.0003 | 0.99 |

Reading the table.

- Basis. Extensive products fall by the median basis factor where the
  retrieval inputs were archived at STP (ACTIVATE, KORUS-AQ, SEAC4RS) and
  do not move for DISCOVER-AQ, whose retrieval inputs are archived at
  ambient T, P. RRI and kappa move by less than their uncertainties.
- KORUS-AQ. 20 of 28 flights land after UTC midnight; V8 held 64 of 201
  hours. The campaign medians change because the sample did (kappa 0.19 to
  0.26), not the retrieval: on shared windows kappa moves by +0.006.
- ACTIVATE 2021/22. First run with the effective nephelometer cut (K1,
  variant PM3) and the anchored PSD correction (K3): IRI is 16-20% lower on
  matched windows, with a long lower tail (p10 of the ratio 0.45). This is a
  retrieval change, not a basis effect, and is the K1 check still owed in
  `CAMPAIGN_INTAKE.md`.
- Retrieved counts. A few windows per file that V8 retrieved are now
  "attempted but failed" (ACTIVATE 2020: 23, fit_quality_flag bit 32, the
  CRI/state alternation did not converge). DISCOVER-AQ 2014 gains 116
  retrievals with the 700 nm channel dropped (K2).
- SEAC4RS carries POLARA under `/windowed/retrievals/polara` (2567 cycles,
  all on a flight and in a window; `NETCDF_OUTPUT_SPEC.md`).

The checks that were left open on the night of the run are in Sect. 8.5.

### 8.5 Checks after the run (2026-12-12)

Everything named here is in `processing_logs/v9_checks_20261212/` (not
tracked; its `README.md` is the index). The plots are numbered PNG pages and
one PDF per set under `plots/`.

Intake script (`intake/intake_<config>_V9.md`; Tier 0-2 of
`CAMPAIGN_INTAKE.md` Sect. 3 on the V9 bundles). Two to six of 19-22 checks
are flagged per file. The flags were not compared one by one with
`INSTRUMENT_DISCREPANCIES.md`. What bears on the open corrections:

- K1 (ACTIVATE 2021/22, effective cut). The retrieved amplitude by tercile
  of the coarse scattering share (check A2), high over low: 0.88 (2021) and
  0.96 (2022), inside the 1.15 threshold; 2020 is 1.13. The 700 nm channel
  is flagged on one flight of 2020 and of 2021 and on two of 2022 (A4).
- K3 (anchored correction). The share of windows with a large fitted slope
  (A6) is 88% for SEAC4RS (LAS primary), 62% for DISCOVER-AQ 2014 and 40%
  for ACTIVATE 2022: the correction above the hinge does most of the work
  there. The retrieved amplitude (A1) is 1.5-1.7 for DISCOVER-AQ and
  SEAC4RS (LAS), 1.23 for KORUS-AQ and 0.90-0.93 for ACTIVATE and SEAC4RS
  (UHSAS).
- KORUS-AQ. The amplitude falls with the coarse share (A2 high over low
  0.59). The script only flags the high side, so this is not counted, but
  it is the strongest dependence of the nine files.
- SEAC4RS two sizers (A7): the LAS and UHSAS bundles give the same
  scattering, absorption and kappa on 3393 windows, and IRI within 3%.

Variable by variable against V8 (`V9_vs_V8_variables.md`, from
`scripts/compare_nc_versions.py`). No V8 variable is missing from a V9
file. New in every file: `ambient_to_stp_factor` (1 Hz and windowed),
`n_missing_static_pt`, `psd_correction_curvature` (value and
uncertainty), `psd_overlap_ratio`, `psd_common_factor`; CO (with CH4 and
N2O where the file has them) for KORUS-AQ, SEAC4RS and DISCOVER-AQ; the
123 POLARA variables for SEAC4RS.

V9 against V7 (`plots/V9_vs_V7/`, `scripts/plot_version_comparison.py`;
seven pages per file, a page over all files and `V9_vs_V7_summary.md`). V8
was a stepping stone, so V7 is the version to compare with. Median change
on the windows retrieved in both, extensive values on the V7 basis:

| file | retrieved V9 (V7) | RRI diff. | IRI ratio | kappa diff. | dry SSA diff. | dry scattering ratio |
|---|---|---|---|---|---|---|
| ACTIVATE 2020 total | 1956 (1638) | -0.001 | 1.20 | -0.000 | -0.001 | 0.95 |
| ACTIVATE 2021 PM3 | 4356 (2523) | +0.003 | 0.84 | +0.001 | +0.005 | 1.17 |
| ACTIVATE 2022 PM3 | 6057 (3647) | +0.003 | 0.83 | +0.002 | +0.009 | 1.23 |
| KORUS-AQ 2016 total | 5366 (554) | +0.000 | 1.10 | -0.003 | +0.005 | 1.25 |
| SEAC4RS submicron | 3395 (2849) | +0.001 | 0.88 | +0.005 | +0.009 | 1.64 |
| SEAC4RS submicronUHSAS | 3394 (2851) | +0.001 | 0.98 | +0.000 | +0.001 | 1.12 |
| DISCOVER-AQ 2013CA | 2292 (278) | -0.003 | 0.85 | +0.003 | +0.008 | 1.57 |
| DISCOVER-AQ 2013TX | 2785 (1456) | -0.003 | 0.80 | -0.001 | +0.017 | 1.41 |
| DISCOVER-AQ 2014 | 3633 (421) | -0.003 | 0.85 | +0.002 | +0.012 | 1.51 |

- Yield. V9 retrieves 1.2 to 10 times as many windows as V7. The largest
  gains are KORUS-AQ (the hours after UTC midnight) and DISCOVER-AQ
  2013CA and 2014 (V7 passed 278 and 421 windows).
- Scattering. The V7 product was the forward calculation on the archived
  size distribution, which closed with the nephelometer at 0.61-0.89 for
  eight files (1.07 for ACTIVATE 2020). The V9 product is the fit state
  and closes at 0.98-1.04, so modeled scattering rises by the amount V7
  was short.
- IRI. Lower by 12-20% in six files, because the same absorption is now
  spread over the larger volume of the adjusted size distribution. It rises
  for ACTIVATE 2020 (1.20, wide: 0.82 to 1.75) and KORUS-AQ (1.10) and does
  not move for SEAC4RS with the UHSAS.
- ACTIVATE 2021/22. The IRI ratio falls with the coarse share of
  scattering, from 0.92 in the lowest tenth to 0.70 in the highest for 2021
  and from 0.89 to 0.72 for 2022 (page 07): the change follows the wider
  size range of the PM3 cut. The archived PSD of the retrieval holds 1.32
  times the V7 volume.
- Kappa moves by at most 0.005, dry SSA rises by up to 0.017 (2013TX).

POLARA against ISARA (`plots/POLARA_vs_ISARA/`,
`scripts/plot_polara_vs_isara.py`; eleven pages per SEAC4RS variant and
`summary.md`). 2147 pairs of a cycle (quality_flag 0) with the retrieved
window that holds its midpoint, in 1673 windows. POLARA over, or minus,
ISARA with the LAS as optical sizer (UHSAS variant in parentheses where it
differs):

| quantity | median | p10 to p90 | r |
|---|---|---|---|
| imaginary RI 532 nm, as retrieved at chamber RH | 0.95 (0.93) | 0.70 to 1.22 | 0.82 |
| imaginary RI 532 nm, dry state (20% RH) | 0.99 (0.97) | 0.75 to 1.24 | 0.83 |
| imaginary RI 473 nm, dry state (20% RH) | 0.99 | 0.74 to 1.38 | 0.80 |
| real RI at 532 nm, difference | -0.001 | -0.028 to +0.035 | -0.01 |
| kappa, difference | +0.022 | -0.001 to +0.045 | 0.99 |
| dry SSA 532 nm, difference | -0.000 | -0.008 to +0.008 | 0.90 |
| dry scattering 532 nm | 1.06 | 0.88 to 1.27 | 0.98 |
| absorption 532 nm | 1.06 | 0.90 to 1.27 | 0.97 |
| fine volume against the archived sizers | 1.66 (1.30) | 1.35 to 2.05 | 0.95 (0.87) |
| fine volume against the ISARA adjusted PSD | 1.20 (1.15) | 0.94 to 1.49 | 0.95 |
| fine effective radius against the ISARA adjusted PSD | 1.12 (1.08) | 1.00 to 1.25 | 0.68 (0.57) |

- Imaginary RI. The two agree to 1% in the median when the POLARA value is
  that of its dry state, i.e. with the water of the chamber state taken out
  (`refractive_index_imag_dry`, in the file since polara-0.3.1, see below).
  The flight medians correlate at 0.91. As retrieved, the ratio falls from 1.15
  at 10% chamber RH to 0.79 above 50%.
- SSA agrees to 0.008 and absorption carries the same 6% as POLARA has
  against the window-mean PSAP. Both retrievals fit that PSAP, so this is
  not an independent test of absorption.
- Kappa. POLARA is higher by a constant factor: POLARA kappa = 1.26 x ISARA
  kappa - 0.002 (Theil-Sen, 2078 pairs; UHSAS variant 1.25), tightly
  correlated because both use the LARGE f(RH). The ratio is 1.25-1.27 in
  every chamber-RH class from 12 to 60%. The difference in absolute terms
  grows with chamber RH only because kappa itself rises with humidity
  (rank correlation of ISARA kappa with chamber RH 0.69). The POLARA session
  traced about 1.10 of the factor to ISARA's dry reference: `Retr_kappa`
  grows the PSD from 0% RH and divides by the dry model, while the target is
  the 20 to 80% f(RH), so ISARA kappa reads about 10% low as a kappa
  referenced to 0% RH (checked here in `ISARA.py`: gf^3 = 1 + kappa
  RH/(100 - RH) on the measured PSD, ratio against the model at gf = 1).
  It attributes another 1.05 to POLARA's larger fine radius and leaves 1.06
  unexplained; those two numbers are its refits of 425 cycles and were not
  repeated here. Logged as issue 15 in ISARA_code
  `reedAndClaudesNotes/CODE_REVIEW_ISSUES.md`; a change to ISARA is not
  made.
- Real RI. No correlation. ISARA stays within 1.516-1.522 (its RRI is
  bounded by the search grid and close to its prior), while POLARA spans
  1.47-1.57.
- Scattering. POLARA matches ISARA where the coarse share is below 2% (0.99)
  and exceeds it by 40% where the share is above 10%: POLARA has no
  impactor.
- Size. POLARA holds more fine volume than the sizers as archived (1.66
  with the LAS) and still 1.20 times the ISARA adjusted PSD, with an
  effective radius 12% larger. The adjustment ISARA makes to the sizer PSD
  is in the direction of POLARA and covers about 60% of the gap in volume.
- Stated uncertainties. The differences are narrower than the combined
  sigmas (sd of the scaled difference 0.34 for ln IRI, 0.31 for SSA, 0.57
  for kappa, 0.70 for RRI). For IRI, SSA and kappa the shared PSAP and
  f(RH) explain part of that.

Standard diagnostic plots of the nine V9 files
(`scripts/plot_nc_diagnostics.py`): `plots/V9_diagnostics/<file>/`.

ASIA-AQ 2024 and DISCOVER-AQ 2011. Neither had a merged frame on disk, so
there was nothing to re-merge: both were merged for the first time with the
current code (`merged1sec_ASIAAQ_2024_V1`, 561835 rows by 252 columns, 21
dates; `merged1sec_DISCOVERAQ_2011_V1`, 383096 by 335, 16 dates). Two
ASIA-AQ flights land after UTC midnight and their 4.8 hours past it are in
the frame; no DISCOVER-AQ 2011 flight does. Two fixes in
`icartt_read_and_merge` were needed (a time column named `UT_time`, and
time units given as a bare `s`); they are local changes on its branch
`ascent-acp-compat`. The merge engine waits forever when a worker aborts
on a file it cannot read (`ISSUES.md` Sect. 4). Neither campaign has been
aligned, checked with the intake script or retrieved.

POLARA 0.3.1 (same day, at Reed's request: POLARA carries a dry imaginary
index). Branch commit 5a3aa92 adds `mi_dry`, `mi_wet`, `mi_ambient` and
their ln uncertainties to the per-cycle file; the 112 variables of
polara-0.3 are unchanged. Rebuilt on `main` from its own run (identical to
the file of the POLARA session, 118 variables), installed as
`POLARA_SEAC4RS_2013_cycles_v9.nc` (the 0.3 file is kept beside it as
`..._v9_polara-0.3.nc`), and both SEAC4RS V9 files were re-exported from
their bundles: `refractive_index_imag_dry`, `_wet`, `_ambient` in
`/windowed/retrievals/polara` (medians at 532 nm 0.0055, 0.0038, 0.0045;
chamber 0.0052) with `sigma_scale` logarithmic. Nothing of ISARA changed in
those files. The comparison pages use the dry value from the file.

The dry reference of the ISARA kappa (ISARA_code issue 15; fixed for V10,
see the end of this section). V9 treats the measured dry state as 0% RH
when it fits kappa. If
that state sits at the nephelometer RH, the fitted size ratio corresponds
to a larger kappa: k' = k a_w / (a_w - (1 + k a_w) a_d), a = RH/(100 - RH).
From the V9 files alone, nothing refitted
(`processing_logs/v9_checks_20261212/kappa_dry_reference.py`, windows with
kappa above 0.03):

| file | dry RH | kappa V9 | with the dry reference | ratio (p10-p90) |
|---|---|---|---|---|
| ACTIVATE 2020 total | 40 | 0.056 | 0.071 | 1.26 (1.23-1.32) |
| ACTIVATE 2021 PM3 | 40 | 0.074 | 0.092 | 1.25 (1.20-1.33) |
| ACTIVATE 2022 PM3 | 38 | 0.090 | 0.112 | 1.25 (1.16-1.32) |
| KORUS-AQ 2016 total | 30 (assumed) | 0.260 | 0.333 | 1.28 (1.18-1.34) |
| SEAC4RS submicron | 30 (assumed) | 0.108 | 0.128 | 1.18 (1.15-1.22) |
| DISCOVER-AQ 2013CA | 12 | 0.281 | 0.299 | 1.07 (1.04-1.09) |
| DISCOVER-AQ 2013TX | 30 (assumed) | 0.177 | 0.217 | 1.22 (1.18-1.28) |
| DISCOVER-AQ 2014 | 30 (assumed) | 0.055 | 0.064 | 1.15 (1.14-1.18) |

The dry RH is the window mean of the nephelometer RH capped at
`filters.dry_ref_rh`; four campaigns archive none and use the configured
30%. The ambient growth factor relative to the measured dry state falls by
0.001 to 0.03, and 0-17% of the windows have an ambient RH below the dry RH
(a growth factor below 1 under the new convention, where V9 has one above
1). The wet (80%) products do not change, because they reproduce the target
either way. For SEAC4RS the factor of 1.18 would bring the POLARA ratio
from 1.26 to about 1.07.

Implemented for V10 (Reed, 2026-12-12: implement, default for all future
runs). ISARA_code `adf5677`: `Retr_kappa`, `humidified_optics` and
`Retr_PSD` take `RH_dry` and count the growth from the measured dry state
(library default 0, since the library cannot know the caller's RH).
ASCENT-ACP: `isara.kappa_dry_reference`, default `nephelometer`, passes the
window-mean nephelometer RH capped at `filters.dry_ref_rh` (new windowed
variable `rh_dry_reference`); `zero` is the V9 convention. The nine product
configs are at V10, and the V9 configs are kept in `configs/v9/` with
`zero` explicit, so a V9 bundle is re-exported with those (a bundle is
refused under the other convention). Method: `THEORY.md` Sect. 4; file
changes: `NETCDF_OUTPUT_SPEC.md`, v10 addendum. V10 has not been run.

Validation on four SEAC4RS flights (2013-08-19, 09-06, 09-09, 09-16; the
real retrieve stage into a scratch folder,
`processing_logs/v9_checks_20261212/kappa_dry_reference_validate.py`; 905
windows with kappa in both):

- RRI, IRI and the dry and wet (80%) products are those of V9 (IRI ratio
  1.0000, wet scattering ratio 1.0001).
- Kappa is 1.18 times V9 (p10-p90 1.15-1.21) and equals the analytic
  prediction from the V9 value to 0.0001.
- Ambient scattering at 550 nm changes by -1.7% in the median (p1-p99 -4.6
  to +2.9%; up where the ambient RH is above 80%), the ambient growth factor
  by -0.007, ambient SSA by -0.0005.
- POLARA over ISARA kappa on the 789 pairs of these flights: 1.25 with V9,
  1.06 with the dry reference (Theil-Sen slope 1.26 to 1.05).

The assumed nephelometer RH. Four campaigns archive no nephelometer RH and
use the configured 30% (SEAC4RS among them). For the kappa fit that value is
self-consistent, whatever the real RH was: the humidified target is
synthesized as Sc550 ((100 - 30)/(100 - 80))^gamma (`filtering.py`), so the
ratio the fit sees is by construction the gamma-law enhancement from 30 to
80%, and the model counts the growth from 30%. The 20% of the archived
`fRH550_RH20to80` does not enter, because the fit does not use that column.
The POLARA comparison is then closed to about 1%: 1.06 remains, and the
POLARA session's refit put the effect of POLARA's 12% larger fine radius at
1.05. A small caveat: a power law in (100 - RH) and kappa-Kohler differ in
shape between 20 and 30%, so a gamma fitted over 20-80% and applied over
30-80% is not exactly the same kappa.

Open on the same issue: the real nephelometer RH of those four campaigns
still sets how much water the dry scattering holds, which bears on the CRI
fit, not on kappa; the sizers may sample drier than the nephelometer, which
is not modeled; the uncertainty of the dry RH is not propagated.

POLARA in the driver. The package is `polara/` (renamed from `polneph/`),
and `ASCENT_ACP.run` has a `polara` stage between `retrieve` and `export`
that calls `python -m polara.campaign` (retrieval of every PI-Neph day,
humidified states, per-cycle file). It runs when `polara.run_name` is set
and the file is missing, with `--from-stage polara`, or with `--force`; a
rerun of the ISARA stages does not rebuild it. Run from `main` into a
scratch run, the stage reproduces the delivered
`POLARA_SEAC4RS_2013_cycles_v9.nc` exactly: 2567 cycles, all 112 variables
identical, 17 minutes on 7 processes.
