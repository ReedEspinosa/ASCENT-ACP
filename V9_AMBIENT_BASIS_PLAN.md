# V9 plan: one measurement basis (ambient T, P) for every product

Written 2026-12-08 (Reed + Claude). Status: **PLAN, not implemented.** The open basis question (item 5)
was resolved 2026-12-09 (INSTRUMENT_DISCREPANCIES.md Sect. 8-9).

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
