# Measurement basis of the DISCOVER-AQ 2013TX and 2014 LARGE optics

Decision (Reed, 2026-12-09): the LARGE `LARGE-OPTICAL` files of DISCOVER-AQ
2013TX (Houston) and 2014 (Colorado) are treated as **ambient T, P**, although
their headers say STP. Every other basis label is taken as written.

This file collects the evidence in one place. Working notes, scripts and the
tests that failed or were inconclusive are in `INSTRUMENT_DISCREPANCIES.md`
(Sect. 2, 8 B3, 10); scripts in
`processing_logs/discrepancy_checks_20261208/` (`basis_survey.py`,
`drivers/poisson_veff.py`, `sizer_tests/b3_hsrl_v2.py`,
`sizer_tests/neph_drift_seac4rs.py`).

## 1. What the headers say

| deployment | LARGE sizers (SMPS, UHSAS, LAS, APS), CPC, PILS | LARGE optics (scattering, absorption, extinction) | other STP products |
|---|---|---|---|
| DAQ 2011 | ambient | ambient (separate SCAT/ABS/EXT/OPT files) | none (no CCN file) |
| DAQ 2013CA | ambient | ambient (separate files) | CCN (ships an STP and an ambient column); SP2 (OTHER_COMMENTS); PI-Neph (UMBC) |
| DAQ 2013TX | ambient | **STP** (new combined `LARGE-OPTICAL` file, `stdPT` column) | CCN; SP2 ("1013 hPa and 273.15 K") |
| DAQ 2014 | ambient (incl. SDSUMMARY) | **STP** (combined `LARGE-OPTICAL`, `stdPT`) | CCN |
| SEAC4RS (DC-8, Aug-Sep 2013) | STP | STP (combined `LARGE-OPTICAL`, `stdPT`) | all LARGE files STP |
| KORUS-AQ, ACTIVATE | STP | STP | all STP |

The STP statement in the TX/2014 optics ("Aerosol measurements are reported
at standard temperature and pressure (0 deg C, 1013 mb)") and the `stdPT`
column are word for word the SEAC4RS `LARGE-OPTICAL` header. SEAC4RS ran
from August to September 2013 and overlapped 2013TX (September 2013). The
STP label therefore appears exactly where the SEAC4RS combined-optics
template was adopted, and in no other core LARGE aerosol file of any
DISCOVER-AQ deployment.

## 2. Evidence

1. **Header pattern (above).** A copied template explains the label. The
   alternative requires LARGE to have deliberately put the optics on a
   different basis from the sizers in the same deployment, in two
   deployments, and only from the moment the new file format appeared.
   Reed's point: STP is the extra operation (a multiplication by `stdPT`);
   data cannot end up STP by omission, but a sentence copied from another
   campaign can describe an operation that was not applied.
2. **The sizers are ambient, as labelled (counting noise,
   `drivers/poisson_veff.py`).** In sparse bins the mean/variance of the 1 Hz
   concentration is the sample volume per second used in processing. It is
   flat with F = (P/1013.25)(273.15/T) in every STP archive (SEAC4RS UHSAS
   1.0-1.3, LAS 0.9-1.0; KORUS-AQ LAS 1.05-1.19; ACTIVATE 2021 LAS 0.96-1.07
   cm3 s-1 over F 0.25-1.0) and rises as 1/F in all three DISCOVER-AQ
   deployments (times F: 2014 UHSAS 1.02-1.16, LAS 1.15-1.25; 2013TX
   1.20-1.30; 2013CA 1.02-1.11). This verifies the sizer labels and shows
   the method can see a basis factor.
3. **HSRL-2 vs in situ extinction (`sizer_tests/b3_hsrl_v2.py`).** HSRL-2
   is ambient by construction. Within coincident profiles (+-30 min, 10 km),
   the slope of ln(HSRL / in situ ambient-RH extinction) on ln F is
   predicted +1 if the in situ optics are STP and 0 if ambient.
   - 2014: 25 flights, 77 profiles: -0.41 [-0.78, +0.02]; layer estimator
     +0.05 [-0.52, +0.69]; upper 95% limits -0.21 to +0.12 over matching
     (5-20 km, 20-45 min) and selection (in situ > 15-25 Mm-1, HSRL
     uncertainty < 20-30%).
   - 2013TX: 125 profiles: +0.37 [+0.07, +0.68]; layer +0.28 [-0.06,
     +0.62]; non-dust profiles +0.32 / +0.25; upper limits +0.61 to +0.68.
   - 2013CA (labelled ambient): F spans only 0.80-1.00, slope undetermined.
4. **A LARGE nephelometer does not drift enough with pressure to mimic the
   STP factor (`sizer_tests/neph_drift_seac4rs.py`).** Writing the TSI
   reading as truth x F^b, the STP reading of test 3 needs b = +0.63
   (2013TX) and +1.41 (2014); the ambient reading needs b = -0.37 and
   +0.41. On SEAC4RS (all STP, F 0.27-0.88) LARGE TSI + PSAP extinction /
   NOAA cavity ringdown is 1.04-1.07 at every F, b = -0.09 [-0.20, -0.01]
   between windows, -0.08 [-0.28, +0.12] within profiles, -0.30 [-0.56,
   +0.09] on level legs. Different units and aircraft, same instrument
   model and processing group.
5. **Amplitude consistency with HSRL.** HSRL / in situ (ambient RH) is 1.17
   on 2013CA (ambient-labelled), 1.35 on 2013TX and 1.43 on 2014 as archived.
   If the TX/2014 optics were STP, the converted ratios would be ~1.7 and
   ~2.2, far from the 2013CA reference on the same aircraft.
6. **Number closure (supporting, not decisive).** The 2013TX UHSAS number
   deficit against CCN and the SMPS (1.4-1.6) equals the scattering
   amplitude as archived (1.49-1.53), not the label-converted one (1.27).
   Caveat: the two are set at different sizes and a size-dependent UHSAS
   error can separate them by ~15%.

## 3. Weaknesses

- 2013TX excludes the STP prediction at about 2 sigma; 2014 is stronger.
- Test 3 assumes no intrinsic altitude trend of HSRL vs in situ. The
  same-aircraft control (2013CA) lacks the pressure range to check it. The
  decisive control would be ACTIVATE (HSRL-2 on the King Air above the
  HU-25, in situ STP verified by test 2), where the method must return +1;
  not run.
- Test 4 uses DC-8 nephelometers, not the P-3B units.
- Tests that did not decide it either way (recorded so they are not rerun
  as if new): pairwise sizer ratios vs F, nephelometer clean-air noise vs F,
  PSAP/SP2 MAC vs F, nephelometer vs SMPS within profiles
  (`INSTRUMENT_DISCREPANCIES.md` Sect. 2 and 8).

What would overturn the decision: an ACTIVATE control returning ~0 instead
of ~+1, or a statement from LARGE that the 2013TX/2014 optics were
multiplied by `stdPT`.

## 4. How the pipeline applies it

- The source ICARTT files are not modified (the archive stays as
  distributed). The override lives in the configs
  (`configs/discoveraq_2013tx_full.json`, `configs/discoveraq_2014_full.json`):
  `merge.basis_overrides = [{"instrument_regex": "LARGE-OPTICAL", "basis":
  "ambient", "reason": ...}]`.
- `netcdf_export.ColumnMeta` applies it: matching columns get
  `measurement_conditions = "ambient"`, plus `measurement_conditions_header`
  (what the file says) and `measurement_conditions_note` (the reason). The
  windowed and retrieval variables now take their basis from the source
  columns instead of a hard-coded "STP" (commit fac0fe1).
- Consequences for the products: the V8 retrievals of TX/2014 combined
  ambient sizers with optics that are also ambient, so they are internally
  consistent and need no rerun for this reason. V9 (ambient basis
  everywhere, `V9_AMBIENT_BASIS_PLAN.md`) converts nothing on DISCOVER-AQ
  except the products that really are STP (PI-Neph, CCN STP columns, SP2
  2013CA/2013TX); the CCN files ship both bases as separate columns.
