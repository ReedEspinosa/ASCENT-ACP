# Instrument discrepancies and measurement-basis findings

Written 2026-12-08 (Reed + Claude), after V8 shipped. Read-only analyses of
the V8 result bundles and the merged 1 Hz inputs; nothing here changed the
pipeline. Scripts: `processing_logs/discrepancy_checks_20261208/` (run from
that folder; they read the V8 `*.pkl`/`*.nc` outputs and the merged inputs).
Numbers are medians [10th, 90th percentile] over retrieved windows unless
stated.

Purpose: one place for what disagrees with what, which instrument the
evidence implicates, how confident that attribution is, and what V8 does
about it. Motivated by the question of whether the V8 PSD correction should
be anchored to the SMPS below the 0.2 um slope hinge (V8_CHANGES_SPEC.md
Sect. 14, corrected T5b note).

## 1. What each comparison can and cannot show

- **Scattering vs sizer PSD (Mie).** Constrains the product (sizer amplitude
  x nephelometer calibration) near the scattering-weighted diameter
  (~0.25-0.5 um; D <= 0.2 um carries ~10% of Sc550). Cannot say which side
  is wrong.
- **Scattering spectral shape.** One tilt parameter at the same sizes;
  sigma(AE 450/700) ~0.18 per window under our covariance (8% per channel,
  half common). Per-channel calibration errors masquerade as PSD tilt.
- **Absorption.** No PSD information: IRI and its spectral slope absorb it.
- **SMPS vs OPC overlap.** Usable at ~0.14-0.26 um only (edges disagree,
  item D8). Tells which sizer is odd when they disagree; cannot arbitrate a
  deficit common to all sizers (item D1).
- **Second nephelometer (PI-Neph, DISCOVER-AQ 2013CA; also SEAC4RS).**
  Independent calibration, so the only check on the nephelometer amplitude.
  Shared inlet (PI-Neph piggy-backed on the LARGE inlet; per Reed's notes it
  sat close to the TSI nephelometers in the line, the sizers split off
  earlier). PI-Neph PSD retrievals are NOT independent of its scattering.
- **APS.** Lower bound only near its small end (counting efficiency, density
  and shape factor, impactor overlap).
- **CPC vs integrated SMPS number.** Dominated by ultrafine particles, so
  weak for the accumulation mode.
- **NOAA photoacoustic absorption (SEAC4RS).** Not used (the PIs considered
  it unreliable in flight). Cavity-ringdown extinction minus a modest
  absorption term is a usable scattering check (not yet done).

## 2. Measurement basis (STP vs ambient)

Header labels (`icartt_headers.measurement_conditions`, survey script
`basis_survey.py`):

| campaign | optics (TSI, PSAP) | sizers (SMPS, UHSAS, LAS) | composition | cloud probes |
|---|---|---|---|---|
| ACTIVATE 2020-22 | STP | STP | STP | ambient |
| KORUS-AQ | STP | STP | STP | - |
| SEAC4RS | STP (some unlabeled) | STP (some unlabeled) | STP | unlabeled |
| DISCOVER-AQ 2013CA | ambient | ambient | ambient | - |
| DISCOVER-AQ 2013TX, 2014 | **STP** | **ambient** | ambient | - |

PI-Neph (2013CA) is labeled STP. LARGE's own conversion factor `stdPT`
equals 1/F, with F = (P/1013.25 hPa)(273.15 K/T) from the static P and T
(stdPT x F = 1.002-1.003), and is shipped in the 2013TX/2014 optical and
size-distribution summary files: the mixed labels look deliberate.

The pipeline currently converts nothing: TX/2014 retrievals mix ambient
PSDs with STP optics, and the export hard-codes
`measurement_conditions: "STP"` on measured scattering, absorption and the
PSD (`netcdf_export.py` ~1195-1282), which is wrong for DISCOVER-AQ.

**Can the data verify the labels? No.** Tests and outcomes:

1. *Pairwise ratio vs ln F, between windows* (`basis_test.py`). Controls
   (all STP) give slopes ~+0.15; DISCOVER-AQ SMPS/UHSAS +1.00 (2013TX) and
   +1.51 (2014) looked like a basis split, but see 3.
2. *Per instrument vs CO in the mixed layer* (`profile_test.py`, test B).
   Unusable: slopes +3 to +18; real vertical gradients dominate the 3-7% F
   range available.
3. *Pairwise, per size band, level legs vs ascents vs descents*
   (`band_test.py`, `leg_test.py`). A basis error multiplies every bin by
   the same F, so it must give the same slope (+-1) in every band and every
   flight mode. None does. UHSAS/LAS has a static, size-dependent pressure
   dependence (item D5) that also appears on SEAC4RS, where both are labeled
   STP. SMPS ratios on level legs reach +-2, beyond any basis error.
4. *Nephelometer/Mie(sizer) on level legs, flight fixed effects*
   (`closure_leg.py`). Same-basis controls: -0.46 (KORUS-AQ LAS) to -0.81
   (SEAC4RS UHSAS), so aerosol and instrument altitude effects alone give
   ~-0.5 to -0.8. DISCOVER-AQ 2014: LAS -0.49 (looks same-basis, against the
   labels), UHSAS +0.38.

Evidence for the labels: converting by them brings the TX/2014
nephelometer/sizer amplitude from 1.49/1.70 to ~1.27/1.22, matching KORUS-AQ
(1.23). Evidence against: test 4 for the 2014 LAS. **Undecided.**
Recommendation: convert to STP using the labels by default, with a
per-instrument override in the config, and ask LARGE (Lee Thornhill) to
confirm the TX/2014 sizer basis. The stake is 15-28% at the median F
(0.85, 0.72) in every sizer-based quantity, up to ~2x on the highest legs.

## 3. Discrepancy register

| # | discrepancy | campaigns | implicated | confidence | V8 |
|---|---|---|---|---|---|
| D1 | all sizers ~0.55-0.6x two nephelometers | DAQ 2013CA | sizers (common mode) | moderate | handled (scale) |
| D2 | sizers 1.2-1.5x below nephelometer | KORUS, DAQ 2013TX, 2014 | OPC (KORUS, TX); unknown (2014) | moderate / low | handled (scale) |
| D3 | LAS loss above ~0.4 um | SEAC4RS, DAQ | LAS | high | approximated (slope) |
| D4 | UHSAS too many large particles, drifting | SEAC4RS | UHSAS | moderate-high | handled (slope) |
| D5 | UHSAS/LAS ratio depends on pressure | SEAC4RS, DAQ 2014 | UHSAS (and LAS on SEAC4RS) | ratio high, attribution low | not modeled |
| D6 | nephelometer per-channel errors | DAQ 2014; ACTIVATE 2021/22, DAQ 2013TX | nephelometer channel(s) | moderate | curvature term only |
| D7 | ambient enhancement below gamma synthesis | DAQ 2013CA | model (gamma vs kappa) | moderate | inherited |
| D8 | SMPS edge mismatch, altitude behavior | DAQ, SEAC4RS | SMPS (and OPC edge bins) | moderate | limits usable overlap |
| D9 | relative basis of sizers vs optics | DAQ 2013TX, 2014 | labels (either side) | open | not converted |
| D10 | sub-hinge PSD factor is extrapolation | SEAC4RS, KORUS | V8 parameterization | high | open design question |

### D1. Common sizer deficit, DISCOVER-AQ 2013CA

- Mie on the archived PSD / TSI submicron (532 nm) 0.59 [0.53, 0.65];
  / PI-Neph 0.54 [0.43, 0.65] (1996 windows, 10 flights).
- PI-Neph (converted to ambient) / TSI total 1.06 [0.83, 1.26], flight
  medians 0.93-1.18 (1.15 unconverted). Both report RH ~12%.
- SMPS, UHSAS and LAS agree with each other: SMPS/UHSAS 0.84 (0.14-0.20 um),
  0.95 (0.20-0.26), 0.93 (0.26-0.32); UHSAS/LAS 0.83-0.91 (0.14-0.40 um).
- Pure amplitude: archived-PSD AE matches the measured AE (dAE -0.03).
- Constant: flight medians 0.56-0.61, interquartile 0.557-0.616; no trend
  with PILS nitrate fraction (terciles 0.581/0.589/0.593), nitrate loading,
  cabin-ambient dT (~17 K; PI-Neph chamber TEMP is in K despite its label)
  or altitude.
- SMPS-integrated number = 0.52x CPC(>10 nm) but 1.00x the non-volatile
  CPC (other campaigns: 1.8-3.6x non-volatile). Suggests volatile losses in
  the sizer branch, but ultrafine-dominated and not mirrored by a nitrate
  dependence of the deficit.
- Why the sizers rather than the nephelometers: two independently
  calibrated nephelometers agree to 6%, humidity is ruled out, truncation
  and calibration errors are a few percent; a fixed loss in a sizer branch
  is physically easier than a 70% excess in a nephelometer branch. Not
  proven: the nephelometers share part of the line. Open: whether the TSI
  nephelometers used the 2 um-cut drier (if so their path differed from
  PI-Neph's and the agreement is more independent).
- V8: scale 1.80, slope -0.07, amplitude 1.73; consistent with the evidence.
  An SMPS anchor would be wrong here.

### D2. Moderate sizer deficit, KORUS-AQ and DISCOVER-AQ 2013TX/2014

- KORUS-AQ: nephelometer/LAS amplitude 1.23; SMPS/LAS 1.26 [0.97, 1.61]
  (0.14-0.20 um), flat with altitude. SMPS sides with the nephelometer:
  LAS-specific deficit.
- DAQ 2013TX: amplitude 1.49 (~1.27 after label conversion); SMPS/UHSAS
  1.48 [1.08, 1.94] (0.14-0.20), 1.58 (0.20-0.26), 1.2-1.6 at all
  altitudes. UHSAS-specific.
- DAQ 2014: amplitude 1.70 (~1.22 after label conversion); SMPS/UHSAS 0.93,
  UHSAS/LAS 0.93-1.08 to 0.4 um. All sizers agree; no second nephelometer.
  Same ambiguity as D1, smaller; a ~2.5-sigma nephelometer calibration
  error is not excluded.

### D3. LAS loss above ~0.4 um

- SEAC4RS UHSAS/LAS: 0.91 (0.14-0.20), 1.02 (0.2-0.3), 2.30 (0.3-0.4),
  11.2 (0.4-0.5), 10.2 (0.5-0.7). DAQ 2013CA: 1.96 at 0.4-0.5; DAQ 2014:
  2.44 and 2.23 at 0.4-0.7. Non-physical step between the 398 and 447 nm
  bins on SEAC4RS (CAMPAIGN_NOTES_SEAC4RS.md).
- LAS agrees with the SMPS below 0.26 um (SEAC4RS 0.92, 1.09).
- V8: scale 1.39, slope +0.37, amplitude 1.65 on SEAC4RS LAS windows; the
  power law is a stand-in for a step, so shape-sensitive products carry an
  error the uncertainties exclude. UHSAS and LAS fit states agree on the
  products to 0.1-0.3% (T5).

### D4. SEAC4RS UHSAS large-end excess and drift

- Archived/measured scattering 1.02 / 1.12 / 1.19 at 450/550/700 nm;
  dAE -0.31 [-0.50, -0.18] (beyond the ~0.18 per-window sigma).
- APS at 0.42-0.85 um (geometric): archived UHSAS ~3x the APS (lower bound).
- SMPS agrees at 0.14-0.26 um (1.03, 1.14), so the excess is above ~0.3 um.
- Per-flight amplitude 0.66-1.64 (V7 closure drift ~0.8-1.0 early to
  1.2-1.5 late); V7 closure ~1.24 below 1 km, ~0.90 at 5-8 km.
- V8: slope -1.24 [-2.15, -0.64], slope flag on 52% of UHSAS windows.

### D5. UHSAS/LAS pressure dependence

- Level-leg slopes d ln(UHSAS/LAS)/d ln F: SEAC4RS -0.72, -0.76, -0.34,
  +0.07 (0.10-0.14, 0.14-0.20, 0.20-0.28, 0.28-0.40 um); DAQ 2014 -0.72,
  -0.76, -0.75, -0.63; DAQ 2013CA ~0. Ascents and descents agree (static,
  not a time lag).
- Relative to the SMPS on level legs: UHSAS reads relatively high at low
  pressure (SMPS/UHSAS +0.24/+0.38 SEAC4RS, +1.01 DAQ 2014) and on SEAC4RS
  the LAS relatively low (SMPS/LAS -0.41/-0.34). Attribution leans on the
  SMPS, whose own altitude behavior is suspect (D8).
- Mostly at small sizes, which carry little scattering; not modeled in V8.

### D6. Nephelometer per-channel errors

- DAQ 2014: 550 nm off a power law through 450/700 by 20-27% on 07-31,
  08-06, 08-07; curvature term 25% campaign-wide; wild scale/slope values.
- ACTIVATE 2021/22, DAQ 2013TX: Mie predicts the held-out 550 nm +5.6 to
  +6.1% high (power law: 2.2-3.3%). Cause open (channel calibration vs
  PSD shape).
- Per-channel calibration behaves like a flight- or period-level bias, but
  is modeled as per-window noise.

### D7. Ambient enhancement, DAQ 2013CA

- Modeled / gamma-synthesized ambient Sc550 0.956 (enhancement ratio
  0.948); V7 0.946. 0.987 below 30% RH, 0.945 at 50-70%; r = -0.38 with
  within-window RH variability. Gamma power law vs kappa-Kohler
  extrapolation where f(RH) ~1.33.

### D8. SMPS edges and altitude behavior

- OPCs exceed the SMPS at 0.10-0.14 um (SMPS/OPC 0.70-0.85 in 4 of 6
  files) and at 0.26-0.32 um on SEAC4RS (0.55 UHSAS, 0.80 LAS).
- Level-leg SMPS ratio slopes up to +-2 on DISCOVER-AQ (2013TX SMPS/UHSAS
  ~+2 in every band; 2013CA SMPS/LAS down to -2.1).
- SMPS N / CPC(>10 nm): 0.52 (2013CA), 1.47 (2013TX), 0.71 (2014), 0.63
  (SEAC4RS).
- ACTIVATE: no overlap (SMPS ends at 0.094 um); SMPS/LAS continuous across
  the stitch (0.91-0.95).

### D9. Relative basis of sizers vs optics, DAQ 2013TX/2014

See Sect. 2. Labels: sizers ambient, optics STP; data cannot verify.

### D10. V8 sub-hinge PSD factor (modeling, not a measurement)

- The V8 scale multiplies every bin (SMPS included) and the slope only
  optical bins above 0.2 um, so the factor at and below 0.2 um equals the
  scale, which is the fitted power law extrapolated from ~0.3-0.5 um.
- Where no common deficit exists it is unsupported: SEAC4RS UHSAS 1.90 vs
  SMPS-implied 1.03; SEAC4RS LAS 1.40 vs 0.92; KORUS-AQ 1.83 vs 1.26.
  Where a common deficit exists it is right (DAQ 2013CA 1.80, D1).
- Effect (SEAC4RS, anchored test with factor 1 at D <= 0.2 um and
  exp(a x + c x^2) above, 100 matched windows): scattering products, SSA
  and kappa < 1% / <= 0.002; IRI +8.6% (UHSAS) / +2.5% (LAS); unmeasured
  abs450 -4%; residual chi2 0.13 -> 0.9 (1 dof); T5 IRI agreement
  1.000 -> 1.05. D <= 0.2 um carries ~10% of Sc550, ~21% of Abs532, ~29% of
  volume in the fit state.
- Candidate fix: a common sizer amplitude with an informative prior (width
  informed by D1, ln 1.7 ~ 0.5) plus an OPC-relative shape anchored at the
  SMPS overlap, flexible enough that the tilt does not drag the amplitude.
  Untested.

## 4. Inferences made and withdrawn on 2026-12-08

Recorded so they are not repeated:
- "The products do not see sizes below 0.2 um" (T5b note): wrong for
  absorption and IRI (D10).
- "On DAQ 2013CA/2014 the nephelometer is suspect": wrong for 2013CA
  (PI-Neph agrees with the TSI, D1); open for 2014 (D2).
- "On DAQ 2013TX/2014 the SMPS is ambient and the UHSAS STP-like, contrary
  to the labels; converting by the labels would break the 2014 retrieval":
  not supported once instrument pressure effects in the all-STP controls
  are accounted for (Sect. 2).

## 5. Next steps

1. STP conversion with label defaults and per-instrument overrides; fix the
   hard-coded `measurement_conditions`; add `stp_to_ambient_factor`; rerun
   DAQ 2013CA/TX/2014, re-export the rest.
2. LARGE confirmation of the TX/2014 sizer basis and the 2013CA sizer
   plumbing (drier, split point, dilution) is unlikely (Thornhill mostly
   gone; Shook not on these campaigns and not yet answering on the
   backscatter request), so decisions here rest on the labels and the
   evidence above.
3. SEAC4RS independent amplitude check: PI-Neph 473/532/671 nm and NOAA
   cavity-ringdown extinction against the TSI.
4. Test the D10 candidate on matched SEAC4RS and DAQ 2013CA windows.
