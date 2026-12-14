# Instrument discrepancies and measurement-basis findings

Written 2026-12-08 (Reed + Claude), after V8 shipped. Read-only analyses of
the V8 result bundles and the merged 1 Hz inputs; nothing here changed the
pipeline. Scripts: `processing_logs/discrepancy_checks_20261208/` (run from
that folder; they read the V8 `*.pkl`/`*.nc` outputs and the merged inputs).
Numbers are medians [10th, 90th percentile] over retrieved windows unless
stated.

Second pass the same day (Claude, review; scripts in
`processing_logs/discrepancy_checks_20261208/drivers/`): what drives the
discrepancies (Sect. 6) and the tests that would confirm or falsify each
driver (Sect. 7). Sect. 1-5 are changed only where marked "second pass".

Third pass the same day (Claude, review of the second pass; marked "third
pass"; scripts `pineph_legs.py`, `rhdry_backout.py`): corrections to H1,
H6 and the test order, D11 (closure altitude slope) and test L0 added.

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
  weak for the accumulation mode. Second pass: the ratio barely changes
  with the share of number below 30 nm (Sect. 6.2 H8), so it is not driven
  by ultrafines; it is still a test of the SMPS below ~100 nm, not of the
  accumulation mode (on SEAC4RS the number above 70 nm matches the NOAA
  UHSAS while SMPS/CPC is 0.63).
- **CCN vs sizer number above the critical diameter (second pass).** An
  independent counter for 60-300 nm, insensitive to optical sizing; needs
  kappa (0.2-0.6 bracket) and the CCN STP column converted with F.
- **1 Hz counting noise of the optical sizers (second pass).** In sparse
  bins the mean/variance of the archived concentration is the sample volume
  per second that the processing divided by. Shows any factor applied in
  processing (STP conversion, dilution correction, flow calibration);
  blind to an uncorrected loss or dilution ahead of the instrument.
- **NOAA humidified UHSAS and AMS (SEAC4RS, second pass).** Sizer and
  mass references outside the LARGE sizer branch. NOAA archives only
  integrals (N, S, V over 0.07-1 um) at its own RH (mostly ~78%).
- **NOAA photoacoustic absorption (SEAC4RS).** Not used (the PIs considered
  it unreliable in flight). Cavity-ringdown extinction minus a modest
  absorption term is a usable scattering check (not yet done). Second pass:
  done in the V6 closure review (CAMPAIGN_NOTES_SEAC4RS.md): submicron
  nephelometer + PSAP vs cavity ringdown at 532 nm 0.96-1.13 per flight.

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
5. *Counting noise of the optical sizers* (`drivers/poisson_veff.py`,
   second pass). The implied sample volume per second (0.45-1.0 um bins)
   is flat with F in the STP-labelled archives (SEAC4RS UHSAS 1.0-1.3, LAS
   0.9-1.0; KORUS-AQ LAS 1.05-1.19; ACTIVATE 2021 LAS 0.96-1.07 cm3 s-1
   over F 0.25-1.0) and rises as 1/F in all three DISCOVER-AQ deployments
   (times F: 2014 UHSAS 1.02-1.16, LAS 1.15-1.25; 2013TX 1.20-1.30; 2013CA
   1.02-1.11 at F > 0.8). The DISCOVER-AQ sizer files are the STP-style
   product times F: ambient, as labelled. Both instruments set sample flow with a
   mass-flow controller (Kupc et al. 2018; TSI 3340 manual), which is what
   a constant standard volume implies. The same numbers show that no extra
   factor was applied in the 2013CA processing.
6. *Clean-air noise of the nephelometer* (`drivers/neph_noise_basis.py`,
   second pass). Exponent of the 1 Hz noise against F in blocks with
   |Sc550| < 3 Mm-1: STP-labelled DC-8 archives -0.40 to -0.50 (SEAC4RS,
   KORUS-AQ); ambient-labelled 2013CA +1.0; STP-labelled 2013TX +0.8 and
   2014 +1.0 to +1.2. TX/2014 behave like 2013CA, not like the STP
   archives. Inconclusive: the P-3B files are smoothed (noise 0.1-0.9
   against 0.9-1.6 Mm-1) and their clean-air variability is probably
   atmospheric, so the two templates are not the same signal.
7. *PI-Neph (STP) / TSI on 2013CA* (`pineph_legs.py`, third pass). Labels
   predict -1. Between windows -0.14 [-0.64, +0.37]; level legs with
   flight fixed effects -0.72 [-0.85, -0.52] (82 legs, but PI-Neph legs
   span only F 0.85-0.95); within profiles -0.46 [-1.50, +0.69]. Leans
   toward the 2013CA labels, not secure given the +-0.5 drift of the
   same-basis controls. The PI-Neph chamber sits at ~1.04x static pressure
   and 301 K (its TEMP column is in K despite the "deg C" label), so its
   STP conversion from chamber conditions is credible (to be confirmed by
   Reed). This is the template that tests 6 and B1 assume ("2013CA optics
   ambient"), so both inherit this uncertainty.
8. *LARGE's own ambient-RH products, TX/2014* (`rhdry_backout.py`, third
   pass). ln(Sc550_total_amb / Sc550_total) follows the gamma law exactly
   (coefficient on -gamma ln(100-RH_amb) 1.01 on 2013TX, 1.11 on 2014) with
   no density term (coefficient on ln stdPT +0.05, -0.08): LARGE's "_amb"
   columns are ambient RH at the dry columns' basis, not ambient T, P. The
   dry-nephelometer RH implied by their calculation is low (median ~7% on
   2013TX, ~15% on 2014; noisy, and it drifts with our RH_amb, so ours and
   theirs differ). An assumption of their processing, not a measurement.

Evidence for the labels: converting by them brings the TX/2014
nephelometer/sizer amplitude from 1.49/1.70 to ~1.27/1.22, matching KORUS-AQ
(1.23). Evidence against: test 4 for the 2014 LAS. **Undecided.**
Recommendation: convert to STP using the labels by default, with a
per-instrument override in the config, and ask LARGE (Lee Thornhill) to
confirm the TX/2014 sizer basis. The stake is 15-28% at the median F
(0.85, 0.72) in every sizer-based quantity, up to ~2x on the highest legs.

**Second pass: the sizer half is verified, the optics half is not.** Test 5
settles that the TX/2014 UHSAS and LAS are ambient. What remains is whether
the TX/2014 optics really are STP. Three indications that they are on the
same basis as the sizers, against their label: test 4 (2014 LAS); test 6;
and the number closures of Sect. 6.2, which put the 2013TX UHSAS deficit
at 1.4-1.6 (CCN, SMPS overlap), equal to the scattering amplitude as
archived (1.49-1.53) and not to the converted one (1.27). The KORUS-AQ match is
not evidence for the labels: its 1.23 is LAS saturation and goes to 1.0 in
clean air (H2). None of the three is decisive. Recommendation (Claude):
keep the conversion switchable per instrument and do not make the label
conversion the default for the TX/2014 optics until tests B1-B3 of Sect. 7
are run; B1 and B4 need no new data.

**Third pass.** Two of the three indications above are weaker than stated.
Test 6 uses 2013CA as the ambient template, and test 7 leans toward the
2013CA optics being as labelled but does not secure it. The number-closure
argument compares a deficit measured at 0.14-0.26 um (SMPS overlap) with a
scattering amplitude set at 0.25-0.5 um, and a size-dependent UHSAS error
(H5-type) can separate the two by ~15%, about the 17% B4 must resolve
(1.49 against 1.27). The TX/2014 dry-nephelometer RH is not archived (the
configs assume 30%; the header says only "less than 40%"), which adds up to
~10-15% (gamma 0.3-0.5) of unknown humidity enhancement, though test 8
suggests it was low. Rank B1 above B4.

## 3. Discrepancy register

| # | discrepancy | campaigns | implicated | confidence | V8 |
|---|---|---|---|---|---|
| D1 | all sizers ~0.55-0.6x two nephelometers | DAQ 2013CA | sizers (common number loss, H1) | high | handled (scale) |
| D2 | sizers 1.2-1.5x below nephelometer | KORUS, DAQ 2013TX, 2014 | LAS saturation (KORUS, H2); UHSAS number (TX, H3); unknown (2014) | high / moderate / low | handled (scale) |
| D3 | LAS loss above ~0.4 um | SEAC4RS, DAQ, KORUS | LAS calibration curve: mis-sizing at the 398/447 nm bin edge (H4) | high | approximated (slope) |
| D4 | UHSAS too many large particles, drifting | SEAC4RS | UHSAS upper gain stages (H5) | high | handled (slope) |
| D5 | UHSAS/LAS ratio depends on pressure | SEAC4RS, DAQ 2014 | UHSAS (and LAS on SEAC4RS) | ratio high, attribution low | not modeled |
| D6 | nephelometer per-channel errors | DAQ 2014; ACTIVATE 2021/22, DAQ 2013TX | nephelometer channel(s) | moderate | curvature term only |
| D7 | ambient enhancement below gamma synthesis | DAQ 2013CA | model (gamma vs kappa) | moderate | inherited |
| D8 | SMPS edge mismatch, altitude behavior | DAQ, SEAC4RS | SMPS (and OPC edge bins) | moderate | limits usable overlap |
| D9 | relative basis of sizers vs optics | DAQ 2013TX, 2014 | optics label wrong: optics ambient like the sizers (Sect. 8 B3) | moderate-high | consistent as is |
| D10 | sub-hinge PSD factor is extrapolation | SEAC4RS, KORUS | V8 parameterization | high | open design question |
| D11 | closure falls with pressure in every campaign (third pass) | all, incl. all-STP controls | common to all sizers vs nephelometer (not an OPC leak; Sect. 8 B4) | open | not modeled |
| D12 | sea salt drives the ACTIVATE 2021/22 amplitude (Sect. 8) | ACTIVATE 2021/22 | "submicron" nephelometer sees sea salt (wet and/or not removed as modeled) | high | fine PSD scaled to absorb it |
| D13 | in situ ambient extinction 0.67-0.91 of HSRL-2, also when dry (Sect. 8 B3) | DAQ 2013TX (1.50 dry), 2014 (1.18), 2013CA (1.10) | open (inlet losses, HSRL calibration) | moderate | not modeled |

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
- Second pass (H1): the SMPS/CPC ratio is not ultrafine-driven (0.57 where
  under 5% of number is below 30 nm, 0.46 where over 60%), CCN gives
  0.61-0.67, and the amplitude is flat with loading. A size-independent
  number loss ahead of all three sizers; not evaporation, not coincidence.
- Third pass: a flow split does not lower concentration. What fits is
  particle-free air added upstream of the sizers (a makeup or purge flow
  on their branch) or a common internal leak of filtered air; test 5 cannot
  see the latter, because processing used the indicated flow. The PILS
  closure with the pipeline's own remap is ~0.68, matching the
  nephelometer and CCN (H1 evidence).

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
- Second pass: KORUS-AQ amplitude rises with loading from 0.97 to 1.39
  (H2, published LAS saturation); 2013TX is a UHSAS-only number deficit of
  1.4-1.6 against CCN and the SMPS (H3); 2014 has CCN 0.66-0.85 and
  SMPS/CPC 0.65-0.69, the 2013CA pattern at lower strength (H1), and its
  size depends on the open optics basis (Sect. 2).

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
- Second pass (H4): the step sits at the same bin edge in SEAC4RS, 2013CA,
  2014 and KORUS-AQ, with a pile-up one bin below. Moore et al. (2021)
  report it and attribute it to the calibration curve at the onset of Mie
  resonances: particles are mis-sized, not lost.
- Third pass: mis-sizing conserves number (test L0). Downward mis-sizing
  also loses scattering ((355/450)^3 ~0.5 in volume per particle moved),
  so the V8 slope compensates the scattering correctly; the wrong shape
  matters for the fitted PSD and the unmeasured products, not for closure.

### D4. SEAC4RS UHSAS large-end excess and drift

- Archived/measured scattering 1.02 / 1.12 / 1.19 at 450/550/700 nm;
  dAE -0.31 [-0.50, -0.18] (beyond the ~0.18 per-window sigma).
- APS at 0.42-0.85 um (geometric): archived UHSAS ~3x the APS (lower bound).
- SMPS agrees at 0.14-0.26 um (1.03, 1.14), so the excess is above ~0.3 um.
- Per-flight amplitude 0.66-1.64 (V7 closure drift ~0.8-1.0 early to
  1.2-1.5 late); V7 closure ~1.24 below 1 km, ~0.90 at 5-8 km.
- V8: slope -1.24 [-2.15, -0.64], slope flag on 52% of UHSAS windows.
- Second pass (H5): confirmed against the NOAA UHSAS and the AMS; the
  drift is confined to sizes above the UHSAS G2-G1 gain boundary and the
  sample volume is stable, so it is sizing, not flow.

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
- Second pass (H8): the pre-ACTIVATE SMPS carries no CPC-based correction
  and is low against the CPC in every campaign but 2013TX.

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
- Second pass: independent support for both halves. On SEAC4RS the SMPS +
  LAS number above 70 nm matches the NOAA UHSAS within ~10%, so the SMPS is
  a fair anchor there; on 2013CA CCN and CPC both put the SMPS at ~0.6, so
  it is not (H1, H8).

### D11. Closure falls with pressure (third pass)

- Nephelometer / Mie(sizer) on level legs with flight fixed effects, all
  labelled STP: SEAC4RS UHSAS -0.81 [-1.17, -0.30], LAS -0.61; KORUS-AQ LAS
  -0.46 (Sect. 2 test 4). The sizer-based scattering falls relative to the
  nephelometer as pressure falls, by ~30-60% per unit ln F, in campaigns
  with no basis question. V7 SEAC4RS UHSAS closure ~1.24 below 1 km and
  ~0.90 at 5-8 km is the same effect.
- Candidates: a pressure-dependent sizer flow error (H6, sizer reads low
  aloft at all sizes); a real change of the aerosol with altitude beyond
  what the PSD fit represents; a nephelometer-side error that grows aloft.
  Not D5 (D5 is size-dependent and of the opposite sign at small sizes).
- Matters for the closure-slope templates of tests 4 and B4 (it is the
  "-0.46 to -0.81" they use) and for any altitude-resolved product.
- Tests: A1, A2 (extended), Sect. 7.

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

Second pass (Claude), same purpose:
- "The LAS step at 398/447 nm is a gain-stage or detector crossover":
  wrong. The LAS gain boundaries are near 300-330 nm and above 1 um; the
  published cause is the calibration curve (H4).
- "Counting noise shows the TX/2014 labels are right": true for the sizers
  only; the optics side is open (Sect. 2).
- "All sizers share a number deficit on SEAC4RS, as SMPS/CPC = 0.63
  suggests": wrong above 70 nm (NOAA UHSAS, H5).
- "PILS mass confirms the 2013CA factor of 1.7": too strong. 0.60 as
  archived becomes ~0.86 after PSL-to-ammonium-sulfate sizing; direction
  only (H1). [Third pass: reversed. The ~0.86 used a literature volume
  factor of 1.44; the pipeline's own remap gives ~1.13 for the DISCOVER-AQ
  UHSAS, so PILS gives ~0.68 and supports the factor (H1).]
- "ACTIVATE closes near 1": wrong. V8 amplitude is 1.33-1.40 in 2021/22
  (0.92 for the 2020 total channel).

Third pass:
- "Particle-free air added, or a flow split" (H1): a split does not lower
  concentration; dilution or an internal leak of filtered air.
- "H6 explains D5": no. A leak makes the UHSAS read low at low pressure; D5
  has it reading relatively high at small sizes. H6 is a candidate for D11.
- "The 2013CA PI-Neph/TSI slope excludes -1" (chat, 2026-12-08): based on
  windows with F 0.86-0.95 only; level legs give -0.72 [-0.85, -0.52]
  (test 7).

## 5. Next steps

1. STP conversion with label defaults and per-instrument overrides; fix the
   hard-coded `measurement_conditions`; add `stp_to_ambient_factor`; rerun
   DAQ 2013CA/TX/2014, re-export the rest. Second pass: the sizer side is
   verified; hold the label default for the TX/2014 optics until tests
   B1-B3 (Sect. 7).
2. LARGE confirmation of the TX/2014 sizer basis and the 2013CA sizer
   plumbing (drier, split point, dilution) is unlikely (Thornhill mostly
   gone; Shook not on these campaigns and not yet answering on the
   backscatter request), so decisions here rest on the labels and the
   evidence above.
3. SEAC4RS independent amplitude check: PI-Neph 473/532/671 nm and NOAA
   cavity-ringdown extinction against the TSI. (Cavity ringdown: done in
   the V6 review, 0.96-1.13.)
4. Test the D10 candidate on matched SEAC4RS and DAQ 2013CA windows.
5. Driver tests, none of which needs LARGE: Sect. 7.

## 6. Drivers (second pass, 2026-12-08)

Read-only analyses of the V8 bundles, the merged inputs and the raw ICARTT
files, plus two literature searches. One pass, not independently checked.
"Amplitude" is the V8 `psd_correction_amplitude` (nephelometer over Mie on
the archived, RI-remapped PSD). F = (P/1013.25 hPa)(273.15 K/T). Scripts in
`processing_logs/discrepancy_checks_20261208/drivers/`. Papers marked (s)
were read through a text summariser, so their quotes are fragments.

### 6.1 Summary

No single driver. Most of the amplitude is a number (counting) error in the
sizers, with a different cause in each campaign; the nephelometers hold up
wherever an independent check exists.

| driver | explains | status |
|---|---|---|
| H1 size-independent number loss ahead of all three sizers (dilution or internal leak; third pass) | D1; perhaps D2 (2014) | strong for 2013CA; physical cause unknown |
| H2 optical-sizer saturation at high concentration | D2 (KORUS); part of D2 (TX) | strong for KORUS (published) |
| H3 UHSAS-only number (flow) error | D2 (TX) | moderate |
| H4 LAS calibration-curve kink at the 398/447 nm edge | D3; slope on LAS windows; perhaps D6 (ACTIVATE) | step strong (published); cost in scattering not quantified |
| H5 UHSAS sizing drift above its G2-G1 gain boundary | D4 | supported by NOAA UHSAS and AMS |
| H6 true sample flow falling with pressure (leak) | D11 (altitude trend of closure); not D5 (third pass) | untested; published precedent |
| H7 "dry" nephelometer wetter than the sizers | part of the ACTIVATE amplitude; none of D1 | partial at most |
| H8 SMPS without CPC-based correction before ACTIVATE | D8; limits D10 | moderate |
| H9 additive low-signal offset | amplitude at low loading (ACTIVATE, 2014); perhaps D6 | hypothesis only |

Not addressed: D7; D6 on 2014; D5 at small sizes on SEAC4RS (size
dependent, so not a pure flow effect).

### 6.2 Evidence

**H1. Number loss ahead of the sizers (2013CA).**
- Sizer over reference: nephelometers 0.57; CCN 0.61-0.67 for kappa
  0.4-0.6 (0.49 at 0.2; SS 0.27%, 5 flights, 1881 min); UHSAS alone above
  75 nm 0.55-0.68 of CCN; CPC(>10 nm) 0.57 where under 5% of sizer number
  is below 30 nm and 0.46 where over 60%. Published: HSRL-2 fine-mode
  number 47% above in situ, in situ AOT / AERONET 0.61 (Sawamura et al.
  2017). [Third pass: check what the in situ AOT is built from before
  citing the 0.61. If it is LARGE nephelometer extinction it argues against
  the nephelometers, not for H1; missing the bottom of a shallow winter
  boundary layer below the ~300 m spiral floor would also produce it. The
  HSRL-2 number comparison is the relevant part.]
- PILS mass (ions + 1.8 WSOC, 486 samples, nitrate 75% of ions): sizer
  volume x 1.6 g cm-3 is 0.60 of it as archived. PSL-to-ammonium-sulfate
  sizing raises volume ~1.44x (Sawamura et al. 2014), so ~0.86 (arithmetic,
  not recomputed with the remap), against a mass that is a lower bound.
  Mass scattering efficiency 4.0 m2 g-1 (normal). Sc550sub per sizer
  volume 11.3 Mm-1 per um3 cm-3 as archived, ~7.8 after sizing: at the
  ceiling for spheres (~8 for a monodisperse optimum, 5-6.5 typical).
  [Third pass: the pipeline's remap at the retrieved RRI (1.516) moves the
  DISCOVER-AQ UHSAS diameters by 1.035-1.055 (0.15-0.5 um), volume
  ~1.11-1.17x, not 1.44x. With it: PILS closure ~0.68 (matching the
  nephelometer 0.57 and CCN 0.61-0.67) and ~10 Mm-1 per um3 cm-3, above
  the sphere ceiling, which is what a sizer number loss predicts. If the
  1.44 is right for this UHSAS, the remap under-corrects DISCOVER-AQ sizes
  by ~8-10% in diameter: a separate question (C5).]
- Amplitude flat with loading: 1.69-1.80 from 10 to over 160 Mm-1. With
  slope ~0 and dAE -0.03 this excludes coincidence (grows with loading) and
  shrinkage by evaporation (conserves number).
- Counting noise: the 2013CA sample volume is nominal (Sect. 2, test 5), so
  no factor was applied in processing. The particles did not reach the
  detectors: particle-free air added, or a flow split, upstream of all
  three sizers and not of the CPC, CCN, PILS or nephelometers. [Third pass:
  a split does not change concentration; read "particle-free air added",
  including a common internal leak of filtered air, which counting noise
  cannot see.]
- Published context: no drier or diluter is documented ahead of the P-3B
  sizers (cabin and ram heating only); a LARGE diluter is documented from
  FIREX-AQ 2019 on. DISCOVER-AQ 2011 closed (Mie on the UHSAS against the
  nephelometer, slope 0.99; Crumeyrolle et al. 2014), so the deficit
  appears in 2013.
- 2014: CCN 0.66-0.85 (kappa 0.2-0.4), SMPS/CPC 0.65-0.69 at low ultrafine
  share, all sizers agree. Same pattern, weaker.

**H2. Saturation (KORUS-AQ LAS; partly 2013TX UHSAS).**
- KORUS-AQ amplitude by Sc550 band (10-20, 20-40, 40-80, 80-160, >160
  Mm-1): 0.97, 1.10, 1.17, 1.30, 1.39. Closure is ~1 in clean air.
- Published: "saturation of the LAS detector" in the haze layer, corrected
  by scaling to AMS + SP2 volume (slope 1.56 for all data, 1.00 below 20
  ug m-3; Nault et al. 2018 Sect. S8; Saide et al. 2020 (s)). Both
  instruments are limited to ~3000 counts s-1: LAS 3600 cm-3 at 50 cm3
  min-1 (TSI). UHSAS dead-time loss 5-7% at 1000, 14-19% at 3000, 35-44%
  at 10000 cm-3 (derived from the Kupc et al. 2018 formula at 60 cm3
  min-1).
- 2013TX rises 1.40 to 1.67 over 0-80 Mm-1. 2013CA and SEAC4RS LAS are
  flat (SEAC4RS 1.59-1.70; 1.84 above 160 Mm-1).

**H3. UHSAS-only number error (2013TX).**
- Sizer number above the CCN critical diameter over CCN: 0.91-1.17 with
  SMPS bins to 0.2 um (kappa 0.2-0.4), 0.64-0.71 with the UHSAS alone.
  SMPS/UHSAS 1.48-1.58 (D2). SMPS/CPC 0.91-0.93 at low ultrafine share
  (2.3 when ultrafine-dominated: the SMPS over-reports there).
- The UHSAS file revision note reads "corrected ... for ... UHSAS flow
  calibration". Whether the flow used in processing changed flight to
  flight has not been checked (test S4).

**H4. LAS calibration-curve kink.**
- Adjacent-bin ratio N(447)/N(398) of the campaign-mean LAS spectrum: 0.17
  SEAC4RS, 0.27 2013CA, 0.17 2014, 0.24 KORUS-AQ, against 0.33-0.77 for the
  pairs on either side; pile-up one bin below (N(355)/N(316) 0.72-0.87
  against 0.64-0.73 for the pair before it, except SEAC4RS; LAS/UHSAS
  peaks at 355 nm, 1.37 in 2013CA and 1.35 in 2014). The UHSAS is smooth
  across the edge.
- LAS/UHSAS, both PSL: 2013CA 1.17 at 398 nm, then 0.55, 0.72, 0.89 at
  447, 501, 562; 2014 1.00, then 0.40, 0.49, 0.36, 0.36, 0.40 (447-708);
  SEAC4RS 0.71, then 0.24, 0.36, 0.47.
- Published: "a sharp drop-off in concentration near 460-480 nm"
  (ammonium-sulfate equivalent; ~390-410 nm PSL equivalent by their
  power law), attributed to the calibration curve at the onset of Mie
  resonances, not to gain stitching; LAS gain boundaries are near 300-330
  nm and above 1 um (Moore et al. 2021). Particles are mis-sized, not
  lost, so a counting-efficiency slope is the wrong shape for it.
- ACTIVATE (AmmSO4 calibration): 2020 N(501)/N(447) 0.35, where the paper
  puts it; 2021/22 N(631)/N(562) 0.46/0.45 followed by N(708)/N(631)
  1.34/1.49 (a rise into the 708 nm bin).

**H5. UHSAS sizing drift (SEAC4RS).**
- Number 0.07-1 um over the NOAA UHSAS: SMPS + LAS 0.89 (1.03 where the
  NOAA RH is below 40%, n = 146 min), LARGE UHSAS 0.96 (1.09). The number
  is right; the volume is not.
- Volume over AMS (OA 1.3, inorganic 1.75 g cm-3): LAS 0.62 [0.45, 0.83];
  LARGE UHSAS 1.11 [0.75, 1.63], per flight 1.00-1.14 through 08-23, 1.75
  on 08-27, 1.48 on 09-02; NOAA UHSAS (RH < 40%) 0.83. LAS/NOAA volume
  0.68 at RH < 40%. Mass scattering efficiency against AMS 3.98 m2 g-1.
- LAS/UHSAS per bin is stable (1.0-1.2) at 224 nm and below and falls
  flight by flight above ~250 nm (355 nm: 1.37 on 08-06, 0.54 on 09-02).
  The UHSAS G2-G1 boundary is ~255 nm ammonium-sulfate equivalent (Moore
  et al. 2021). Per-flight sample volume is stable (0.76-1.15 cm3 s-1), so
  this is not flow.

**H6. Sample flow falling with pressure.**
- Published: a stock UHSAS lost true sample flow from 60 to ~35 cm3 min-1
  between 850 and 250 hPa through an optics-block leak while the indicated
  flow stayed constant (Kupc et al. 2018), 0.44 per ln P; a NOAA LAS sheath
  leak needed altitude-dependent corrections (Brock et al. 2019 (s)).
- The same-basis control slopes of Sect. 2 test 4 are -0.46 to -0.81.
  Counting noise cannot see this (it reads the indicated flow).
- Third pass: direction. A leak makes a sizer read LOW at low pressure, at
  all sizes. That fits D11; it does not fit D5, where the UHSAS reads
  relatively HIGH at low pressure at 0.10-0.20 um against both the SMPS and
  the LAS and shows no pressure dependence against the LAS at 0.28-0.40 um.

**H7. Humidity mismatch.**
- ACTIVATE 2021/22 (RH_Sc 43/39%, gamma 0.15/0.21): amplitude 1.33/1.40;
  the gamma law at min(RH_Sc, 40%) accounts for 1.07/1.10. Within flights
  the amplitude follows gamma at the predicted rate (0.56/0.58 against
  0.51) but RH far faster (2.2/1.8 against gamma): 1.20-1.24 at RH 29-31%,
  1.32-1.43 at 38-39%. RH_Sc is confounded with altitude and loading.
- 2013CA (RH 12%): no dependence. The pipeline gamma-corrects scattering
  to 40% only above 40% and runs Mie on the dry PSD (ISARA issue #15).
- Third pass, 2013TX/2014: no dry-nephelometer RH is archived; the configs
  assume 30% and the header says only "less than 40%". Up to ~10-15%
  enhancement against dry sizers is possible (gamma 0.3-0.5). LARGE's own
  ambient product implies a low dry RH (Sect. 2 test 8), which argues
  against it. Reed recalls struggling to keep the PI-Neph sample below 40%
  in TX (heater to ~50 C).

**H8. SMPS before ACTIVATE.**
- (SMPS + optical sizer above the SMPS top) / CPC(>10 nm), from the lowest
  to the highest ultrafine share: 2013CA 0.57 to 0.46; 2014 0.69 to 1.07;
  SEAC4RS 0.63 to 0.54; KORUS-AQ 0.87 to 0.66; 2013TX 0.91 to 2.32.
- Published: ACTIVATE applies empirical size-dependent corrections to the
  SMPS and LAS and reaches a slope of 0.96 against the CPC (Sorooshian et
  al. 2023); before that, "No size-dependent counting efficiency
  corrections are applied to either the UHSAS or LAS" (Moore et al. 2021).

**H9. Low-loading offset.** Amplitude falls with loading in ACTIVATE 2021
(1.42 below 10 Mm-1, 1.15 at 40-160), 2022 (1.41, 1.18) and 2014 (1.75,
1.53). An additive 1-2 Mm-1 on the nephelometer, or a sizer threshold,
would do it. Untested. Third pass: a third mechanism to rule out first:
large PSD bins that are missing or LLOD-flagged at low loading truncate the
PSD, lower the Mie scattering and raise the amplitude (test O0).

## 7. Tests to run next (second pass)

Each test names what would confirm and what would falsify the driver. None
needs LARGE. "Bundles" = existing V8 outputs and merged inputs; "download"
= data not yet on disk. Suggested order: B1 and B4 (they decide the STP
conversion), C1, S1, L1, U1, then the rest. Third pass: B1 before B4 (B4
is confounded by size-dependent UHSAS errors and the unknown TX/2014
nephelometer RH, Sect. 2); S3, L0 and O0 are quick and can run any time;
C0 needs a DISCOVER-AQ 2011 merge first (no merged input on disk).

**Basis of the TX/2014 optics (Sect. 2; decides the conversion)**
- B1. Absorption per black-carbon mass against altitude. Slope of
  ln(Abs532 / SP2 mass) on ln F, windows with flight fixed effects.
  Templates: 2013CA (optics ambient, SP2 labelled STP) should give +1;
  SEAC4RS and KORUS-AQ (both STP) 0. TX/2014 at 0 confirms the STP label;
  at +1 the optics are ambient and must not be converted. Check the SP2
  header basis per deployment first. Bundles. Third pass: the 2013CA
  template assumes its optics are ambient, which test 7 leans toward but
  does not secure; use SEAC4RS/KORUS-AQ (0) as the primary template and
  report 2013CA alongside.
- B2. P-3B spiral bottoms against Colorado ground nephelometers. The sites
  sit near 840 hPa, so STP over ambient is ~1.3, far outside instrument
  agreement (the published 2013CA comparison agrees in the mixed layer).
  Needs the ground basis stated. Download.
- B3. HSRL-2 532 nm extinction, ambient by construction, against in situ
  ambient-RH extinction on coincident spirals. If the in situ values are
  STP and used unconverted, the ratio follows 1/F with altitude. Download.
- B4. Run V8 for 2013TX and 2014 both ways and compare the amplitude with
  the number deficits, which do not depend on the optics basis (2013TX:
  UHSAS/CCN and SMPS/UHSAS give 1.4-1.6). The right basis makes them equal
  where the slope is ~0. Also compare the altitude slope of the closure
  with the same-basis controls (-0.46 to -0.81). Bundles plus two reruns.
  Third pass: decisive only if the two amplitudes differ by more than the
  ~15% that size-dependent UHSAS errors and nephelometer humidity can
  produce.
- B5. Repeat test 6 with matched signals: legs above the boundary layer
  with CPC below ~300 cm-3 and no vertical motion, so that atmospheric
  structure is small. Decisive only if the P-3B noise then reaches the
  DC-8 level. Raw files.

**H1 (2013CA number loss)**
- C0. Run the closures of Sect. 6.2 (nephelometer, CCN, CPC) on
  DISCOVER-AQ 2011, same aircraft and group. Published closure there is
  0.99; an amplitude near 1 dates the loss to the 2013 installation, an
  amplitude near 1.7 makes it a property of the method. Needs a 2011 run.
- C1. APS overlap at 0.7-1.0 um geometric against the UHSAS and LAS, in
  2013CA, 2014 and SEAC4RS. APS/sizer near 1.7 in 2013CA only puts the APS
  outside the affected branch and confirms a branch-specific loss; near 1
  in 2013CA means the APS shares it. Limited by APS efficiency and
  density. Bundles.
- C2. CCN closure per flight with kappa from the PILS composition of each
  sample instead of a bracket. Confirmed if every flight gives 0.57-0.65
  with no trend in the critical diameter; falsified if a plausible kappa
  brings any flight to ~1. Bundles.
- C3. Response time. Added air in a mixing volume lengthens the sizer
  response. Lag and smoothing width of UHSAS total number against the CPC
  and nephelometer at plume edges, 2013CA against 2013TX and 2014. Raw
  files.
- C4. Ground sizers and AMS at Fresno against P-3B spiral bottoms: an
  independent sizer for the same air. Download.
- C5. Recompute the PILS closure with remapped diameters and add the
  TD-LIF nitrate, replacing the arithmetic in H1. Bundles.

**H2 and H3 (saturation, UHSAS flow)**
- S1. Dead-time fit: amplitude against the sizer count rate (archived
  number x flow), N_true = N_meas / (1 - tau N_meas Q). Confirmed if one
  tau fits every flight, is physical (5e-5 to 8e-5 s for the UHSAS; a LAS
  limit near 3000 counts s-1) and the intercept is 1; falsified if the
  amplitude tracks scattering but not count rate, for example in dust
  layers with high scattering and few particles. Yields a usable
  correction. Bundles.
- S2. Counting noise under saturation: dead time makes counts more regular
  than Poisson, so the sample volume from `poisson_veff.py` should rise
  with count rate in KORUS-AQ haze and not in 2013CA. Raw files.
- S3. SMPS/LAS overlap ratio and AMS + SP2 volume over LAS volume against
  count rate (should reproduce the published 1.56 falling to 1.00).
  Bundles. Third pass: the KORUS-AQ SMPS/LAS overlap is already computed
  (`opc_smps.py` output; 1.26, flat with altitude); saturation predicts it
  rises with LAS count rate.
- S4. 2013TX per flight: sample volume from counting noise, times F,
  against SMPS/UHSAS and amplitude. A flow-calibration error predicts all three
  move together flight to flight; no relation falsifies H3 in favour of
  H2. Raw files and bundles.

**H4 (LAS kink)**
- L0 (third pass). Number conservation across the kink: if particles are
  mis-sized, the LAS excess at 316-398 nm equals its deficit at 447-708 nm
  in number, against the UHSAS (2013CA, 2014). On SEAC4RS (no pile-up) use
  the NOAA UHSAS as the reference, because the LARGE UHSAS is inflated
  above ~255 nm (H5). Not conserved = a real loss. Bundles.
- L1. Per-bin LAS/UHSAS after the pipeline's remap at the retrieved RRI
  (`drivers/binsteps.py` on remapped spectra). If the step is gone the
  remap already handles it and the residual slope has another cause; if it
  stays, the remap needs the real calibration curve. Bundles.
- L2. Forward model: Mie response at 633 nm over the LAS collection angles
  for ambient RI, mapped through a PSL calibration curve with and without
  smoothing across the resonance, applied to UHSAS spectra. Confirmed if
  it reproduces the dip at 447-501 nm and the pile-up at 355 nm with no
  free parameter and the depth changes with RI (sulfate against smoke
  flights); a fixed depth for every aerosol type points to electronics.
- L3. Fix test on SEAC4RS LAS windows: mask or remodel the 355-631 nm bins
  in place of the slope term. Prediction: amplitude falls toward the
  UHSAS-window value, slope goes to ~0, and the two fit-state PSDs (not
  only the products) agree.
- L4. ACTIVATE: per-flight depth of the notch (447/501 nm in 2020, 631/708
  nm in 2021-22) against the V8 slope and the held-out 550 nm misfit (D6).

**H5 (UHSAS drift)**
- U1. One diameter scale factor per flight above the G2-G1 boundary,
  fitted to the LAS below 0.4 um and the SMPS. Confirmed if a single
  number per flight, rising with date, removes both the tilt (dAE -0.31)
  and the amplitude drift and matches the NOAA and AMS volume; falsified
  if bins below the boundary drift too or the factor varies with size.

**H6 (flow against pressure)**
- A1. LARGE over NOAA UHSAS number against pressure on SEAC4RS. A leak
  predicts a fall with altitude at ~0.4-0.8 per ln P, the same for the
  UHSAS-based and LAS-based sums. `drivers/seac4rs_tri.py` plus pressure.
- A2. Closure against cabin-minus-static pressure and against static
  pressure (P-3B cabin pressure is archived). An inward leak follows the
  differential; an internal sheath imbalance follows static pressure.
  Third pass: also regress on ln P and ln T separately (D11). A leak
  follows pressure; a temperature error in a conversion follows T.

**H7 (humidity)**
- R1. ACTIVATE drier change at RF63 (2021-05-14, Nafion before, passive
  after): amplitude at fixed RH_Sc, gamma and altitude on either side. A
  step confirms that sizer dryness matters; none falsifies H7.
- R2. Amplitude against RH_Sc within altitude and loading strata, split by
  composition. Metastable water predicts a rise near the efflorescence RH
  for sulfate- and sea-salt-rich windows only.
- R3. Grow the PSD to RH_Sc with the retrieved kappa before Mie (ISARA
  issue #15) and refit. Confirmed if the RH and gamma dependence vanish.

**H8 and H9**
- M1. ACTIVATE number closure as the control for `number_closure.py`
  (published 0.96). The script stopped on the ACTIVATE CPC column name.
- M2. Locate the SMPS shortfall in size: CCN at its range of
  supersaturation (critical diameter 58-98 nm), and CPC minus NOAA
  N(>70 nm) against SMPS below 70 nm on SEAC4RS.
- O0 (third pass). Fraction of finite optical-sizer bins (and of LLOD
  flags in the raw files) against loading in the windows behind H9. If the
  low-loading windows have truncated PSDs, H9 is a coverage artifact.
  Bundles.
- O1. Regress measured on modeled scattering per channel with a per-flight
  intercept. H9 predicts +1 to 2 Mm-1 and a slope near 1.15; then check
  whether the curvature term (D6) shrinks with loading.

## 8. Test results (2026-12-08 night, Claude; in progress)

Scripts: `processing_logs/discrepancy_checks_20261208/sizer_tests/`. Read-only.
Outcomes are judged against the predictions written in Sect. 7.

| test | outcome | one line |
|---|---|---|
| B1 abs/BC vs F | inconclusive | P-3B MAC 27-55 m2/g and strongly altitude-dependent; 2014 SP2 files are empty placeholders |
| B4 (no rerun) neph vs SMPS vs F | inconclusive | controls -0.38 to -0.82 sit between the two hypotheses |
| A2 P vs T | inconclusive | ln P and ln T collinear within flights (r 0.94-1.00) |
| O0 bin truncation | falsified | all optical bins present at every loading |
| O1 offset / coarse | new driver (D12) | ACTIVATE amplitude set by sea salt, not a fine-mode sizer error |
| S1/S3 saturation | falsified (as dead time) | no within-flight dependence on count rate; KORUS deficit is flight-level |
| L0 LAS kink | confirmed | number conserved across 0.29-0.75 um (DISCOVER-AQ) |
| L1 remap vs kink | confirmed: remap does not fix it | dip and pile-up move with the remap |
| C1 APS | inconclusive | APS/UHSAS 2.4-3.0 in every P-3B deployment |
| U1 UHSAS drift | partly confirmed | per-flight diameter factor trends with date; ~-0.25 of the AE offset is not drift |
| C2 CCN with PILS kappa | confirmed (H1) | every 2013CA flight 0.58-0.69 |
| C5 PILS with remap | confirmed (H1) | 0.69 (upper bound) |
| S4 2013TX flow | not confirmed per flight | processing volume stable; but 15-20% above the other P-3B deployments |
| B3 HSRL-2 | confirmed: TX/2014 optics are ambient (labels wrong) | 2014 and 2013TX both exclude the STP slope (+1) |

**B1.** SEAC4RS -0.02 [-0.44, +0.57], KORUS-AQ +0.75 [+0.47, +1.27] (controls,
both STP). 2013CA +4.3 and 2013TX +3.1 between windows: PSAP absorption per
SP2 BC mass is 27-55 m2/g on the P-3B (typical 8-15) and varies with
altitude far beyond a basis effect. 2014 SP2 files hold 1-5 rows per flight.
SP2 bases from the headers: SEAC4RS, KORUS-AQ, 2013CA (OTHER_COMMENTS),
2013TX STP; 2014 ambient.

**B4 without reruns.** Within profiles, ln(neph/Mie(OPC)) - ln(SMPS/OPC),
i.e. nephelometer against the SMPS: SEAC4RS -0.82, KORUS-AQ -0.38;
2013TX -1.03 as archived, -0.03 with optics converted; 2014 -1.19 and -0.19.
The controls fall between. Also D11: on SEAC4RS the nephelometer falls off
against the SMPS as much as against the UHSAS, so D11 is not an OPC leak.

**O0, O1 and D12 (new).** Every optical bin is present at every loading, so
the fall of amplitude with loading (ACTIVATE 2021 1.42 -> 1.15, 2022 1.41
-> 1.18, 2014 1.75 -> 1.39) is not PSD truncation. On ACTIVATE 2021/22 the
amplitude is set by the coarse share at every loading (2021: 1.13-1.20 in
the lowest coarse tercile, 1.64-2.38 in the highest; 2022 1.19-1.22 and
1.88-2.41); ACTIVATE 2020 (total nephelometer) does not show it. The excess
(measured - Mie on the archived PSD) equals the scattering the PM1 impactor
should remove, computed from the LAS coarse bins: slope 0.95-1.27 at low and
high RH. The modeled impactor tail beyond the grid is <= 0.01 Mm-1. The
ACTIVATE header states that drying of the low-RH nephelometer was
suboptimal and scattering is reported up to 72% RH. In high-coarse windows
on 2022 the amplitude rises with RH_Sc (1.76 below 30%, 2.35 at 40-45%).
Interpretation: sea salt reaching the "submicron" nephelometer (wet and/or
not removed as modeled), not a fine-mode sizer count error.
Effective cut (`d12_effective_cut.py`): Mie on the full LAS (to 3.16 um)
times an impactor curve of varying D50 (aerodynamic, rho 1.77). The
coarse-share dependence vanishes near D50 = 3 um: 2021 lowC/midC/highC
1.16/1.33/1.89 at 1 um, 1.06/1.07/1.05 at 3 um; 2022 1.23/1.36/2.05 and
1.10/1.11/1.16. For sea salt the "submicron" nephelometer behaves like a
~PM3 measurement, and with that cut ACTIVATE 2021/22 close at 1.05-1.10.
ACTIVATE 2020 (total nephelometer) closes at 0.92, so the LAS sizes sea
salt adequately; the discrepancy is in what reaches the nephelometer.
Whether the cause is the impactor (flow, placement) or retained water
cannot be separated here (the excess persists below 30-35% RH).
Related, D6: the +5.8% 550 nm hold-out bias on ACTIVATE grows with coarse
share (+4.4% / +6.2% / +7.6% by tercile) and with the fitted slope, but
+4-5% remains at low coarse share, and 2013TX (UHSAS) has +5.5-6.6% with no
coarse dependence while SEAC4RS has +1.4%. The common part looks like a
550 nm channel calibration offset in the LARGE nephelometers flown in
2013TX and ACTIVATE; up to ~3 points on ACTIVATE come from sea salt. Low-coarse
fine-mode closure on ACTIVATE is 1.10-1.26. V8 consequence: in marine
windows the fit scales the fine PSD by 1.3-2.4 to absorb sea-salt
scattering, biasing IRI low and the PSD correction diagnostics there.

**S1/S3.** KORUS-AQ: at fixed scattering the amplitude falls with count
rate (partial slope -0.32 on ln count rate, +0.25 on ln Sc550); count rates
median 1200, p95 2700 s-1. Within flights the amplitude does not depend on
loading (+0.07 [0.00, +0.11]); between flights it is 1.23-1.47 in the haze
period (05-19 to 05-30, 06-08/09) with SMPS/LAS 1.26-1.45, against
0.74-1.10 and 1.03-1.17 early. Dead-time saturation is falsified; the KORUS
deficit is a flight-level LAS deficit in the haze period that the SMPS
confirms. (The published "LAS saturation" may be pulse-height, not count
rate.) Amplitude vs volume-median diameter within flights is flat in every
campaign (|slope| <= 0.35 except 2014 -0.54), so particle size is not the
driver either. Hypothesis for flight-level drifts generally: the RI remap is
applied at the prior-bound RRI (~1.516), so a real RI change between air
masses leaves a sizing error the amplitude absorbs (untested).

**L0/L1.** LAS-UHSAS number (cm-3), 0.29-0.41 um / 0.42-0.75 um / net, of
UHSAS 0.29-0.75 um: 2013CA +17.6 / -7.5 / +10.2 of 116; 2014 +1.8 / -1.6 /
+0.2 of 25. Number is conserved: mis-sizing (H4). After the remap the dip
and pile-up persist at 478-536 and 378-429 nm. SEAC4RS has no pile-up
(net -139 of 253), but its LARGE UHSAS reference is itself inflated above
~250 nm (H5); against NOAA (H5) the LAS loses volume (0.68) more than number
(~0.9), the same downward mis-sizing.

**C1.** APS/UHSAS at 0.6-0.9 um geometric (rho 1.77): 2013CA 2.41, 2014
3.01, 2013TX 2.58, SEAC4RS 0.30; density 1.5-2.0 moves it by 2x. 2013CA is
not distinct (lower than 2014, the opposite of an APS outside the lossy
branch).

**U1.** Diameter factor on SEAC4RS UHSAS bins above 0.255 um that nulls the
AE mismatch, per flight: 0.90 (08-06), 0.875 (08-08 to 08-19), 0.85-0.875
(08-21 to 08-27), 0.80-0.85 (08-30 to 09-04); r(date) = -0.78. Flight
spread of the amplitude falls from 23% to 16%. The early-to-late change
(volume x1.4) matches the UHSAS/AMS volume drift (x1.4-1.6, H5), but early
flights (UHSAS volume ~AMS) also need ~0.875: about -0.25 of the AE offset
is not UHSAS drift (nephelometer spectral calibration, RI dispersion or
shape).

**C2, C5 (H1).** PILS kappa 0.51 [0.38, 0.68] (an upper bound: PILS
undercounts organics). Sizer N(>Dcrit)/CCN per flight 0.58, 0.60, 0.62,
0.69, 0.65; slightly worse at larger Dcrit (0.68 -> 0.59), the opposite of a
small-particle threshold. The pipeline's remap raises UHSAS volume 1.14x
[1.13, 1.18] (2014, 2013TX 1.13), so the PILS closure is 0.69. With the
nephelometers (0.59, 0.54), CCN (0.62) and CPC (0.57), five references put
the 2013CA sizers at 0.54-0.69.

**S4.** 2013TX processing sample volume x F per flight 1.18-1.26 cm3 s-1,
uncorrelated with SMPS/UHSAS (-0.23) or amplitude (-0.10). The same UHSAS
model gives 1.00-1.14 in 2014 and 0.88-1.09 in 2013CA. If the true 2013TX
flow was like the others, the header's "flow calibration" correction would
make the UHSAS read ~1.15-1.2x low: part of its 1.4-1.6 deficit (not
provable from these data).

**B3 (HSRL-2, ambient by construction) vs in situ ambient-RH extinction
(LARGE `Ext532_total_amb`).** 2014, 25 flights, 77 coincident profiles
(+-30 min, 10 km; in situ > 15 Mm-1, HSRL relative uncertainty < 30%):
within-profile slope -0.41 [-0.78, +0.02]; layer estimator +0.05 [-0.52,
+0.69]. STP-labelled optics predict +1; both estimators exclude it and are
consistent with 0 (ambient). HSRL/in situ is 1.37-1.67 at every F: in situ
is ~0.70 of HSRL (cf. in situ AOT/AERONET 0.61 in 2013CA, Sawamura et al.
2017); if the in situ were STP, its ambient value would be ~0.45 of HSRL.
Robust to matching (5-20 km, 20-45 min) and selection (in situ > 15-25
Mm-1, HSRL uncertainty < 20-30%): within-profile slopes -0.75 to -0.34,
upper 95% limits -0.21 to +0.12.
- 2013TX (labelled STP like 2014), 125 profiles: within-profile +0.37
  [+0.07, +0.68], layer +0.28 [-0.06, +0.62]; non-dust (532 nm aerosol
  depolarization < 0.10) +0.32 / +0.25; other matching +0.29 to +0.37 /
  0.00 to +0.16. Excludes +1. HSRL/in situ 1.35.
- 2013CA control (labelled ambient): 70 profiles but F spans only
  0.80-1.00, so the slope is undetermined (-2.9 [-8.1, +1.9]); HSRL/in situ
  1.17. Amplitude check: under "optics ambient" 2014 (1.43) and 2013TX
  (1.35) sit within 15-20% of 2013CA; under "optics STP" their converted
  ratios would be ~2.2 and ~1.7.
- Against ambient RH, at the driest end (in situ f(RH) ~1): 2013CA 1.10
  (0.99 at 30-45%), 2014 1.18, 2013TX 1.50. The f(RH) extrapolation does
  not explain the in situ shortfall; on 2013CA the TSI agrees with HSRL in
  dry air (a third check of the 2013CA nephelometers after PI-Neph and
  CCN/PILS); on 2013TX the in situ is low against HSRL even dry (D13).
- Verdict: the TX/2014 optics archives are on the ambient basis like their
  sizers, despite "STP (0 C, 1013 mb)" in DATA_INFO and the shipped stdPT
  factor. Two deployments, robust to matching, selection and dust; the one
  assumption is no intrinsic HSRL-vs-in-situ drift with altitude (the
  same-aircraft control lacks pressure range to test it). Consistent with
  B4 (2013TX amplitude as archived equals its basis-free UHSAS number
  deficit), Sect. 2 tests 4 and 6, and the amplitude check above. The V8
  retrievals for TX/2014 are therefore internally consistent (all
  ambient), and V9 must NOT convert their optics.

## 9. Conclusions (2026-12-09)

What the amplitude (nephelometer over Mie on the archived, RI-remapped PSD)
is made of, campaign by campaign, after Sect. 6-8. "Sizer" = SMPS + optical
sizer as archived.

| file | V8 amplitude | dominant cause | evidence | confidence |
|---|---|---|---|---|
| DAQ 2013CA (UHSAS) | 1.73 | number loss common to SMPS, UHSAS and LAS (sizers at 0.54-0.69) | TSI, PI-Neph, CCN with PILS kappa, PILS mass, CPC; TSI vs HSRL ~1.0-1.1 in dry air | high |
| DAQ 2014 (UHSAS) | 1.70 | the same pattern, weaker per CCN (0.66-0.85); 550 nm channel bad on 3 flights | CCN, SMPS/CPC, SMPS = UHSAS = LAS; optics basis now ambient (B3) | moderate |
| DAQ 2013TX (UHSAS) | 1.49 | UHSAS-only number deficit 1.4-1.6; ~1.15-1.2 of it possibly an over-corrected flow | SMPS, CCN; processing sample volume 15-20% above other deployments | moderate |
| KORUS-AQ (LAS) | 1.23 | LAS deficit on haze-period flights (1.23-1.47; clean flights ~0.8-1.1), confirmed by the SMPS; not count-rate saturation | S1/S3 | moderate (mechanism open) |
| SEAC4RS (UHSAS) | 0.90 | UHSAS oversizing above its ~255 nm gain boundary, drifting with date; plus an AE offset (~-0.25) that is not drift | NOAA UHSAS, AMS, U1 | moderate-high |
| SEAC4RS (LAS) | 1.65 | LAS downward mis-sizing above ~0.3-0.4 um (number ~conserved, volume 0.68 of NOAA) | L0, NOAA, Moore et al. 2021 | high |
| ACTIVATE 2021/22 (LAS) | 1.33-1.40 | sea salt reaching the "submicron" nephelometer (D12): it behaves like a ~3 um aerodynamic cut, with which closure is 1.05-1.10 | O1 coarse stratification, effective-cut fit | high (impactor vs water open) |
| ACTIVATE 2020 (LAS, total) | 0.92 | near closure | - | - |

Cross-cutting:
- The nephelometers hold up wherever an independent check exists: PI-Neph
  (2013CA, 6%), HSRL-2 in dry air (2013CA 1.0-1.1), cavity ringdown
  (SEAC4RS 0.96-1.13). Exceptions: 2013TX in situ ~0.67 of HSRL even dry
  (D13, open), per-channel 550 nm problems (D6).
- No single sizer mechanism: a common-mode number loss (DAQ 2013CA, 2014),
  UHSAS-specific number (2013TX) and sizing drift (SEAC4RS), LAS mis-sizing
  at the Mie-resonance onset (all LAS) and a flight-level LAS deficit
  (KORUS-AQ). Dead-time saturation, PSD truncation, particle size and
  evaporation are ruled out as drivers.
- The closure falls with pressure everywhere (D11, -0.4 to -0.8 per ln F),
  common to all sizers against the nephelometer; cause open.
- Measurement basis: DISCOVER-AQ sizers are ambient (counting noise);
  DISCOVER-AQ optics are ambient too (2013CA labelled; 2013TX/2014 against
  their STP label, B3). Everything else is STP. So the V8 retrievals are
  internally consistent in every campaign; only the export metadata and the
  user-facing basis need fixing (V9).

Consequences for the products and for V9:
- The amplitude is not a single "OPC efficiency" number. Scaling the whole
  PSD (V8) is right for DAQ 2013CA/2014 (common-mode loss) and roughly right
  for 2013TX and KORUS-AQ (number deficits); it is the wrong shape for LAS
  mis-sizing (D3: particles moved, not lost) and for UHSAS oversizing (D4),
  and it is wrong in kind for ACTIVATE marine windows, where it absorbs
  sea-salt scattering into the fine mode (D12).
- D10 (sub-hinge extrapolation) matters most where the deficit is not
  common-mode: SEAC4RS and KORUS-AQ. A common-amplitude prior must allow
  ~1.7 (2013CA, 2014).
- V9 basis table: DISCOVER-AQ optics overridden to ambient for 2013TX/2014
  with this section as the reason; no conversion of any DISCOVER-AQ
  retrieval input; conversion of the STP campaigns to ambient as planned.

Open, in order of product impact:
1. D12: for ACTIVATE 2021/22, model the "submicron" nephelometer with an
   effective ~3 um aerodynamic cut (grid and penetration extended to the
   LAS top bin), or flag; the coarse-share flag already fires on 71-82%.
   A product decision (it changes what "submicron" means in those files).
2. D3/D4: the PSD correction shape for LAS mis-sizing and UHSAS drift
   (a diameter remap above the gain/resonance boundary instead of a
   counting-efficiency slope).
3. D11 and D13: altitude dependence of closure; in situ vs HSRL on 2013TX.
4. H1 cause (2013CA/2014 sizer branch) and the KORUS-AQ haze-period LAS
   deficit: not resolvable without plumbing records; treat as data facts.

## 10. Follow-up on the basis verdict and D12 (2026-12-09, after Reed's review)

**Header pattern (all LARGE files, `basis_survey`-style scan of DATA_INFO).**
Every core LARGE aerosol file in DISCOVER-AQ 2011, 2013CA, 2013TX and 2014
says ambient (sizers, CPC, PILS, 2014 SDSUMMARY, and the 2011/2013CA
SCAT/ABS/EXT/OPT files), except the 2013TX/2014 `LARGE-OPTICAL` files.
Those are a new combined format whose DATA_INFO sentence ("reported at
standard temperature and pressure (0 deg C, 1013 mb)") and stdPT column
match the SEAC4RS `LARGE-OPTICAL` header verbatim; every SEAC4RS LARGE
file is STP, and SEAC4RS (DC-8, Aug-Sep 2013) overlapped 2013TX (P-3B,
Sep 2013). Other STP products in DISCOVER-AQ: CCN (explicit STP columns
next to instrument-condition ones), SP2 (2013CA comment, 2013TX "at 1013
hPa and 273.15 K"; 2014 says ambient), PI-Neph (UMBC). So the STP label sits
exactly where the SEAC4RS optics template was adopted: strong
circumstantial evidence of a copied header, not proof.

**Can a nephelometer pressure drift rescue the STP label?** The HSRL slope
constrains basis and nephelometer drift jointly. Writing the nephelometer
as truth x F^b: the STP reading needs b = +0.63 (2013TX) and +1.41 (2014);
the ambient reading needs b = -0.37 and +0.41. Measured drift of a LARGE
TSI on SEAC4RS (`neph_drift_seac4rs.py`, all STP, F 0.27-0.88): TSI+PSAP
extinction / NOAA cavity ringdown 1.04-1.07 at every F, slope -0.09
[-0.20, -0.01] (windows), -0.08 [-0.28, +0.12] (profiles), -0.30 [-0.56,
+0.09] (legs). So a LARGE TSI drifts by <= ~0.1-0.3 per ln F: the STP
reading would need 2-5x more, the ambient reading is within ~1.5x of it.
(PI-Neph / TSI drifts +0.30 to +0.70 on SEAC4RS, so PI-Neph, not the TSI,
carries a pressure dependence there.) Different units and aircraft from
the P-3B, same model and processing group.

**D11 relocated.** On SEAC4RS the TSI is stable against the CRD while
nephelometer / Mie(UHSAS) falls at -0.43 per ln F: D11 is mostly in the
sizer-based scattering, which reads low aloft. Consistent with a leak of
particle-free (cabin) air into the sizer sampling whose inflow grows as the
outside pressure drops (Reed); untested.

**Remaining weakness and the decisive control.** 2013TX excludes +1 at
~2 sigma (upper limits +0.61 to +0.68), 2014 more strongly; the assumption
is that HSRL vs in situ has no intrinsic altitude trend. The decisive
control is a campaign with a known (STP) in situ basis, HSRL-2 coincidence
and pressure range: ACTIVATE (HSRL-2 on the King Air above the HU-25 by
design; LARGE ACTIVATE sizers verified STP by counting noise). The method
must return ~+1 there.

**D12: what can and cannot explain the ACTIVATE excess.**
- Water: taken up before the cut, it enlarges particles there and removes
  more, the opposite of the excess; present only in the nephelometer, it
  enhances particles that already passed and cannot track the amount the
  cut should remove (slope ~1, persisting below 30-35% RH). Water is a
  minor term at most.
- The device: the 2021/22 headers say "a 1um cyclone upstream of both"
  nephelometers, not an impactor (the pipeline models an impactor, gsd
  1.15). A shallow curve at D50 = 1 um does not remove the coarse
  dependence (`d12_cyclone.py`; high/low tercile ratio 1.65 at gsd 1.15,
  1.36 at gsd 2.5, and the low-coarse amplitude rises); it vanishes only
  near D50 ~3 um (0.99-1.05 for gsd 1.15-1.5). Cyclone cuts grow as flow
  falls, so a cyclone run well below its design flow, or a bypass, fits;
  impactor bounce does not apply. Not resolvable from the files.
- Also noted: ACTIVATE 2020 flights 08-25, 08-26 and 08-28 had a vacuum leak
  and sub-isokinetic sampling "emphasizing larger particles" (all LARGE
  aerosol data, per the headers).

## 11. Outcome (2026-12-09)

- Basis: Reed accepted the copied-header reading. Evidence collected in
  `MEASUREMENT_BASIS_DISCOVERAQ.md`; applied as a config override (source
  files untouched), commit fac0fe1.
- D12: effective cut D50 3.25 um aerodynamic for ACTIVATE 2021/22
  (`d12_cut_fine.py`: high/low coarse-tercile closure 0.97 and 1.03; 2021
  best 3.0-3.25, 2022 3.5-4.0; 5 um, i.e. no cut within the LAS range,
  over-corrects to 0.92/0.97). Config only; takes effect on the next rerun.
- D10: a zero-centred prior on the scale does not work (`d10_prior_test.py`:
  sigma 0.3 pulls every file to 1.2-1.24, including 2013CA and 2013TX whose
  number references say ~1.7 and ~1.5; chi2 0.08 -> 0.93 on 2013CA). Moving
  the hinge to 0.3 um or redistributing the LAS 0.29-0.75 um bins does not
  fix it either (`fix_tests.py`). Proposed instead: a prior centred on
  the SMPS overlap ratio times a reference-based common factor (P2 in
  `CAMPAIGN_INTAKE.md`).
- Conclusions, the correction table and the intake checks for future
  campaigns: `CAMPAIGN_INTAKE.md`.

## 12. Second round (2026-12-09)

- Nephelometer channels (`t550_pairs.py`, `t550_activate_cut.py`,
  `t550_tx_impact.py`): the 550 hold-out measures curvature only and
  cannot name a channel. Per-channel measured/Mie on the archived PSD,
  calibrated on same-sizer controls, does: 2013TX 550 nm ~5% low on every
  flight (450 and 700 agree); DAQ 2014 bad flights are the 700 nm channel
  (2.5-3.2x vs 1.5-1.8 at 450/550), not 550; ACTIVATE 2021/22 curvature was
  mostly the unmodelled sea salt and after the effective cut is 2-3 points
  beyond the controls with no identifiable channel. D6 entries above that
  say "550 nm" for 2014 are superseded.
- D10/K3: the two-step correction (OPC normalized to the SMPS at 0.14-0.20
  um, common factor C from number references, ln-scale prior sigma 0.25)
  tested in `d10_p2_test.py`. Results and the full correction tracker:
  `CAMPAIGN_INTAKE.md` Sect. 2.
- ACTIVATE 2021/22 variant renamed PM3 (cecd6b1).

## 13. Is the ACTIVATE 2021/22 cut evidence a nephelometer artefact? (2026-12-09)

Reed's question: the curvature is still off after the 3.25 um cut, so could
the "submicron" label be right and the nephelometer spectra distorted?
Test `act_cut_evidence.py` (900 windows per year): coarse metric from the
LAS alone, s_c = Mie550 of LAS bins with D > 1 um / Mie550 of the whole LAS
(no nephelometer in it, so no circularity), common bin edges, and ACTIVATE
2020 (total nephelometer, same aircraft, region and LAS, no cyclone) as the
control. Cells: measured/Mie at 550 / AE(450-700) measured minus Mie /
curvature, by s_c bin 0-0.05, 0.05-0.15, 0.15-0.3, > 0.3.

- Modelled with a 1 um cut, all three years show the same signature,
  2020 included: 550 ratio 1.13 -> 2.17 (2020), 1.17 -> 2.17 (2021), 1.19
  -> 2.52 (2022); AE residual -0.10 -> -1.15 in every year. Excess vs the
  scattering a 1 um cut should remove, within flights: slope 1.31 / 0.66 /
  1.02, r 0.61 / 0.63 / 0.77.
- Modelled with no cut, all three are flat: 2020 1.03/0.99/1.04/1.00,
  2021 1.06/1.03/1.00/0.90, 2022 1.06/1.07/1.06/1.00; AE residual
  +0.12 to +0.23 everywhere. With 3.25 um: 2021 1.07-0.98, 2022 1.07-1.11.
- Same with the nephelometer below 30% RH (2021/22 none: 0.98-1.17,
  3.25 um: 0.99-1.35 in the sparse top bin; 1 um: 1.11 -> 2.65).
- So the 2021/22 "submicron" data respond to the LAS coarse mode exactly
  like the 2020 total nephelometer, in amplitude (up to 2.5x) and in
  spectral slope (dAE 1.1). A nephelometer channel or spectral error of a
  few percent cannot produce either, and an instrument fault cannot know
  how much supermicron aerosol the LAS sees in each window.
- The curvature residual is a separate, small effect: -3.1 to -5.1% in
  2021/22 with any cut model (none or 3.25 um), about 0 in 2020 (-0.1 to
  -2.2%), growing mildly with s_c. A 2021/22-specific nephelometer
  difference of a few percent, independent of the cut choice.
- Hypothesis for why the best effective cut is 3-4 um rather than none
  (2021 top bin 0.90 with no cut): if LARGE applied the submicron
  truncation correction (Anderson and Ogren 1998) to a sample that held
  supermicron sea salt, the coarse part is under-corrected by ~12%
  (C_total/C_sub at AE ~0.5 is 1.127/1.122/1.125 at 450/550/700), nearly
  flat in wavelength, which reads like a partial cut. Untested; it would not
  explain the curvature (-0.4% at most).
- Note: the pipeline's D50 = 1.0 um came from Schlosser et al. (2025),
  which presumably took it from the header.

## 14. K9: sizer number vs CCN with altitude; how far CCN reaches (2026-12-09)

`k9_ccn_height.py`. Sizer = the pipeline's stitched PSD (archived, nominal
diameters); CCN at 1 Hz on the sizers' basis (DAQ: STP x F), seconds within
15 s of an SS jump > 0.05 dropped, predicted N(>Dcrit(SS_t)) summed over
the same seconds; V8 qc==0 windows. Sign: a positive slope of ln(sizer/CCN)
on ln F means the sizers read low aloft, which is what a leak of
particle-free air would do; D11 is a negative slope of the V8 amplitude.
CCN PIs: SEAC4RS Nenes (Georgia Tech), KORUS-AQ Yum (Yonsei, fixed 0.6%),
DAQ and ACTIVATE LARGE.

| file | F p5-p95 | D11 in these windows (amplitude, windows / profiles) | sizer/CCN, kappa 0.3 (windows / profiles) | sizer/CCN, V8 kappa | reading |
|---|---|---|---|---|---|
| DAQ 2013TX | 0.67-0.90 | -0.56 / -0.36 | +0.75 / +0.61 | +0.49 / +0.40 | sizers lose number aloft, matching D11 |
| SEAC4RS UHSAS | 0.53-0.87 | -0.43 / -0.26 | -0.22 / -1.21 | +0.20 / -0.47 | no number loss at CCN sizes |
| SEAC4RS LAS | 0.55-0.88 | -0.45 / -0.30 | +0.05 / -0.73 | +0.62 / -0.07 | no clear loss |
| KORUS-AQ | 0.69-0.92 | +0.18 / +0.04 | +1.07 / +0.88 | +1.26 / +1.12 | small-particle (SMPS-range) loss aloft that scattering does not see |
| DAQ 2014 | 0.54-0.77 | +0.01 / +0.13 | +0.25 / +0.12 | -0.41 / -0.62 | no D11 here; sign set by kappa |
| DAQ 2013CA, ACTIVATE | 0.74-0.98 | - | - | - | pressure range too small; ACTIVATE amplitude also carries sea salt |

- D11 has no single cause. On 2013TX it behaves like a size-independent
  number loss aloft (leak or flow), on SEAC4RS it is not a number loss at
  50-200 nm (so: size-dependent, at optical sizes only, or not number at
  all). A general C(F) is not justified; the per-window scale absorbs both.
- Kappa trend is the main confounder: the V8 f(RH) kappa changes the
  slopes by up to +-0.6. That kappa is low in five files (medians 0.04-0.09:
  ACTIVATE, 2014, SEAC4RS; LARGE fRH 1.12-1.36, ACTIVATE dry nephelometer
  at RH 38-43%), so it is a subsaturated, partly-wet-referenced kappa, not a
  CCN kappa.

Where the CCN test reaches (kappa 0.3): Dcrit 50-95 nm; number-median
diameter of the counted particles 117-166 nm; 64-87% of them below 0.2 um;
scattering-median diameter at 550 nm 295-389 nm. So CCN tests the SMPS
range and the bottom of the OPC range, a factor 2-3 in size below the
optical region. Error budget of a CCN-based sizer factor: kappa (d ln
ratio / d ln kappa -0.11 to -0.41; 2013CA 0.50 / 0.61 / 0.71 at kappa
0.15 / 0.3 / 0.6, i.e. +-18% for a factor 2 in kappa), SS +-0.04 (2-10%),
CCN counting +-10%; plus the transfer to optical sizes, which is only as
good as the assumption that the loss is size-independent. On 2013CA that
assumption is checked (CCN 0.61 at ~150 nm, PILS volume 0.69 at
~0.3-0.5 um, TSI 0.59 and PI-Neph 0.54 at optical sizes); where a sizer
has a size-dependent error (2013TX, SEAC4RS UHSAS) CCN says little about
the optical region. SMPS N / CPC is dominated by < 100 nm and is low in
most campaigns (0.52-0.71) whatever the optics say, so it is not a usable
reference for C.

## 15. ACTIVATE 2021/22: wrong cut, or LAS undercount at 0.5-1.0 um? (2026-12-14)

Reed's question: the excess tracks sea salt, but sea salt also has
0.5-1.0 um particles and OPCs are weak there (D3). Could the 1 um cut be
right and the LAS be missing submicron salt? Test `cut_vs_opc.py`
(`processing_logs/cut_vs_opc_20261214/`, V8 bundles, up to 3000 windows per
year, s_c as in Sect. 13). There is no APS or other aerodynamic sizer on
the HU-25 (cabin: SMPS and LAS; wing: CAS, CDP, FCDP, 2DS, all optical at
ambient RH), so the question cannot be put to an APS.

- Size of the undercount needed. With a 1 um cut (0.75 um geometric at
  rho 1.77), the LAS bins 0.5-1.0 um that pass it need a factor f = 2.0 /
  2.6 / 3.9 / 4.7 (2021) and 2.1 / 2.7 / 4.0 / 5.3 (2022) by s_c bin to
  close 550 nm; p10-p90 in the top bin 3.6-6.6 and 4.0-8.0. Same below
  30% nephelometer RH (5.0, 4.8). The factor is 2 even where the LAS sees
  almost no coarse mode.
- Control year. 2020 (total nephelometer, no cyclone, same LAS model and
  processing) needs f = 1.2 / 1.0 / 1.3 / 1.0 with no cut (top bin p10-p90
  0.3-1.9). Applying the 2021/22 f to the 2020 LAS over-predicts the total
  nephelometer: measured/Mie 0.86 / 0.81 / 0.69 / 0.54.
- LAS consistency. The LAS reports more, not fewer, 0.5-1.0 um particles in
  2021/22 than in 2020: number per number above 1.13 um 18.7 / 7.0 / 3.6 /
  2.4 (2020), 28.9 / 10.3 / 4.8 / 3.0 (2021), 33.0 / 12.4 / 5.2 / 3.4
  (2022); medians 1.5-1.9 cm-3 (2020) vs 1.9-3.0 cm-3.
- Where the missing scattering sits. In the top s_c bin the scattering a
  1 um cut removes is placed by the LAS at 0.75-1.13 um (28-33% of the
  excess), 1.13-1.78 um (19-25%) and 1.78-3.6 um (42-56%). D50 scan, top
  bin, measured/Mie 2021 / 2022: 2.10 / 2.51 (1.0), 1.69 / 1.93 (1.25),
  1.51 / 1.71 (1.5), 1.36 / 1.52 (2.0), 1.17 / 1.32 (2.5), 1.01 / 1.13
  (3.25), 0.92 / 1.03 (none). A sizing error of tens of percent around
  the cut (D50 1.25-1.5) leaves most of it. A particle below 0.75 um
  cannot have the scattering cross-section of a 2 um sphere, so mis-sizing
  alone does not move this scattering under the cut.
- Spectral slope, the weak part. Measured AE(450-700) stays positive (top
  bin median +0.76 / +0.67), and single spheres below a sharp 1 um cut can
  go negative (-0.08 at rho 2.2, -0.78 at 1.77), so the nephelometer alone
  does not exclude a 1 um cut. The boosted model leaves an AE residual that
  trends with s_c (+0.11 -> -0.26 in 2021, +0.16 -> -0.13 in 2022); the
  no-cut model leaves a flat one (+0.17 -> +0.20, +0.21 -> +0.22). That
  favours the cut reading by 0.3-0.4 in AE, on Mie spheres with the
  retrieved index.
- What this does and does not show. The undercount reading needs the LAS to
  miss ~80% of the 0.5-1.0 um particles in 2021/22 and none in 2020, with
  the hidden scattering equal to what the LAS shows above the cut in every
  s_c bin of both years. The remaining escape: the 2020 "total"
  nephelometer also lost its supermicron particles (line losses) and the
  LAS undercounts in all three years. Only an independent count at
  0.5-1.0 um dry can close that; the wing probes (CAS at ~1-2 um ambient in
  cloud-free boundary-layer legs) are the one candidate in the archive.
  Not done.
