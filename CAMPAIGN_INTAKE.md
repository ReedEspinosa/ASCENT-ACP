# Campaign intake: conclusions, corrections and checks for new campaigns

Written 2026-12-09 (Reed + Claude) at the end of the instrument-discrepancy
work on V8 (SEAC4RS, KORUS-AQ, DISCOVER-AQ 2013CA/2013TX/2014, ACTIVATE
2020-22). Purpose: (1) record what we concluded, (2) list the corrections
we adopted, propose or rejected, and (3) define the checks every new
campaign gets before its retrievals are trusted, with the action each
result triggers.

Detail and history: `INSTRUMENT_DISCREPANCIES.md` (register D1-D13,
drivers H1-H9, test results Sect. 8-10); basis decision:
`MEASUREMENT_BASIS_DISCOVERAQ.md`; V8 design: `V8_CHANGES_SPEC.md`; V9
plan: `V9_AMBIENT_BASIS_PLAN.md`. Scripts referenced below are in
`processing_logs/discrepancy_checks_20261208/` (untracked, campaign keys
hard-wired in `sizer_tests/common.py`); see Sect. 6.

Terms: *amplitude* = nephelometer scattering / Mie on the archived,
RI-remapped PSD at the window's CRI (V8 `psd_correction_amplitude`).
F = (P/1013.25 hPa)(273.15 K/T), static P and T. Numbers are medians
[10th, 90th percentile] over retrieved windows unless stated.

## 1. Conclusions

### 1.1 Per file

| file | amplitude | dominant cause | evidence | confidence |
|---|---|---|---|---|
| DAQ 2013CA (UHSAS) | 1.73 | number loss common to SMPS, UHSAS and LAS (sizers at 0.54-0.69 of truth) | TSI, PI-Neph, CCN with PILS kappa, PILS mass, CPC; TSI ~ HSRL-2 in dry air | high |
| DAQ 2014 (UHSAS) | 1.70 | same pattern, weaker (CCN 0.66-0.85); 700 nm channel erratic on 07-31, 08-06, 08-07 (Sect. 2.2) | CCN, SMPS/CPC; SMPS = UHSAS = LAS | moderate |
| DAQ 2013TX (UHSAS) | 1.49 | UHSAS-only number deficit 1.4-1.6, of which ~1.15-1.2 may be an over-corrected flow | SMPS overlap, CCN, processing sample volume 15-20% above other P-3B years | moderate |
| KORUS-AQ (LAS) | 1.23 | LAS deficit on haze-period flights (1.23-1.47; clean flights ~0.8-1.1), confirmed by the SMPS; not dead-time saturation | SMPS overlap, count-rate test | moderate (mechanism open) |
| SEAC4RS (UHSAS) | 0.90 | UHSAS oversizing above its ~255 nm gain boundary, drifting with date (diameter factor 0.90 to 0.80-0.85); ~-0.25 of the AE offset is not drift | NOAA UHSAS, AMS, per-flight diameter fit | moderate-high |
| SEAC4RS (LAS) | 1.65 | LAS downward mis-sizing above ~0.3-0.4 um (Mie-resonance onset of its calibration curve); number conserved | number conservation, NOAA UHSAS, Moore et al. (2021) | high |
| ACTIVATE 2021/22 (LAS) | 1.33-1.40 | sea salt reaching the "submicron" nephelometers: the header's 1 um cyclone behaves like a ~3-3.5 um aerodynamic cut | amplitude by coarse share; effective-cut fit | high (cause of the cut shift open) |
| ACTIVATE 2020 (LAS, total) | 0.92 | near closure | - | - |

### 1.2 Cross-cutting

1. **The nephelometers hold up wherever an independent check exists:**
   PI-Neph on 2013CA (6%), HSRL-2 in dry air on 2013CA (1.0-1.1), cavity
   ringdown on SEAC4RS (TSI + PSAP / CRD 1.04-1.07, no pressure trend).
   Exceptions: single channels (2013TX 550 nm ~5% low throughout; 2014
   700 nm erratic on several flights; Sect. 2.2), and 2013TX in situ
   extinction ~0.67 of HSRL-2 even in dry air (open).
2. **The sizers are where most discrepancies live, with no single
   mechanism:** common-mode number loss upstream of all sizers (DAQ 2013CA,
   2014), sizer-specific number deficits (2013TX UHSAS, KORUS-AQ LAS),
   sizing errors (SEAC4RS UHSAS drift above the gain boundary; all LAS at
   the Mie-resonance onset). Ruled out as drivers: dead-time saturation,
   PSD truncation, particle size, evaporation, water uptake.
3. **The nephelometer cut is not what the header says** (ACTIVATE 2021/22)
   and can only be found from the data (closure vs coarse share).
4. **Closure falls with pressure in every campaign** (-0.4 to -0.8 per
   ln F, D11). On SEAC4RS the TSI is flat against cavity ringdown, so it is
   in the sizer-based scattering, common to SMPS and OPCs. A leak of
   particle-free (cabin) air whose inflow grows aloft fits (Reed);
   untested. The per-window V8 scale absorbs it, so the products are
   unaffected; the archived PSDs read low aloft.
5. **Measurement basis:** labels are right except the DISCOVER-AQ
   2013TX/2014 LARGE optics (STP label copied from the SEAC4RS template;
   the data are ambient). V8 retrievals are internally consistent in every
   campaign.
6. **What the optics cannot tell us:** the PSD factor below the 0.2 um
   slope hinge (D10). A zero-centred prior pulls every file toward 1,
   including 2013CA where five references put it at ~1.7 (Sect. 2.1).
   It must come from a number reference (SMPS overlap, CPC, CCN,
   composition), not from shrinkage.
7. **Methodological:** between-window slopes on F are confounded by
   vertical gradients; use within-profile or level-leg estimates with
   flight fixed effects, and always run a new test on a control campaign
   whose answer is known before believing it on the target (Sect. 5).

## 2. Corrections: tracker

Updated 2026-12-09 (second round). Status: **done** (in code/config),
**proposed** (tested on real windows, needs Reed's go), **none** (V8
handles it or the impact is inside the uncertainty), **open** (cause not
known), **rejected** (tested, does not work). Order of work: K1-K3, then
V9 (K8) and one full rerun, then the intake script (Sect. 6).

| id | issue (register) | files | correction path | status | next step |
|---|---|---|---|---|---|
| K0 | TX/2014 optics labelled STP | DAQ 2013TX, 2014 | config `basis_overrides` -> ambient; header basis and reason exported | done (fac0fe1) | - |
| K1 | nephelometer cut not as labelled (D12) | ACTIVATE 2021/22 | effective D50 3.25 um aero, PSD to the LAS top, variant renamed PM3, note in the root comment | done in config (39721a6, cecd6b1) | verify at rerun: closure flat across coarse terciles |
| K2 | single-channel nephelometer faults (D6) | DAQ 2014 (700 nm) | per-flight channel QC: drop the erratic channel on the flagged flights | proposed | implement with K3 |
| K3 | PSD factor allocation (D1, D2, D10) | all | two-step PSD correction P2 (below) | proposed | implement after K2 (2014 is ill-posed until then) |
| K4 | constant 550 nm offset (D6) | DAQ 2013TX (-5%) | no value change (no independent reference); add to the kappa uncertainty note | proposed | Reed: accept |
| K5 | residual spectral curvature after K1 | ACTIVATE 2021/22 | none (2-3 points beyond controls, channel not identifiable) | none | re-measure after rerun |
| K6 | LAS mis-sizing 0.29-0.75 um (D3) | all LAS | none in the retrieval; PSD-shape caveat attribute on the exported PSD | proposed (attribute only) | with K8 |
| K7 | UHSAS gain-stage drift (D4) | SEAC4RS | none (slope handles scattering; UHSAS and LAS products agree to 0.1-0.3%) | none | - |
| K8 | ambient basis everywhere + DACOM CO | all | `V9_AMBIENT_BASIS_PLAN.md` | planned | after K2-K3 |
| K9 | closure falls with pressure (D11) | all | none: tested (`k9_ccn_height.py`); 2013TX sizers lose number aloft like D11 (sizer/CCN +0.5 to +0.75), SEAC4RS do not (D11 there is not a number loss at CCN sizes); no general C(F) | none | per-window scale absorbs it |
| K10 | in situ ext 0.67 of HSRL-2 when dry (D13) | DAQ 2013TX | none; K4 explains ~5 points of it | open | - |
| K11 | UHSAS/LAS pressure dependence (D5), gamma vs kappa enhancement (D7) | SEAC4RS, 2014; 2013CA | none; documented | none | - |
| K12 | ACTIVATE 2020 vacuum-leak flights | 2020-08-25/26/28 | none needed (no V8 windows) | none | - |
| - | zero-centred prior on the scale; hinge at 0.3 um; LAS bin redistribution; cyclone-shaped 1 um curve | - | - | rejected | see below |

### 2.1 K3: the two-step PSD correction (P2)

V8 multiplies every bin by one scale and the optical bins above 0.2 um by
a power law. The optics see mostly 0.25-0.6 um, so the factor on the SMPS
range and the OPC at the hinge is an extrapolation (D10), and the SMPS
bins always get the OPC's factor even when only the OPC is wrong. P2 splits
the factor by what each piece of data can tell:

1. **OPC relative to SMPS, measured.** Multiply the OPC bins by R, the
   flight-median SMPS/OPC number ratio at 0.14-0.20 um. This band lies
   below both sizing problems (LAS above ~0.3 um, UHSAS above ~0.255 um),
   so R reflects number, not sizing. Where there is no overlap (ACTIVATE:
   SMPS ends at 0.094 um), use continuity across the stitch (0.91-0.95
   there) or R = 1.
2. **Common to all sizers, from number references.** Multiply all bins by
   C, the campaign factor implied by references outside the sizers:
   AMS or PILS volume with the pipeline's remap (volume-weighted, ~0.3-0.5
   um, closest to the optical sizes) and sizer N(>Dcrit)/CCN with
   composition kappa (50-200 nm; +-18% per factor 2 in kappa). SMPS N/CPC
   is not used (dominated by < 100 nm and low in most campaigns). C = 1
   unless these agree on a loss; each reference is uncertain by ~20%, which
   is why C enters as a prior (sigma 0.25), not a fixed factor. The
   nephelometers are not used for C (that would be circular). Which
   instruments share plumbing with the sizers is not documented; the
   references are "outside" only in the sense that they disagree with
   the sizers.
3. **Fit as V8**, with the ln-scale prior sigma tightened from 2.0 to 0.25
   (centred on C after step 2). Scale and slope still fit per window; the
   prior only stops the optics from moving the sub-hinge level far from
   what the counters say.

Exported: `psd_correction_scale` relative to the archived PSD (C x scale on
SMPS bins), plus new `psd_overlap_ratio` (R) and `psd_common_factor` (C).
Code: R per flight from the merged data before the retrieval stage; C
and its evidence in the config (like `basis_overrides`); fit_state
unchanged except the prior width.

Test (`sizer_tests/d10_p2_test.py`, 80 windows per file, sigma 0.25):

| file | issue it handles | R, C | factor on SMPS bins V8 -> P2 | OPC at hinge V8 -> P2 | reference says | chi2 V8 -> P2 | product change |
|---|---|---|---|---|---|---|---|
| DAQ 2013TX | UHSAS-only number deficit | 1.55, 1 | 1.63 -> 1.03 | 1.63 -> 1.58 | SMPS ~1, UHSAS ~1.5 | 0.80 -> 0.91 | <= 0.4%, IRI +2% |
| KORUS-AQ | LAS-only deficit (haze flights) | 1.26, 1 | 1.86 -> 1.10 | 1.86 -> 1.38 | SMPS ~1, LAS ~1.3 | 0.04 -> 0.58 | sca -3 to -4%, IRI -4%, kappa +0.006 |
| DAQ 2013CA | common loss (dilution) of all sizers | 0.86, 1.6 | 1.74 -> 1.75 | 1.74 -> 1.48 | all ~1.6 | 0.08 -> 0.41 | <= 1%, abs450 -3% |
| SEAC4RS UHSAS | oversizing above 0.255 um | 1.04, 1 | 1.86 -> 1.17 | 1.86 -> 1.20 | ~1.0 (NOAA UHSAS) | 0.16 -> 1.65 | sca -1.5 to -2%, abs450 -6%, IRI +6% |
| SEAC4RS LAS | mis-sizing above 0.3 um | 0.92, 1 | 1.42 -> 1.16 | 1.42 -> 1.07 | ~0.9-1.0 | 0.11 -> 0.77 | sca -1 to -2%, abs450 -5% |
| DAQ 2014 | weaker common loss + bad 700 nm flights | 0.93, 1.35 | 0.97 [0.19, 3.8] -> 1.23 [0.70, 2.0] | similar | ~1.3 | 2.83 -> 6.89 | ill-posed until K2 |

Reading: P2 puts the factor where the counters say it belongs on 2013TX,
KORUS-AQ and 2013CA at small chi2 cost; on SEAC4RS the optics resist (the
power law cannot mimic oversizing or mis-sizing without the scale), so the
level lands at 1.07-1.20 instead of ~1.0 with chi2 up to 1.65 (2 dof).
Sigma 0.5 goes about halfway. Scattering products move by <= 4%;
absorption-derived ones (abs450, IRI) by up to 6%, which is the D10
error V8 carries today. The judgment call is C: it is reference-based and
documented, but a number we set per campaign (2013CA: CCN 0.61, PILS volume
0.69 -> C ~1.5-1.6; 2014: CCN 0.89 at kappa 0.3 [0.70 at 0.15], so C ~1.1-1.4,
weakly determined).

### 2.2 Nephelometer channels: which one is wrong (K2, K4, K5)

The 550 nm hold-out measures one number, the spectral curvature; it cannot
say whether 550 is low or 450 or 700 is high (550 low by 5% = 450 high by
~9% = 700 high by ~11%). Localizing a channel needs a second assumption.
`sizer_tests/t550_pairs.py` uses measured / Mie on the archived PSD per
channel: a smooth sizer-shape error tilts the three ratios together, a
channel fault moves one. The same-sizer controls calibrate the method:
2013CA (P-3B UHSAS) 1.755 / 1.720 / 1.726 and SEAC4RS 1.661 / 1.668 /
1.724 at 450 / 550 / 700 nm (550 sits 1.3% below the chord in every
control: the model's own curvature bias).

- **DAQ 2013TX: 550 nm low.** 1.589 / 1.482 / 1.567; 450 and 700 agree
  with each other (ratio 0.94-1.06 on every flight) and 550 sits 5.5-7.2%
  below on every flight (net ~5% beyond the controls), constant in time:
  a calibration offset of the 550 channel. The alternative (450 and 700
  both high by the same amount) needs two equal faults. Impact if
  corrected (`t550_tx_impact.py`, 550 x 1.05): scattering products < 1%,
  IRI -2%, amplitude +2%, chi2 0.99 -> 0.27, and kappa -0.021 (0.175 ->
  0.155) if only the dry nephelometer's 550 is off (the humidified one
  is archived only as gamma550, so this cannot be checked). No
  independent reference, so no value change (K4); the kappa sensitivity
  goes into the uncertainty note.
- **DAQ 2014: the 700 nm channel, not 550.** On 07-31, 08-06 and 08-07
  measured/Mie is 2.85, 3.18 and 2.46 at 700 nm against 1.46-1.78 at 450
  and 550; 07-23, 07-28 and 08-08 are milder (2.0-2.1); 07-20 is low
  (1.42). 450 and 550 agree on every flight. Not a coarse mode (the 700
  excess is ~5x the 550 excess; a coarse mode adds about equally) and not
  a zero offset (the excess grows with loading). K2 rule: per flight,
  each channel's measured/Mie relative to its campaign median; drop a
  channel on a flight when it departs by > 15% while the other two stay
  within 5%.
- **ACTIVATE 2021/22: mostly sea salt, small remainder.** With the 1 um
  model, 550 looked low (curvature from a missing coarse mode: an
  unmodelled flat component makes ln(ratio) convex in ln(wavelength)).
  With the K1 cut (`t550_activate_cut.py`) the curvature is -3.1 to -4.3%
  in every coarse tercile (2-3 points beyond the controls) and the pattern
  is 1.11 / 1.05 / 1.03 (2021) and 1.19 / 1.12 / 1.10 (2022): now 550 and
  700 agree and 450 is high, so the channel is not identifiable. Inside the
  8% per-channel sigma; none (K5).
- ACTIVATE 2020 (total) has no anomaly (0.986 / 0.921 / 0.858, smooth).

## 3. Intake checks for a new campaign

Run in tiers; each tier needs only the outputs of the stages before it.
"Flag" thresholds are provisional, set from the six campaigns above.
Every check names the correction it can trigger (Sect. 4).

### Tier 0: headers and files (before merging)

| id | question | method | flag | action |
|---|---|---|---|---|
| H0 | What basis does each file family claim? | tabulate DATA_INFO (all lines), OTHER_COMMENTS, units and standard-name tokens per family and deployment (`basis_survey.py`) | a family whose basis differs from the rest of the same PI group; header text identical to another campaign's | run B1-B3 before accepting the label |
| H1 | What do the headers say about inlets and treatment? | keyword scan: impactor, cyclone, cut, PM1, isokinetic, CVI, drier, nafion, humidifier, RH limit, leak, flow calibration, dilution | any cut device, drying caveat, leak or flagged flight | set the cut model; list flagged flights; note drying limits (e.g. ACTIVATE "reported when RH < 72%") |
| H2 | Are units and labels what they claim? | spot checks: altitude in ft or m, temperatures K vs C (PI-Neph TEMP is K despite "deg C"), FCDP #/m3, multi-line DATA_INFO | mismatch | config scale factors; parser fix |
| H3 | Are files real or placeholders? | rows per file vs flight duration | < 1% coverage (2014 SP2: 1-5 rows) | exclude from tests |

### Tier 1: merged 1 Hz data (before retrieval)

| id | question | method | flag | action |
|---|---|---|---|---|
| B1 | Sizer basis | counting noise: in sparse OPC bins, mean/variance = processing sample volume per second; regress ln V_eff on ln F (`drivers/poisson_veff.py`) | slope ~0 means STP; ~-1 (V_eff x F flat) means ambient; disagreement with H0 | basis override with this as reason |
| N1 | Sizer overlap | SMPS/OPC at 0.14-0.20 and 0.20-0.26 um; UHSAS/LAS by band to 0.75 um; per flight (`opc_smps.py`) | outside 0.8-1.25 | identifies a sizer-specific deficit; feeds R of K3 |
| N2 | LAS resonance step | LAS - UHSAS number in 0.29-0.41 and 0.42-0.75 um; net over 0.29-0.75 (`l0_l1_las_kink.py`); step between adjacent bins near 400-450 nm | pile-up below and dip above with net ~0 | mis-sizing (N-LAS): shape caveat, no number correction |
| N3 | Common-mode number loss | independent references against the sizers: SMPS N / CPC (>10 nm); sizer N(>Dcrit) / CCN with composition kappa, CCN STP column converted with F (`c2_ccn_pils_kappa.py`); AMS or PILS volume / sizer volume after the RI remap (`mass_closure_daq.py`) | all references < 0.75 | common factor C for K3; investigate plumbing (H1) |
| N4 | Sizer drift with date | per-flight amplitude proxy (nephelometer / Mie on the archived PSD at a fixed CRI) and per-flight OPC diameter factor above the gain boundary that nulls the AE mismatch (`u1_uhsas_scale.py`) | between-flight spread > 20% or abs(r(date)) > 0.6 | note; check against a second sizer or composition before any correction |
| N5 | Saturation / loading | amplitude vs count rate at fixed scattering, within flights (`s1_s3_saturation.py`) | within-flight slope beyond +-0.15 | count-rate correction would be justified (none needed so far) |
| O1 | Second optical reference | if on board: TSI + PSAP extinction / cavity ringdown; PI-Neph / TSI; slopes vs ln F within profiles (`neph_drift_seac4rs.py`) | ratio outside 0.9-1.1, or abs(slope) > 0.3 | nephelometer calibration or drift note; PI-Neph shows +0.3 to +0.7 on SEAC4RS |

### Tier 2: after a first retrieval (V8 state)

| id | question | method | flag | action |
|---|---|---|---|---|
| A1 | Amplitude level and spread | campaign and per-flight median of `psd_correction_amplitude` | outside 0.85-1.2, or flight spread > 20% | decompose with N1-N4 before accepting |
| A2 | Cut mismatch | amplitude by tercile of `coarse_scattering_fraction`; for submicron channels fit the effective cut D50 (`d12_effective_cut.py`, `d12_cut_fine.py`); for total channels compare with the inlet cut | high/low tercile ratio > 1.15 | set `impactor_d50_aero_um` to the effective cut with `impactor_note`, rename the variant (K1) |
| A3 | Pressure dependence | ln(amplitude) on ln F within profiles and level legs, flight fixed effects (`closure_leg.py`, `a2_d11_PT.py`) | outside -0.4 to -0.8 (the range seen everywhere), or a basis-sized slope (+-1) | basis re-check (B2); otherwise document (D11) |
| A4 | Channel calibration | 550 nm hold-out (`curvature_err_550`) for the curvature; measured/Mie on the archived PSD per channel and flight (`t550_pairs.py`) to localize, calibrated on a same-sizer control | one channel departing from its campaign median by > 15% on a flight (others < 5%); a constant curvature > 3 points beyond the controls | K2 on those flights; constant offset: note and kappa-uncertainty check (K4) |
| A5 | Sub-hinge factor | `psd_correction_scale` vs R (N1) and C (N3) | ratio outside 0.8-1.25 | K3 inputs (R, C) |
| A6 | Shape degeneracy | share of windows with slope or prior-limited flags; correlation of scale and slope | > 30% flagged | review the sizer (N2, N4) |
| A7 | Two-sizer agreement | if two optical sizers: products from each fit state (T5) | products differ > 3%, IRI > 10% | identify the bad sizer with N1-N4 |

### Tier 3: external references (where available)

| id | question | method | flag | action |
|---|---|---|---|---|
| B2 | Optics basis vs remote sensing | HSRL-2 (or other ambient extinction) / in situ ambient-RH extinction, within coincident profiles, slope on ln F (`b3_hsrl_v2.py`); run the same code on a control with known basis first | slope near +1 for ambient-labelled or near 0 for STP-labelled data | basis override (as for DAQ 2013TX/2014) |
| B3 | Absolute in situ vs remote | same matching, ratio at the driest end (f(RH) ~1) | outside 0.85-1.15 | inlet loss or calibration note (D13) |
| B4 | Column closure | in situ AOT vs AERONET / HSRL on spirals | as B3 | as B3 |

## 4. Decision rules

| finding | correction | where |
|---|---|---|
| header basis contradicted by B1 or B2, with a mechanism (copied template, missing operation) | `merge.basis_overrides` entry with reason | config |
| A2 tercile dependence | effective cut + `impactor_note` | config `psd` |
| N1 overlap ratio | R for K3 (computed per flight, not set by hand) | pipeline |
| N3 common-mode loss | C for K3, with the references as reason | config (future `psd` field) |
| sizer-specific deficit (N1) or loss/drift absorbed by the scale (A1, A3, N4) | none; document per campaign | campaign notes |
| A4 bad channel on given flights | K2 | config (future flight-channel QC list) |
| sizing error confined to a size range (N2, N4) | none for products; PSD shape caveat | export attribute |
| a check returns something new | run it on a control campaign first; record it in `INSTRUMENT_DISCREPANCIES.md` before changing code | - |

Standing rules (from AGENTS.md and this work): no fudge factors (every
correction must cite an independent measurement or a documented device
property); no flight-level pooling or smoothing in the retrieval; do not use
AMS-derived RI as a retrieval constraint; uncertainty sigmas from measured
window means.

## 5. Pitfalls found on the way

- Header text can be copied between campaigns; a label is evidence, not
  proof (DAQ 2013TX/2014 optics).
- LARGE `*_amb` optical columns are at ambient RH but on the dry columns'
  T, P basis (no density term).
- CCN files ship STP and ambient columns side by side; SP2 basis can be
  only in OTHER_COMMENTS; DATA_INFO can span several lines (SEAC4RS LAS:
  the basis is on the first). The parser now reads all of them.
- P-3B `GPS_ALT` is in feet; PI-Neph chamber TEMP is in K.
- ln P and ln T are collinear within flights (r 0.94-1.00): pressure and
  temperature effects cannot be separated.
- Between-window slopes on F mix instrument effects with real vertical
  gradients (slopes +3 to +18 in the mixed layer); use within-profile and
  level-leg estimates.
- The ~1.44 PSL-to-ammonium-sulfate volume factor from the literature is
  not what the pipeline applies (~1.13-1.14 on the DAQ UHSAS); use the
  pipeline's own remap in mass closures.
- PI-Neph PSD retrievals are not independent of its scattering; the NOAA
  photoacoustic absorption on SEAC4RS is not used (considered unreliable
  in flight); cavity ringdown is fine.
- Same-aircraft HSRL controls need pressure range; 2013CA (F 0.80-1.00) has
  too little.

## 6. Implementation status

The checks exist as one-off scripts with campaign keys hard-wired
(`processing_logs/discrepancy_checks_20261208/`, untracked). Proposed:
consolidate Tier 0-2 into a tracked `scripts/campaign_intake.py` that
reads a config and its merged/V8 outputs and writes a one-page report per
campaign (table of check, value, flag, suggested action), and make it part
of processing every new campaign. Tier 3 stays manual (data access differs
per campaign).
