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
| DAQ 2014 (UHSAS) | 1.70 | same pattern, weaker (CCN 0.66-0.85); 550 nm channel bad on 07-31, 08-06, 08-07 | CCN, SMPS/CPC; SMPS = UHSAS = LAS | moderate |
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
   Exceptions: per-channel 550 nm problems (DAQ 2014 flights; a +4-6%
   hold-out bias on ACTIVATE 2021/22 and 2013TX), and 2013TX in situ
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
   including 2013CA where five references put it at ~1.7 (Sect. 2, P2).
   It must come from a number reference (SMPS overlap, CPC, CCN,
   composition), not from shrinkage.
7. **Methodological:** between-window slopes on F are confounded by
   vertical gradients; use within-profile or level-leg estimates with
   flight fixed effects, and always run a new test on a control campaign
   whose answer is known before believing it on the target (Sect. 5).

## 2. Corrections

Status: **A** = adopted (in code/config), **P** = proposed (needs Reed's
decision), **N** = no correction (V8 handles it, or the product impact is
below the uncertainty), **R** = rejected (tested, does not work).

| # | issue | correction | status | product impact / evidence |
|---|---|---|---|---|
| C-basis | DAQ 2013TX/2014 optics labelled STP | `merge.basis_overrides` -> ambient; export carries header basis and reason | A (fac0fe1) | metadata only for V8; decides V9 conversion |
| C-cut | ACTIVATE 2021/22 nephelometer cut | effective D50 = 3.25 um aerodynamic (gsd 1.15, rho 1.77), `psd_max_um` 3.2 (whole LAS), `psd.impactor_note` exported | A (config; takes effect on the next rerun) | Mie closure by coarse tercile (low/mid/high): 2021 1.15/1.32/1.89 -> 1.05/1.06/1.02; 2022 1.23/1.36/1.96 -> 1.10/1.10/1.13 |
| P2 | D10 sub-hinge factor | centre the ln-scale prior on a measured reference: ln(R_SMPS x C) with sigma 0.25, R_SMPS = flight-median SMPS/OPC at 0.14-0.20 um, C = campaign common-mode factor from check N3 (default 1; 2013CA ~1.65, 2014 ~1.3) | P | see below |
| P3 | DAQ 2014 bad 550 nm flights | flight-level channel QC: drop 550 nm from the fit on flights whose median 550 hold-out error exceeds 10% (flag bit) | P | 3 flights; curvature term 20-27% there |
| N-scale | number deficits (common or sizer-specific), KORUS haze LAS, 2013TX flow, D11 pressure trend | none: the per-window V8 scale absorbs them | N | products unaffected; archived PSDs keep the bias (documented) |
| N-LAS | LAS mis-sizing 0.29-0.75 um (all LAS) | none in the retrieval; document that the PSD shape there is unreliable | N | number-conserving redistribution over 0.29-0.75 um: scattering products <= 0.3%, IRI -3% (SEAC4RS) / +2% (KORUS); does not improve the sub-hinge factor (SEAC4RS LAS 1.42 -> 1.71) |
| N-UHSAS | SEAC4RS UHSAS gain-stage drift | none: slope handles scattering; LAS and UHSAS fit states agree on products to 0.1-0.3% (T5) | N | a per-flight diameter factor exists (0.80-0.90) but is derived from the optics AE, so it is not independent |
| N-550 | +4-6% 550 nm hold-out bias (ACTIVATE 2021/22, 2013TX) | none: inside the 8% per-channel sigma; re-measure on ACTIVATE after C-cut (~3 points were sea salt) | N | - |
| N-D5, D7, D13 | UHSAS/LAS pressure dependence at small sizes; gamma vs kappa enhancement (2013CA); 2013TX in situ vs HSRL | none; documented | N | D5 at sizes with little scattering; D7 inherited 5%; D13 open |
| R-hinge | move the slope hinge from 0.2 to 0.3 um | - | R | sub-hinge factor SEAC4RS UHSAS 1.86 -> 1.34 but SEAC4RS LAS 1.42 -> 1.54, KORUS 1.86 -> 1.52; products < 0.5%, IRI +4% |
| R-prior | zero-centred prior on the scale (sigma 0.3-0.5) | - | R | pulls 2013CA from 1.74 to 1.24 and 2013TX from 1.63 to 1.20 against their number references; chi2 0.08 -> 0.93 (2013CA) |
| R-cyclone | shallow (cyclone-like) curve at the nominal 1 um | - | R | coarse dependence persists (high/low 1.36 at gsd 2.5) |
| ACT 2020 leak | flights 2020-08-25/26/28, vacuum leak, sub-isokinetic (header) | none needed | N | these flights produce no V8 windows |

**P2 in numbers** (`sizer_tests/d10_prior_test.py`, 80 matched windows
per file; `fix_tests.py` for the hinge and LAS variants). Sub-hinge factor
as fitted by V8 vs the SMPS-implied value R_SMPS, and what the number
references say:

| file | V8 factor | R_SMPS | references | P2 target (R_SMPS x C) |
|---|---|---|---|---|
| SEAC4RS UHSAS | 1.86 | 1.02 | NOAA UHSAS: SMPS + LAS number above 70 nm within ~10% | ~1.0 |
| SEAC4RS LAS | 1.42 | 0.91 | same | ~0.9 |
| KORUS-AQ LAS | 1.86 | 1.32 | SMPS sides with the nephelometer | ~1.3 |
| DAQ 2013TX | 1.63 | 1.48 | CCN agrees with the SMPS | ~1.5 |
| DAQ 2013CA | 1.74 | 0.86 | CPC, CCN, PILS: common loss, sizers at 0.54-0.69 | ~1.4 (C 1.65) |
| DAQ 2014 | 0.97 [0.19, 3.8] | 0.90 | CCN 0.66-0.85 | ~1.2 (C 1.3); ill-posed where 550 nm is bad |

Moving the factor from ~1.86 to ~1.2 (zero-centred prior, sigma 0.3)
changed the products by: ambient Sc550 -1 to -5% (KORUS -5%), unmeasured
or held-out absorption -3 to -5%, IRI 0 to +6% (KORUS -7%), kappa +0.002
to +0.010, SSA < 0.002. P2 should give similar changes on SEAC4RS and
KORUS-AQ and near none on 2013TX and 2013CA. Second-order for scattering
products, first-order for absorption-derived ones. The judgment call is C:
it is a documented, reference-based factor like the basis override, not a
free tuning knob, but it is a number we set. Not implemented: `fit_state`
priors are zero-centred today, so P2 needs a prior mean (small change) and a
flight-level R_SMPS table built before the retrieval stage.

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
| N1 | Sizer overlap | SMPS/OPC at 0.14-0.20 and 0.20-0.26 um; UHSAS/LAS by band to 0.75 um; per flight (`opc_smps.py`) | outside 0.8-1.25 | identifies a sizer-specific deficit; feeds R_SMPS of P2 |
| N2 | LAS resonance step | LAS - UHSAS number in 0.29-0.41 and 0.42-0.75 um; net over 0.29-0.75 (`l0_l1_las_kink.py`); step between adjacent bins near 400-450 nm | pile-up below and dip above with net ~0 | mis-sizing (N-LAS): shape caveat, no number correction |
| N3 | Common-mode number loss | independent references against the sizers: SMPS N / CPC (>10 nm); sizer N(>Dcrit) / CCN with composition kappa, CCN STP column converted with F (`c2_ccn_pils_kappa.py`); AMS or PILS volume / sizer volume after the RI remap (`mass_closure_daq.py`) | all references < 0.75 | common factor C for P2; investigate plumbing (H1) |
| N4 | Sizer drift with date | per-flight amplitude proxy (nephelometer / Mie on the archived PSD at a fixed CRI) and per-flight OPC diameter factor above the gain boundary that nulls the AE mismatch (`u1_uhsas_scale.py`) | between-flight spread > 20% or abs(r(date)) > 0.6 | note; check against a second sizer or composition before any correction |
| N5 | Saturation / loading | amplitude vs count rate at fixed scattering, within flights (`s1_s3_saturation.py`) | within-flight slope beyond +-0.15 | count-rate correction would be justified (none needed so far) |
| O1 | Second optical reference | if on board: TSI + PSAP extinction / cavity ringdown; PI-Neph / TSI; slopes vs ln F within profiles (`neph_drift_seac4rs.py`) | ratio outside 0.9-1.1, or abs(slope) > 0.3 | nephelometer calibration or drift note; PI-Neph shows +0.3 to +0.7 on SEAC4RS |

### Tier 2: after a first retrieval (V8 state)

| id | question | method | flag | action |
|---|---|---|---|---|
| A1 | Amplitude level and spread | campaign and per-flight median of `psd_correction_amplitude` | outside 0.85-1.2, or flight spread > 20% | decompose with N1-N4 before accepting |
| A2 | Cut mismatch | amplitude by tercile of `coarse_scattering_fraction`; for submicron channels fit the effective cut D50 (`d12_effective_cut.py`, `d12_cut_fine.py`); for total channels compare with the inlet cut | high/low tercile ratio > 1.15 | set `impactor_d50_aero_um` to the effective cut with `impactor_note` (C-cut) |
| A3 | Pressure dependence | ln(amplitude) on ln F within profiles and level legs, flight fixed effects (`closure_leg.py`, `a2_d11_PT.py`) | outside -0.4 to -0.8 (the range seen everywhere), or a basis-sized slope (+-1) | basis re-check (B2); otherwise document (D11) |
| A4 | Channel calibration | 550 nm hold-out (`curvature_err_550`) per flight and by coarse tercile | flight median > 10%; campaign median > 5% | P3 on those flights; > 5% campaign-wide: note, re-check after A2 |
| A5 | Sub-hinge factor | V8 `psd_correction_scale` vs R_SMPS (N1) and C (N3) | ratio outside 0.8-1.25 | P2 (when adopted) |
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
| N3 common-mode loss | C for P2; until P2, accept the V8 scale | config (future `psd` field) |
| sizer-specific deficit (N1) or loss/drift absorbed by the scale (A1, A3, N4) | none; document per campaign | campaign notes |
| A4 bad channel on given flights | P3 | config (future flight-channel QC list) |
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
