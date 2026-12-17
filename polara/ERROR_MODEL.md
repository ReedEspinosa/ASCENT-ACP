# PI-Neph + PSAP error model: proposal (rev. 2)

*2026-12-10. Design only. Rev. 2 adds what was actually flown and processed (from the Attic calibration tree, the ineph_matlab history and Reed's notes) and Reed's comments A-F.*

Sources:
- Dissertation Ch. 2: `~/Synced/Attic/Dissertation/dissertation_content/chapter2.tex` (instrument model l. 291-605, errors l. 608-937).
- Reduction code: `~/Synced/Local_Code_MacBook/Attic/hgRepos/ineph_matlab` (hg; working copy rev 1319, tip 1410).
- SEAC4RS calibrations: `~/Synced/Attic/Instruments/PI_Neph/PI_NEPH_2/Matlab_Calibrations/{20160405_SEAC4RS_PartA,20160601_SEAC4RS_PartB}`. Taskfiles: `.../PI_NEPH_2/Old_Taskfiles/`.
- Experiment folders: `~/Synced/Attic/I-Neph/Experiments/{SEAC4RS,DiscoverAQ_CA_2013}`. These were still syncing from uranus on 2026-12-10, so re-check `SEAC4RS/ProcessedData`.
- Weekly notes: `~/Synced/Notes/WeeklyNotes/` (2014-2018).
- 2019 JGR draft and `PSAP_uncertainty/notes.txt` in `~/Synced/Manuscripts/PINephGRASP_withAbsorp/`.
- A.14 notes: `~/Synced/Proposals/ROSES_Atmosphere_PI-Neph-Smoke_2025/pineph_stability_2026-11-03.md` (C4) and `pineph_error_model_as_built_2026-11-03.md`.

## 0. Principles

1. **The covariance comes from physical error sources, mapped through a linearized emulator of the reduction that was actually run.** That means the as-flown configuration per campaign, λ and calibration period (Sect. 1), with real q_{n,k}(θ), C_k and overlap ranges, not the idealized dissertation case. Ideal q is used only in unit tests against the dissertation's closed forms. The emulator gives each source's template across angle, between F11 and DoLP, between beams and across λ, and includes Rayleigh subtraction.
2. **AR1 appears only where it is a physical description:**
   - in time, between cycles, for the drifting terms (χ, stray light; Reed's point B);
   - in angle, for stray-light structure and for any residual pattern the physical templates leave unexplained.
   It is not used as a stand-in for the whole model.
3. **Persistence classes:**
   - per cycle;
   - drifting, with a time scale between a cycle and a calibration period (mechanical shifts from vibration and P/T changes);
   - fixed per calibration/mechanical period.

   All three enter each per-cycle retrieval. The product reports the random part and the systematic part separately, with the decorrelation time of the drifting part recorded, so that later averaging is done correctly.
4. **Error magnitudes are evaluated on the measurement, not on the retrieved state** (Sect. 6.1 gives the reasons and the alternative). S is fixed per cycle.
5. **Free hyperparameters only where the archive constrains them.** The rest are priors from the code constants, calibration records and the dissertation, inflated where a calibration was applied across a mechanical change.

### Units (Reed's point C, verified)

- Archived P11 is normalized so that ½∫P11 sinθ dθ = 1 (∫P11 dΩ = 4π). Checked: SEAC4RS 0816 532 nm with nearest-neighbour end extrapolation gives 0.993-1.005.
- X = F11 = β·P11 is in **Mm⁻¹** (4π-normalized). The per-steradian value is F11/4π.
- The code and papers label X as "Mm⁻¹ sr⁻¹" in places (`writeGraspDat.m` l. 19, 27). So the dissertation's "r rarely exceeds 3 Mm⁻¹ sr⁻¹" and the calibration offsets b/a are in X units, i.e. Mm⁻¹.
- The C4 intercepts were computed on βP11/4π and really are per steradian (×4π gives X units).
- The kernels' `scama` uses the same 4π normalization.
- PI-Neph STP is 273.15 K and **1000 hPa** (`inephConstants.m`); LARGE uses 1013.25 hPa. That is a 1.3% basis offset to apply at intake.

## 1. What was flown and how it was processed

### 1a. SEAC4RS (PI-Neph2, DC-8; R1 dated 2016-06-27; code revs about 1171-1236, blue on the `special` branch)

| Item | Red 671 | Green 532 | Blue 473 |
|---|---|---|---|
| Reference detector (REF1) normalization | no | **yes** | no |
| G (inter-image power ratio) correction | off | off | off |
| χ (back-beam cut factor) | on for P11 (Part A). P12 taken from χ-off runs and multiplied per sample and angle by P11_χon/P11_χoff (`ProcessedData/2016_April/buildFinalDataFromSubRuns{,_V2}.m` l. 111-116), so **archived −P12/P11 equals the χ-off DoLP exactly**. Some P12 came from the `2016RylghV3xV4_V1` calibration instead. No reason is recorded in the notes | same | same |
| χ values in L1B | median 1.17-1.70 (0.85-2.10) | 0.99-1.31 | 0.96-1.05 (0.49-1.82) |
| ξ (TSI) | none (TSI 700 nm dead) | none | **yes**: a "blueTSI" hack ties blue to green × (532/473)^α_TSI. Its absolute level is not independent |
| Rayleigh offsets r | Part A: zeroed | Part A: zeroed | Part A: zeroed except back beam 103-115° |
| Part B offsets (X units) | ±0.1-0.9 | ±0.1-0.9 | up to 3.8 near forward end |
| C_k fwd/back, Part A (Part B) | 0.985/0.954 (1.004/0.943) | 1.042/1.004 (1.022/0.984) | 1.002/0.958 (1.185/1.129) |
| Overlap, Part A (Part B) | 82.0-91.6° (93.0-94.7°) | 89.0-99.1° (89.8-96.1°) | **none**, 0.3° gap; χ from linear extrapolation (89.9-96.7°) |
| q₁/q₂ forward, Part A | +0.82…0.88 / −0.68…−0.71 | +0.72…0.85 / −0.80…−0.93 | +0.91…0.99 / −0.86…−0.91 |
| q₁/q₂ back, Part A | −0.83…−0.90 / +0.69…0.73 | −0.65…−0.73 / +0.68…0.76 | −0.68…−0.77 / +0.60…0.67 |
| Exposure; image spacing within pair | 500 ms (300 before Aug 15); 3.55 s | 1350 ms; 4.95 s (laser restarted between images) | 1000 ms; 4.56 s |

Other SEAC4RS facts:
- Polarization states are far from ideal: |u| reaches 0.6-0.7 in the back beam, the circular component s3 is up to 0.4-0.7, and |q₁ − q₂| is 1.35-1.9 instead of 2. This amplifies F12 errors by up to about 1.45.
- η runs from −25° to −40° (forward) and −40° to −46° (back).
- Cycle order is **G → R → B**, one slot per λ (two images + dark), with a cycle of 44-47 s; each λ row spans 13-17 s.
- In the SCAT file only one λ is measured per row; the other two are interpolated in time. Its Start/End are not the true acquisition windows.
- R1 appears already lag-shifted to LARGE time (inferred; residual −10…+7 s).
- **Absolute level** (`polara/scripts/check_pineph_tsi_seac4rs.py`, 2026-12-10):
  - Method: only SCAT rows where 532 nm was measured; TSI averaged over each row's span; lag scan; chamber RH < 40%; TSI > 20 Mm⁻¹; PI-Neph moved to the 1013 hPa STP.
  - **PI-Neph/TSI pooled median 1.097** (p16-p84 0.95-1.27); flight medians 0.96-1.27. This is consistent with the roughly 9% Reed recalls.
  - The ratio falls with loading: 1.13/1.15/1.05/0.95 for TSI 20-40/40-80/80-160/>160 Mm⁻¹.
  - Pooled OLS: PIN = 0.944·TSI + 10 Mm⁻¹. With flight fixed effects: slope 0.945, plus +4.1/F_ch, with flight intercepts −3 to +14 Mm⁻¹ (0904: +29).
  - So the problem is mainly an **additive offset of several Mm⁻¹** (consistent with the stray-light offsets having been zeroed in Part A, and with the +0.3 to +0.7 drift per ln F in `INSTRUMENT_DISCREPANCIES.md`), not a gain error. The green gain is within about 5% of the TSI.
  - An earlier figure of "1.03-1.80" (from an exploration pass without the own-row selection and screens) was wrong.
- **Part B self-check** (`ProcessedData/2016_April/PartB_calibrationSummary.xlsx`): CO₂ runs processed with the Sep 15 N2 + CO2 calibration. Expected (CO₂ minus air Rayleigh) 8.7/22.4/36.2 Mm⁻¹ (R/G/B).
  - The 9/15 run, one of the calibration's own inputs, gave 10.56/17.69/23.18.
  - The 9/20 run gave 8.79/11.95/−7.56.
  - Air: the 9/15 N2 run gave about 0; 9/20 N2 −0.2/−0.2/−0.8; 9/22 clean air −0.2/−1.7/−5.7.
  - This is a Part B calibration-consistency problem, larger in blue, and a drift over 5 days. The in-flight TSI comparison above is the better guide to the green level.
- **Angle masks from the notes:**
  - green and blue 38-44° bad;
  - red above 167° bad;
  - green back about 165° bad from 9/13 22:15 onward;
  - all blue back-beam data bad on 9/11;
  - CCD dead spots at 132-140° and 148.5-156° were seen on STEAR data. Reed thinks SEAC4RS (PI-Neph2, the newer build) is free of them and DAQ-CA (PI-Neph1) may not be. **Test from the calibrations** rather than masking blindly; see below.

**Calibration and mechanical periods** (these define the persistent-error groups):

| Group | Flights | Mechanical state | Rayleigh calibration applied | Polarization/angle calibration | Inflate persistent priors for |
|---|---|---|---|---|---|
| M1 | 8/08-8/21 (A3) | before the Aug 22 opening | R, G: 8/11 N2 + 8/18 CO2; B: 8/11 N2 only | Aug 22 polarization (taken after the opening), Aug 5 triangulation, Jan 2015 grid | q/η (calibration taken after a change); B slope (no CO2) |
| M2 | 8/23 (A4) | opened Aug 22, remounted 8/23 | R, G: A3; B: 9/03 + 9/10 | as M1 | R, G slopes (pre-opening calibration) |
| M3 | 8/26-9/11 (A5) | opened again and lids changed Aug 24; chamber set point 35 °C (Aug 26), 40 °C (Aug 30) | R: A3; G, B: 9/03 N2 + 9/10 CO2 | as M1 | R slope (pre-opening calibration); q/η (lid change after the polarization calibration) |
| M4 | 9/13-9/23 (Part B) | realigned Sep 12 | 9/15 N2 + 9/15 CO2 | Sep 12 polarization and triangulation | none beyond baseline |

**Repeatability:** polarization Aug 22 → Sep 12 Δs ≈ 0.02-0.04; STEAR pre/post 0.03-0.06. The Part B − Part A angle map differs by −0.1 to −2.3° (forward) and up to +1.1° (back), which is an empirical upper bound on δθ across a realignment.

### 1b. DISCOVER-AQ 2013CA (PI-Neph1, P-3B; R1 dated 2013-06-14, hg rev 49)

- **Different and older chain:**
  - calibration applied per image first;
  - cut factor computed on total signal including Rayleigh, with a bug in the back-beam overlap index;
  - no G, no ξ, no reference detector (ref = 100);
  - 3 retardance pairs, 3000 ms exposures, about 13 s per pair.
- **Bugs fixed only after the archive:** the u* sign (rev 109), the PRAT/PDEN/η signs (revs 109/140/554/635) and the `smooth_slope` bias (rev 606). **The archived DoLP and, to a lesser degree, P11 may carry systematic errors that are not reconstructible** without the calibration files, which are not on disk. `CA_DAQ_MAT_allProcessings/README.txt` points to an "Oct2018 backup", possibly on uranus.
- **Archive quality:**
  - P11(176°) < 0 in 63% of rows;
  - |DoLP| > 1 at some angle in 22% of rows;
  - clock offset of +55,908 s on 0121, about −8 to −12 s on the other flights;
  - SCAT zero offsets +0.8 to +3.3 Mm⁻¹ on the early flights and −0.4 to −0.9 later;
  - persistent artefacts at 103-104° (stitch edge) and 138-139°.
- **Heritage Monte Carlo (DC3, PI-Neph1, 903 nm PSL):** P11 1.2/2.6/9.0/15.3% and DoLP 0.023/0.040/0.126/0.187 at 300/100/30/10 Mm⁻¹ aerosol.
- **Proposal: DAQ-CA is a lower tier.** Start with F11 only, plus DoLP with a large persistent error, until checked.
- **Possible repair:** the rev-49 reduction is deterministic in (s₁, s₂, q₁', q₂'), and the calibration slopes enter through R11 + q'R12. With both the q' used (wrong u* sign) and the correct q, from the same polarimeter readings and η, the archived P11/DoLP could be mapped back to s₂/s₁ and re-reduced with the correct q. Needed: the polarimeter readings, η and C actually used.
- **Calibrations found (2026-12-10)** in `~/Synced/Attic/I-Neph/OI_NEPH/Data_Reduction_Code/Data_Reduction/calibration_files/`:
  - the files rev 49 loads (`pi-neph_no-ref1_rayleigh_calibration_channel_2_T06-02-2013-DAQ_start.mat`, `precomputed_calibration_PI-NEPH_DAQ_Mar_17.mat`);
  - `..._DAQ_end`, `..._DAQ_{start,end}-best`, earlier variants (co2_0123_n2_0205 etc.), beam-position fits `..._06-02-2013-DAQ_{0123,end}`;
  - raw gas-calibration image folders (Air, CO2, He).

  This makes the re-reduction feasible: re-derive q' (as used) and q (corrected) from the inputs in the precomputed file, check that rev 49 reproduces the archive bit-for-bit on a few rows, then remap.
- **Re-reduction test (2026-12-10, `scripts/daq_remap_test.py`).**
  - How rev 49 reduces a pair: each image is calibrated and Rayleigh-subtracted with SIGSIM's polarization states, then the pair is combined with the Mar_17 PRAT/PDEN, whose states differ and are partly permuted. Mar_17 PDEN ≈ −q_B (`sig2p12` returns +P12); DAQ.mat is SIGSIM-consistent, with PDEN = +q_B (`sig2p12` returns −P12).
  - The map is linear in the two image signals, so the archive inverts exactly: s2 = P11 − P12·Dn, s1 = P11 − R·P12·Dn. Recombined with the SIGSIM-consistent coefficients, **P11 is unchanged and DoLP at 90° changes by −0.006, −0.085 or +0.109**, depending on which of the 3 retardance-pair types a record is. The archive does not record the pair type.
  - The physical criterion (DoLP → 0 at 3-6° and 172-176°) does not identify it: per-row best types show no 3-periodic sequence. The archived median |DoLP| at the extremes is 0.075, 0.05-0.10 after remapping; 27% of rows have |DoLP| > 1 somewhere.
  - **Result: DAQ-CA DoLP cannot be re-reduced without the per-record pair index.** That would come from the image filenames (retardance tag, e.g. `R0p91`) or the rev-49 per-pair .mat outputs (`CA_DAQ_MAT_allProcessings`, "Oct2018 backup"). The u* sign error (rev 109) affects both coefficient sets equally and also needs the original polarimeter inputs.
  - Until then, the pair-type ambiguity is a DoLP systematic envelope, `data/daq/dolp_pairtype_envelope.npz` (half-range across types, median over rows: 0.058 / 0.062 / 0.098 / 0.030 / 0.007 at 10 / 45 / 90 / 135 / 170°).
- **Also on disk** (pre-DAQ PI-Neph1 inputs): `~/Synced/Attic/Instruments/PI_Neph/PI_Neph_1/Polarization_Calibration/20121127/`, `.../Angle Calibration/20121214/`, `.../Target_Calibrations/20121008/grid_calibration_11-Dec-2012.mat`.

## 2. Emulator

- **Chain:** I_{n,k} = Γ_n χ_k [m_{n,k}(X11 + q_{n,k} X12) + r_{n,k}], with X = F_aer + R at chamber P,T. Then the as-flown reduction per Sect. 1:
  - REF1 division (green SEAC4RS);
  - the χ solve over the overlap (robust mean, clip [0.2, 5], spline smoothing in time, linear extrapolation when the overlap is under 5°);
  - G = 1 and ξ per Sect. 1;
  - stitch with linear weights across the overlap;
  - STP at 1000 hPa;
  - Rayleigh subtraction with the as-run σ_air and depolarization values (SEAC4RS `inephConstants@1236`: 5.434/14.02/22.61 Mm⁻¹, ρ 0.032/0.033/0.034).
- **Inputs:** real q_{n,k}(θ), η(θ), C_k, the overlap and the masks for each λ and group, read once from the calibration .mat files and stored as small per-group tables in the repo.
- **Perturbation parameters**, each giving one column of J = ∂(ln F11, DoLP)/∂p by finite difference:
  - δG;
  - δχ;
  - δξ;
  - δC_k;
  - δq_{n,k} and δη (smooth modes; δη is shared by both images and all λ because it is geometry);
  - δθ (offset and stretch per beam, shared across λ: same camera);
  - δm (gain + smooth modes);
  - δr(θ) (additive, AR1 in θ);
  - δT, δP (Rayleigh subtraction);
  - the sample-gradient mode (Sect. 3, D).
- **Unit tests:** the dissertation's ideal-q formulas (σ_DoLP = σ_q|d|√((1+d²)/2); σ_X12/X12 = (σ_q/2)√(1+cos⁴θ)) and the δG template δ ln F11 ≈ δ(1−d)/2, δDoLP ≈ −δ(1−d²)/2 with the sign swapped in the back beam.
- **Rayleigh amplification:** relative errors on X are reported on F, so they scale by (1 + R/F). At 532 nm with β_R(STP) = 14.02 Mm⁻¹ and fine smoke at 50 Mm⁻¹, R/F ≈ 0.5 at side angles; at 200 Mm⁻¹ it is about 0.13. χ, ξ and δP/δT errors in particular enter P11 shape and DoLP through this term. This is why χ-off DoLP in Part A (Sect. 1a) is not error-free: (χ−1)·R/F biases it in the back beam.

## 3. Error sources

**Per cycle**

| # | Source | Template | Starting magnitude | Calibrated by |
|---|---|---|---|---|
| A1 | Laser power level ξ (uncorrected) | constant in ln F11 per λ; 0 in DoLP except via R/F | R: 10-30%; G: a few % (REF1); B: tied to G × TSI Ångström, so treat its absolute level as uninformative | Sect. 4 |
| A2 | Inter-image power ratio G (uncorrected), plus loading change between the two images (chamber-filtered d ln β_TSI/dt × image spacing 3.5-5 s) | emulator (broad; sign flip in DoLP across the stitch) | code constants 4/3/5% (R/G/B) forward, +2% back; green partly fixed by REF1 | successive-cycle differences |
| A3 | Shot noise, dark noise, particle statistics | white on X, ∝ √X / F | from the per-pixel std of the calibration runs (`absFwdError/absBackError`: 0.5-0.8 / 1.2-2.1 / 1.6-5 X units for R/G/B) | successive differences by loading |
| A4 | Slot-to-slot loading mismatch after the relative TSI correction | constant in ln F11 per λ | TSI ratio noise | TSI 1 Hz |

**Drifting (temporal AR1 between cycles with time scale τ_d; Reed's point B)**

| # | Source | Template | Starting magnitude | Calibrated by |
|---|---|---|---|---|
| B1 | χ error in P11: solved per pair, then spline-smoothed in time, so the residual drifts | emulator (back-beam gain; shape via R/F) | from the scatter of solved χ around its smooth (L1B); larger for blue Part A (no overlap, extrapolated) | L1B χ series; residual step at the stitch |
| B1' | **χ in DoLP** (archived DoLP = χ-off). If the solved χ is a real back-beam power change, χ-off DoLP carries a Rayleigh residual: with a = (χ−1)/χ, DoLP_off = d_F + a·R11·(d_R − d_F)/(F11 + a·R11). If χ mostly absorbs something else (overlap-region slope errors such as edge vignetting, polarization-dependent effects at the retroreflector), χ-off DoLP is the better choice and this term is absent. **Not corrected blindly** (Reed 2026-12-10); carried as a structured term until the test decides | template above, amplitude from the L1B χ(t) (`levelV1_MODERN_16-06-2016-165059.mat`) | red χ ≈ 1.3, R/F = 0.5 at 120°: about 0.03-0.06; green χ ≈ 1.1: about 0.01-0.02 | **Test:** across many cycles (low loading gives leverage), regress back-beam DoLP (and χ-on P11) on the predicted term. A coefficient near 1 means χ is real (apply it); near 0 means it is spurious (keep χ-off DoLP; also suspect χ-on P11) |
| B1'' | Polarization-dependent cut factor (χ₁ ≠ χ₂ in the back beam, e.g. retroreflector or fold optics) | like A2 (G-type) but back beam only | prior about 2-5% | successive differences, back beam only |
| B2 | Stray light, uncorrected (offsets zeroed in Part A) | additive on X11 and X12 with a free angular shape b(θ): localized features can sit at any angle (glints imaged onto the beam), with known hot spots as priors (beam entry/exit angles; blue back 103-115°; green back about 165° after 9/13; blue forward end in Part B). Prior on b(θ): AR1 in θ (ℓ about 3-8°) with a per-angle amplitude, broader at known hot spots. **The smallest forward angles, where the beam exits the optical train, can carry enough stray light to matter even though F11 there is about 100× its side-angle value** (Reed 2026-12-10), so the forward-end prior is broad, and the first few degrees are candidates for per-flight masking. Relative effect ∝ b(θ)/F11(θ) | 0.5-2 Mm⁻¹ (X units): R1 clean-air zeros ±1-2 Mm⁻¹ per flight (scatter 0.9-1.8); Part B offsets; C4 intercepts ×4π; blue larger after Aug 22-24 | intercept regression per flight; the StrayLightAnalysis time series (counts, relative) give τ_d and jumps |

**Persistent per group (M1-M4 SEAC4RS; one group for DAQ-CA)**

| # | Source | Template | Starting magnitude (code constants, `inephConstants.m`) |
|---|---|---|---|
| C1 | Polarimeter q, u error | emulator, smooth modes per (n,k) | σ = 0.05 |
| C2 | η error (shared by images and λ) | emulator, offset + slope per beam | σ_η = 3° (with C1 this gives the code's scattering-plane σ_q of 0.068 fwd and 0.057 back) |
| C3 | θ map error (shared across λ) | (∂y/∂θ)·δθ from smoothed measured data, offset + stretch per beam | 1° (code); M1-M4 map changes up to 2.3° bound it |
| C4 | Rayleigh slope m shape + gain | gain + smooth modes per λ and beam | slope polynomials 2.7-7.5% fwd, 2.7-6% back; gain handled in Sect. 4 |
| C5 | C_k error (≡ a persistent G error) | as A2 | about 2-5% (spread of C_k between parts) |
| C6 | Rayleigh subtraction T, P | R11, R12 shape | σ_air 1%, P 0.25%, T 1-2 K |

**D. Sample-volume inhomogeneity (Reed's point D): screen hard, then model in position along the beam, not in angle.**
- **Geometry.** Position s along the beam is strongly nonlinear in θ. For a beam at perpendicular distance h from the entrance pupil, s ≈ h·cot θ and ds/dθ = −h/sin²θ, so near 10° one degree covers about 33× the beam length that one degree covers at 90°. The forward 3-20° and back 160-177° angles see most of the chamber length; 60-120° see a short central segment.
- **The beam is folded.** Forward and back beams are physically adjacent, so one density perturbation n(s) appears at θ_f(s) and at θ_b(s) ≈ 180° − θ_f(s). The exact s(θ) per beam comes from the angle-map and beam-position files (pixel x along the beam, `beam_position_fits_*`, `rotation_stage_cal_*`).
- **Flow geometry (Reed 2026-12-10):** the inlet is near the top, roughly centred between the two beams, just below the retroreflector. The outlet is at the bottom, below the camera lens. Air therefore flows from the far end of the beams (where both beams' extreme angles, forward small θ and back large θ, are imaged) toward the camera end (θ ≈ 90°, the point nearest the lens). **Side angles see the fresh aerosol last.**
  - Leading-order template during a loading ramp r = d ln β/dt (chamber-filtered): δ ln F11(θ) ≈ r·(τ̄ − τ(s(θ))), where τ(s) is the air age at position s. It is roughly symmetric about 90° across the two beams and largest between the extremes and 90°.
  - Back-of-envelope: with plug flow and an age difference of 15 s between top and camera height, r = 1%/s gives a 15% extreme-to-side tilt, and r = 0.1%/s gives 1.5%. That sets the screen.
  - One free scale τ₀ (and 1-2 shape modes for uneven mixing) can be calibrated by regressing successive-cycle residuals on r × template.
  - Check the s(θ) direction against the beam-position files before use.
- **Spatial basis.** Perturbations are represented by a few smooth modes in s, or a GP in s with a length scale that is a fraction of the chamber. Mixing can differ between the two halves (e.g. inlet end vs outlet end), so the amplitude may vary along s (non-stationary prior). The modes are mapped to θ through s(θ) for both beams.
- **Two signatures (Reed's point):**
  1. *Mean distribution over the slot,* n̄(s): this enters F11 like a sum of the two images, δ ln F11(θ) ≈ δn̄(s(θ))/n. DoLP is unaffected to first order.
  2. *Change between the two images of a pair,* ε(s) = Δn(s)/n over 3.5-5 s: the polarized element is a difference of the two images, so this enters DoLP like the G term but varying along s, with δDoLP(θ) ≈ ∓ε(s(θ))(1−d²)/2 (sign opposite in the two beams) and a smaller δ ln F11 ≈ ε(1∓d)/2.

  For a given change in loading, the DoLP signature (2) is typically the larger, relative to the noise.
- **Screen:** chamber-filtered |d ln β_TSI/dt| over each slot and over each image pair, with stricter limits for DoLP. This is the first line of defence.
- **Model for what passes the screen (stage 1):** priors on n̄(s) and ε(s) scaled by the TSI rate (σ_n̄ ∝ |d ln β/dt|·τ_ch; σ_ε ∝ |d ln β/dt|·Δt_img), with the proportionality constants calibrated on successive-cycle residuals projected on the mapped modes.
- **Option (stage 2):** a 1-D advection-dispersion model of the chamber (inlet position, transit time about 30 s, dispersion) driven by the lagged 1 Hz TSI time series. It would predict n(s,t) at each image time, so these terms become a correction with small residual uncertainty, at the cost of 2-3 fitted chamber parameters. Needs the inlet and outlet positions relative to the beam.

**E. Masks:** the angle masks listed in Sect. 1a, plus the DAQ-CA 103-104° and 138-139° artefacts, are excluded from y (not given large errors).

**F. Forward-model error (placeholder):** a smooth term in (ln F11, DoLP), starting at 0, set from residual analysis, and always reported.

## 4. Absolute scattering level and the additive offset

Revised again 2026-12-10 (Reed: an additive stray-light offset of about 20% at 40 Mm⁻¹ would be strongly angle dependent and not something a TSI could fix; laser-power drift, or REF1 error for green, is the likelier cause).

**What the archive shows** (Sect. 1a):
- PI-Neph/TSI at 532 nm is 1.10 pooled. The ratio is higher at low loading.
- Pooled fit: slope 0.945, intercept several Mm⁻¹, with a part scaling as 1/F_ch.

**Competing explanations, and how to tell them apart:**

| Hypothesis | Signature against a reference | Signature in P11 shape | Notes |
|---|---|---|---|
| H1 multiplicative drift g(t) (laser power; REF1 error for green) | ratio varies with time or instrument state (cabin T, chamber P) but not with loading at fixed time | none, except via R/F | an apparent intercept arises if low loading coincides with drift states (high altitude, cold) |
| H2 additive offset in chamber units (stray light, calibration offset) | ratio ∝ 1 + b/(F_ch·β) at fixed time | relative excess b(θ)/F11(θ) growing as 1/β, at whatever angles b(θ) is non-zero (localized features anywhere; a given offset matters most, relative to signal, where F11 is small) | Reed doubts its size; consistent with the zeroed Part A offsets |
| H3 gain error on X before Rayleigh subtraction (calibration slope, ξ) | intercept δ·β_R (14 Mm⁻¹ at 532) plus slope (1+δ) | via R/F | an 8 Mm⁻¹ intercept would need δ ≈ 0.5 with a slope near 1, which is implausible alone |

**Pre-pass, per flight and λ:**
- Fit PIN_i = g(t_i)·REF_i + b/F_ch,i, with g(t) a smoothing spline (knots about 10-20 min, plus breaks at known instrument events), comparing with and without b.
- Then the per-angle version on stable dry samples, which separates H1 (a uniform ratio) from H2 (a shape change at low β).
- If H1 dominates, as Reed expects, the correction is the dissertation's ξ, applied as a smooth g(t) rather than per cycle. This supports using a reference.

**References: two, so the level is not resting on TSI alone (TSI caveats in `CAMPAIGN_INTAKE.md`):**
1. **TSI, via the dissertation's ζ formulation** (Eq. for ζ_sca, `findXi.m`): compare ½∫F11·w_TSI(θ) dθ with *raw* TSI scattering, using the Anderson & Ogren 1998 correction inverted with TSI's own Ångström exponent.
   - The TSI weighting (about 7-170°) lies inside the PI-Neph range (3-174°), so no PI-Neph extrapolation is needed. This deals with the truncation concern.
   - SEAC4RS has 450/550 (no 700); DAQ-CA has 450/550/700.
   - 1 Hz, so good for g(t).
2. **NOAA cavity ringdown, SEAC4RS only** (`SEAC4RS-NOAA-AEROEXT`): dry extinction at 405/532/662 nm, accuracy ±2%, precision ±5% at 100 Mm⁻¹, STP 273.15 K / 1013 hPa.
   - Behind its own impactor (D50 about 1.7 µm at 812 Pa, pressure dependent).
   - An independent instrument and a different measurement (extinction), with a known cut.
   - It needs a model for PI-Neph's 0-3° peak, the PSAP absorption and the cut. So it is used in two passes: pass-1 retrievals with a free level give modelled extinction behind the CRD cut, then compare with CRD per flight.
   - LARGE TSI+PSAP / CRD is 1.04-1.07 on SEAC4RS (`INSTRUMENT_DISCREPANCIES.md`), so the two references should agree to about 5%. Where they do not, the flight is flagged.
   - DAQ-CA has no independent extinction (`LARGE-EXT` is TSI+PSAP), so it is TSI only.

**In the retrieval:**
- PI-Neph is corrected by g(t) (and b if H2 survives).
- The pre-pass residual scatter becomes A1 (per cycle).
- The reference uncertainty (CRD 2% or TSI 5-7%, plus the spline uncertainty) becomes a persistent common-mode gain within a flight.
- Neither reference is a per-cycle observable, so the product stays a PI-Neph + PSAP retrieval with a calibrated level.
- **Blue:** treat the archived level as uninformative (blueTSI); with g(t) from the references, its level is effectively CRD/TSI-anchored and should be documented as such.

## 5. Absorption (PSAP)

σ²_abs = (f_rel·b_abs)² + (f_sca·b_sca)² + σ₀²(τ) + σ²_rep

| Term | Meaning | Value / correlation |
|---|---|---|
| f_rel | relative error | 20% (1σ), about 0.9 correlated across λ; 40% sensitivity run |
| f_sca | scattering-artefact uncertainty from the Virkkula 2010 correction | 0.01-0.02 (to verify) |
| σ₀ | noise | 0.5 Mm⁻¹ at 60 s, ∝ τ^−0.5 |
| σ_rep | representativeness | for the SEAC4RS 15 s / 60 s bulk blocks, using the TSI ratio |

SEAC4RS has 470/532 only (660 empty). DAQ-CA has all three.

## 6. Notes

### 6.1 Why S is evaluated on measured values (Reed's point E)

The "ASCENT rule" is the AGENTS.md science rule for the ISARA retrievals: "uncertainty sigmas use measured window means, never retrieved values". Reed (2026-12-10): break from it where data or theory support it. The reasons are general, but here it is a choice to test, not a constraint:
1. If σ depends on the model prediction, the fit can lower χ² by moving toward states whose predicted errors are large (biased toward bright or high-DoLP solutions). A consistent likelihood then needs the ln det S(x) term and its derivatives.
2. A fixed S per cycle means one factorization and no re-weighting inside LM, which is the speed argument.

The cost is a smaller bias the other way: relative errors evaluated on a noisy measured value underweight points that happened to come out low. Using the measurement smoothed in angle (or over a pair of cycles) for the error magnitudes mostly removes this. The alternative is one refresh of S at the converged state, followed by a final LM pass with S fixed.

**Decision (2026-12-10, synthetic closed loop with the physical S): build S from the model, in two passes** (`retrieve.solve_two_pass`).
- Pass 1 builds S from the smoothed measurement. Pass 2 rebuilds S from the pass-1 model phase matrix (with the measured b_abs) and refits with S fixed. A third pass changes little.
- Why: S from the noisy measurement biased the results, because the large low-rank templates (level, inter-image ratio, η) take on the noise pattern and partly explain the realization away:

  | Case | mr bias, S from measurement | mr bias, two passes | SPH(fine) bias, S from measurement | SPH(fine) bias, two passes | mr spread vs Laplace σ |
  |---|---|---|---|---|---|
  | urban | +0.079 | +0.004 | −0.39 | −0.09 | 0.028 vs 0.023 |
  | smoke | +0.032 | +0.002 | −0.13 | −0.005 | 0.009 vs 0.014 |
  | dust | +0.024 | −0.005 | −0.36 | −0.10 | 0.017 vs 0.012 |

  With the true S the biases vanish, so the cause is the measurement-based S, not the solver. Starting LM at the truth converges to the same minima.

### 6.1b Findings from the SEAC4RS campaign runs (2026-12-10)

- **Per-cycle noise is empirical** (`noise.py`; PLAN M3). The physical per-cycle terms underpredicted real noise by about 10×, especially at forward angles.
- **B1' resolved: χ is not real in the DoLP.** `scripts/chi_dolp_test.py` regresses back-beam DoLP residuals on the χ-off template (per-angle fixed effects).
  - Red, where the Level-1B χ (1.17-1.33) predicts a = +0.14 to +0.25, gives a = −0.01 to −0.02 on 0814, 0819 and 0830.
  - The archived χ-off DoLP was the right choice. The solved χ mostly absorbs something other than a back-beam power change (overlap-region slope or vignetting errors are candidates).
  - The `chi_dolp` template should be reduced to a small σ (pending; currently 0.30 / 0.15 / 0.05).
- **B2 has the opposite sign to stray light at back angles.** `scripts/dolp_loading_templates.py` regresses back-beam (≥ 100°) DoLP residuals jointly on the χ, unpolarized-additive and Rayleigh-polarization templates.
  - The additive template explains most of the variance (R² 0.36 at 473, 0.27 at 532, 0.04 at 671); the Rayleigh-polarization template explains nothing.
  - The fitted offset is −2.5 (473) and −1.9 (532) Mm⁻¹ in X units: **over-subtraction** (background or Rayleigh), not stray light.
  - It is consistent with the negative back-angle ln F11 residuals at low loading and with the Part B clean-air reading of −5.7 / −1.7 / −0.2 Mm⁻¹ (B / G / R).
  - The additive σ was raised to 3.0 / 2.0 / 0.7 Mm⁻¹. Indicative only: the residuals come from fits whose state adapts, and aerosol type can covary with loading. The forward-angle (20-80°) regressions are collinear and are not interpreted.
  - **Per-flight b(θ) pre-pass (2026-12-10, `polara/additive.py`, `data/additive/seac4rs.json`).**
    - Method: from the v3 residuals, per flight, channel and 5° bin, a weighted joint fit of r_lnF = p_l + b/F and r_DoLP = p_d − D·b/F, with p_l, p_d absorbing loading-independent patterns.
    - Back-beam b: −1.5 to −10 (473), −1 to −4 (532), −0.2 to −2 (671) Mm⁻¹, small standard errors.
    - Forward-angle estimates (−15 to −50 Mm⁻¹ at 30°) are rejected: there 1/F is collinear with real aerosol change with loading, and the implied biases are not seen in the residuals.
    - Applied: subtracted from F11 for θ ≥ 95°, tapered from 90°; DoLP rescaled by F/(F − b), since F12 is unaffected. The remaining σ is √(se² + (0.3 b)² + 0.5²).
    - Evaluation on 0819 / 0827 / 0906 (patterns off, b on vs off):
      - the Spearman correlation of mr(532) with loading changes +0.40 → +0.22, +0.18 → +0.03, −0.20 → −0.33;
      - the blue back-angle ln F11 residual-vs-loading slope on 0819 changes −0.050 → +0.001;
      - products move little: mr +0.004 to +0.017, SSA +0.002 to +0.006, SPH fine up to +0.08 (0819).
    - Adopted, switchable via `sampling.build_cycles(apply_additive=...)`.
  - **Polarized additive offset (unequal stray light in the two images; 2026-12-11).**
    - With offset β_n in image n, the 2×2 solve gives δX ≈ (β₁+β₂)/2 and δY = c = (β₁−β₂)/(q₁−q₂), so δDoLP = −c/F with ln F11 unchanged.
    - `additive.fit_flight(polarized=True)` adds −c/F to the DoLP equation. Red c is +2 to +8 Mm⁻¹ at 45-90° on 0819, 0827, 0906 and 0916 (|c/se| ≈ 2.5-4); green and blue are mostly within 2σ. The estimates are stable between the v3 and v5 residuals.
    - **Not subtracted.** The same fit returns a loading-independent DoLP term p_d of the opposite effect. Subtracting c/F alone raised the red 40-90° DoLP residual (0906: +0.083 → +0.219, loading slope −0.036 → −0.169) and moved mr(532) erratically (0906 −0.054). c is not separable from aerosol type covarying with loading.
    - **Carried as variance:** `AnalyticTerms.stray_pol_X` = 1.5 / 1.5 / 2.0 Mm⁻¹ (473 / 532 / 671), DoLP only, AR1 ℓ = 10°. On 4 flights χ²/n falls 1.51 → 1.32 (0819), 1.48 → 1.20 (0916), 0.92 → 0.86 (0906); mr moves by ≤ +0.007 and its σ grows by about 0.003.
    - **Bug fixed at the same time:** the unpolarized stray template had the DoLP part with the same sign as ln F11 (it is δD = −D·b/F). The effect on mr was +0.002.

### 6.1c What sets mr (2026-12-11; Reed: mr 1.55 is above expectation)

Scripts: `scripts/mr_profile.py` (profile likelihood with S fixed), `mr_nuisance_scan.py` (data perturbed along error directions, S fixed), `mr_sensitivity.py` (configuration variants), `mr_vs_ams.py` (closure). All use 0819, 0827, 0906 and 0916, 16-40 cycles each.

- **The profile likelihood is honest but asymmetric.**
  - Minimum = retrieved mr; half-width at Δcost = 1 is 0.030 against a Laplace σ of 0.031.
  - The median Δcost is 4.8 at 1.50 and 24 at 1.44, but only 1.2 at 1.60 and 4.3 at 1.64. The data exclude low mr much more firmly than high mr.
  - Pinning mr by moving `xa` alone breaks the spectral smoothness prior, which is written on differences of x − xa. The pin has to be folded into a consistent prior mean.
- **Instrument error directions barely move mr.** Perturbations along DoLP gain ±6%, θ offset ±0.5°, back-beam level ±5%, DoLP offset ±0.02 (all angles or > 90°) and forward level ±5% each move mr(532) by ≤ 0.007, and Σ Δcost over 64 cycles stays within ±60.
  - Gains and angle shifts must perturb along the noise-free fit; scaling or interpolating the measurement also scales or smooths its noise. The first version of the scan got Δcost of −4800 for a DoLP gain of 0.94 that way.
  - Channel removals (no blue, no red, green only, blue back masked) shift mr by ≤ 0.005, and all back angles > 92° by −0.007. Angle cuts, smoothness 0.5 or 3, the lower size edge, free spectral mr and the CRD level factors shift it by ≤ 0.005.
- **Levers that move mr by more than 0.01:**
  - b(θ) correction: +0.013.
  - Fine-mode shape: spheres only −0.012 and soft prior zns ~ N(−3, 1) −0.009, both at unchanged χ²/n. Within flights mr anticorrelates with SPH(fine) at ρ = −0.44, so the data do not require the 15% fine-mode spheroids.
  - The mr prior: three per-channel σ = 0.15 priors tied by the smoothness prior act as σ ≈ 0.087 on the common level, so the 1.50 prior mean pulls mr *down* by about 0.01. Moving it to 1.60 gives +0.017.
  - F11-only (1.531) and DoLP-only (1.498) look lower than the joint fit, but both are prior-driven: with the prior mean at 1.60 they become 1.573 and 1.600. This is not an F11-DoLP inconsistency.
- **AMS closure (`mr_vs_ams.py`, run v5, 1403 cycles with PM1 ≥ 1 µg m⁻³).**
  - Volume mixing: AS / ABS / H₂SO₄ by the ammonium balance (median 0.74), AN, NH₄Cl, SP2 BC, and OA density from O:C and H:C.
  - Mix n = 1.469 / 1.509 / 1.544 for n_OA = 1.45 / 1.50 / 1.55 (OA volume fraction 0.72, O:C 0.85). Retrieved mr(532) is 1.548, so closure needs n_OA ≈ 1.56 (p16-p84 1.52-1.61).
  - By flight, the offset ranges +0.014 to +0.071; it is largest on the OA-rich flights 0826 and 0827 (OA fraction 0.9) and not organized by calibration group (M3 alone spans 0.014-0.071).
  - BB-influenced cycles (f60 > 0.006, n = 505): mr 1.568, offset +0.059. Others: mr 1.537, offset +0.033.
  - Within flights, mr follows f60 (ρ = +0.19) and OA fraction (+0.19).
  - BC (SP2 90-550 nm, volume fraction of AMS + BC): median 0.9% (p10-p90 0.5-1.6%). mr by BC fraction: < 0.5% → 1.529 (offset +0.031, SPHf 0.86); 0.5-1% → 1.534 (+0.032, 0.85); 1-2% → 1.567 (+0.056, 0.82). Within flights ρ(mr, f_BC) = +0.25, the strongest tracer (confounded with smoke).
  - **Forward-model-error test, coated spheres (`scripts/fme_coated.py`, `polara/coated.py`).** Truth: the v6 PSD of a median cycle (0827, 0906), shell 1.52+0i, BC core 1.95+0.79i concentric, noise-free, base error model. `coated.py` (a BHCOAT port) matches pymiecoated to 1e-9.
    - Retrieved mr(532) minus the volume-mix n:

      | Truth | base prior | soft sph prior | spheres only |
      |---|---|---|---|
      | homogeneous spheres | +0.011 / +0.019 | +0.005 / +0.007 | +0.002 / +0.003 |
      | 0.9% BC, concentric core in all fine particles | +0.030 / +0.024 | +0.015 / +0.013 | +0.011 / +0.009 |
      | 0.9% BC, 4.5% cores in 20% of the fine volume | +0.018 / +0.019 | +0.009 / +0.008 | +0.005 / +0.005 |
      | 0.9% BC external | +0.009 / +0.016 | +0.003 / +0.005 | −0.001 / +0.001 |

    - χ²/n stays at ≤ 0.002 (noise-free): the coated signature is absorbed by mr↑ and SPH(fine)↓, undetectable in the fit. Concentric cores are the extreme case (centred in the internal-field focus); the A.14 MSTM off-centre grid (`feasibility/kernels/D1_eccentric_*.nc`) can bound the eccentric case.
    - **The base configuration biases mr by +0.01 to +0.02 even for homogeneous spheres:** the SPH prior (zns ~ N(0, 3), mean SPH 0.5) pulls the solution along the mr-SPH degeneracy. A spherical-leaning fine-mode prior removes most of this.
  - Reading: about half of the excess follows smoke and may be real (BBOA n of 1.55-1.60 is reported). A baseline of about +0.03 for non-smoke aerosol (n_OA ≈ 1.545 needed at O:C 0.85) is high for oxidized OA but within the literature range. No instrument direction tested explains it.
- **Level:** red reads 12% low against green relative to the CRD (PLAN M3); per-flight spectral factors are applied. The green drift vs additive test against raw TSI over 7-170° (`scripts/tsi_level_drift.py`) is inconclusive: per-slot scatter is 15-40%, and the fitted offset changes sign with the flexibility of g(t).

### 6.1d Coated BC as a forward-model error term (2026-12-11; Reed: do not retrieve it, put it in the error budget)

Code: `polara/coatedbc.py`, entering through `retrieve.solve_two_pass(model_error=...)`. Tests: `tests/test_coatedbc.py`. Synthetic check: `scripts/fme_coated.py --coated=<a0>`. Switches: `POLARA_COATED=0` (off), `POLARA_COATED_MEAN` (mean amplitude a0, default 0.5; 0 = variance only).

- **Why a covariance term and not a state element.** The fit cannot tell coated from homogeneous particles (χ²/n ≤ 0.003 on noise-free coated truths), so a coated-fraction state would return its prior. A state with prior N(a0, σ_a) and a covariance term with that mean and σ are the same thing under the linearized retrieval; the covariance route needs no new state and keeps the SP2 out of the state vector.
- **Signature.** s = y(coated population) − y(homogeneous reference), where the reference has the same size distribution, the bulk volume-mixed real index and the same absorption coefficient. Only the ln F11 and DoLP rows are non-zero: the PSAP measures absorption whatever the morphology, so mi and SSA stay effective values and are not touched.
- **Two mixing states bracket the unknown** (BC 1.95 + 0.79i, shell k = 0, shell n from the pass-1 mr):
  - A: a concentric core of volume fraction f in every fine-mode particle (r < 0.5 µm bins);
  - B: the same BC concentrated in 20% of the fine volume (core fraction 5f), the rest BC-free.

  With amplitude a (0 = no morphology effect, such as external BC; 1 = concentric) and concentration c (0 = A, 1 = B), δy = a[(1 − c)s_A + c s_B]. Priors a = 0.5 ± 0.5 and c = 0.5 ± 0.5 give a mean correction 0.5·s_m (subtracted from the data in pass 2) and two covariance columns: s_m at σ 0.5 and (s_B − s_A) at σ 0.25, with s_m = (s_A + s_B)/2. Both go into the systematic part.
- **SP2 input.** `SEAC4RS-HDSP2-BC` (rBC in 90-550 nm cores, ng m⁻³ at 273 K and 1013 hPa, 30% systematic, about 90% of the accumulation-mode rBC): chamber-filtered, averaged over the cycle with the TSI lag, converted with 1.8 g cm⁻³ and the 1000/1013 basis factor. f = V_BC / retrieved fine volume of pass 1, capped at 0.2. Cycles without SP2 data use f = 0.9% (the SEAC4RS median) and are marked `bc_source = default`. The 30% SP2 uncertainty and the size-range cut are inside σ_a.
- **Tables, for speed.** Exact Mie (BHCOAT for the coated side, BHMIE for the homogeneous side) per fine bin, 7 shell indices (1.40-1.70) and 8 core fractions (0.25-32%) at the three wavelengths. The homogeneous reference is expanded to first order about the shell material (∂K/∂n, ∂K/∂k). Built in 5 s, cached in `data/coated/` (git-ignored, rebuilt on demand); a cycle then costs 3 ms. Against a direct exact two-sided calculation the table route is within 2-4% of the signature (rms) at f = 0.9% and 4-15% at f = 3%.
- **Size of the signature** (0827 median state, f = 0.9%): rms 0.041 in ln F11 and 0.032 in DoLP for A, 0.041 and 0.024 for B. On 0906 (smaller particles): 0.027 and 0.009. It is this large because it is nearly parallel to ∂y/∂mr; that is the degeneracy.
- **Synthetic test** (noise-free coated truths, prior v2, mr(532) minus the volume-mix n, 0827 / 0906 size distributions). The volume-mix n is the linear volume mean of the complex index including the BC (1.524 for 0.9% BC in a 1.52 shell; Maxwell Garnett gives 1.525), so the biases are what morphology adds on top of an effective-medium particle with the same BC, not relative to a BC-free particle:

  | Truth (0.9% BC) | term off | variance only (a0 = 0) | a0 = 0.5 (default) |
  |---|---|---|---|
  | homogeneous 1.52 + 0i | +0.001 / +0.006 | +0.001 / +0.006 | +0.001 / +0.006 |
  | concentric core in every particle | +0.010 / +0.008 | +0.008 / +0.008 | +0.004 / +0.006 |
  | 4.5% cores in 20% of the volume | +0.004 / +0.005 | +0.003 / +0.005 | +0.000 / +0.003 |
  | 18% cores in 5% of the volume | −0.001 / +0.003 | −0.001 / +0.003 | −0.004 / +0.001 |
  | external BC | −0.001 / +0.004 | −0.001 / +0.004 | −0.004 / +0.002 |

  - The variance alone barely moves the answer: the amplitude is not observable, so its posterior stays at the prior and σ(mr) grows by about 0.5 × (the concentric bias) in quadrature (0.0216 → 0.022 at 0.9% BC).
  - The mean centres the error: ±0.004 across the bracket on 0827 instead of 0 to +0.010. On 0906 the coating effect is small (+0.002) next to the +0.006 that the homogeneous truth already shows.
  - SSA, mi and χ²/n are unchanged in every case.
- **Off-centre cores are inside the bracket** (A.14 MSTM grid `feasibility/kernels/D1_eccentric_BB-1p95.nc`, V_coat/V_core 4-16, integrated over the same size distributions). Off-centre minus concentric is anti-parallel to the concentric signature (cosine −0.9 to −0.98 for V_coat/V_core ≥ 8): it removes 10-27% of it for a random offset and up to 50-60% for a core touching the surface, and adds almost nothing in other directions (rms ≤ 0.005 in ln F11 for a random offset). So eccentricity is a lower amplitude a, not a new signature. The grid stops at V_coat/V_core = 16 (core fraction ≥ 6%), so this covers the BC-rich particles of state B, not thin cores in every particle.
- **Not covered:** non-spherical or aggregated cores (A.14: negligible below BC/OA ≈ 0.15), absorbing shells (brown carbon), BC in the coarse mode, and the wavelength dependence of the BC index.
- **Li-Neph, FIREX-AQ (2026-12-16; not retrieved there either, same a = 0.5 ± 0.5 and c = 0.5 ± 0.5).** Tables at 405 and 660 nm from the NOAA SP2 (90-550 nm, 273 K and 1013 hPa, the basis of the retrieval). The level comes from the LARGE nephelometer, so the signature also has ln b_sca rows at 450, 550 and 700 nm (up to 0.03 at 2.6% BC). Records without SP2 data use f = 0.8%, the campaign median.
  - BC is 0.84% of the fine volume (median), 2.6% on 2019-08-30, at most 4.7%.
  - Effect on 1302 records: mr −0.001 / −0.002 / −0.003 at 405 / 532 / 660 nm, SSA(532) +0.0002, r_eff +0.0015 µm (medians); |Δmr(532)| at most 0.026, rms 0.13 σ; σ and χ²/n unchanged.
  - One record narrows a from ± 0.5 to ± 0.45-0.49, so the coated fraction cannot be retrieved.
  - Absorbing (brown) shells: putting the absorption that BC leaves unexplained into the shell changes the signature by less than 8% in rms and not in direction (2.6% BC, 405 nm), so the clear-shell tables are kept.

### 6.1e Information fractions and prior-dominated flags (2026-12-11)

`retrieve.information` stores, per cycle, the prior σ of every state element and product, the diagonal of the averaging kernel A = I − C·P, the response of mr to a spectrally uniform change of the truth, and the degrees of freedom for signal.

- **Information fraction** 1 − σ²_post/σ²_prior: the response of a product to a change of the truth distributed as the prior expects. It credits data at other wavelengths through the smoothness priors. Median on 0827: mr 0.78-0.85, ln mi 0.85-0.94, SSA 0.85-0.94, fine volume 0.99, fine-mode non-spherical fraction 0.15, coarse-mode 0.1-0.5.
- **Averaging-kernel diagonal of ln mi:** 1.0 (473), 0.8 (532) and **0.01 (671)**. The 671 nm absorption is carried entirely by the ln mi smoothness prior, because there is no 660 nm PSAP; the information fraction alone (0.85) would not show that. The product therefore flags mi, SSA and b_abs where either measure is below 0.5.
- **mr level:** the response to a uniform change of the true mr is 0.72-0.86 on 0827. The level prior (1.51 ± 0.05) therefore pulls a cycle 14-28% of the way toward 1.51, and averaging cycles does not remove that pull; `mr_level_ak` is stored to undo or weight it.
- **Size distribution:** the bins from 0.086 to about 1 µm are data-determined (0.8-0.99); the 0.05 µm bin (0.25-0.33) and the bins above about 1.7 µm (< 0.4) are prior-dominated and flagged.

### 6.1f Are the residual-derived terms circular? (2026-12-11; hold-out tests)

Three parts of the error model were derived from the residuals of earlier fits of the same data: the group residual patterns (covariance columns), the per-flight additive offset b(θ) (subtracted from the back beam, v4-v8), and the magnitudes of some variance terms. The per-cycle noise (successive-cycle differences) and the CRD level factors use data only and are not affected.

Scripts: `scripts/holdout_patterns.py`, `scripts/holdout_compare.py`, `scripts/b_direct_lowloading.py`. Runs: `output/hold_loo`, `hold_boff`, `hold_boff_loo`, `hold_none` (all the v8 configuration except as stated; same 1566 cycles as v8).

| Run | χ²/n | mr(532) − v8, median (p10 / p90) | SSA − v8 | σ(mr) | ρ(mr, loading) pooled / within flights |
|---|---|---|---|---|---|
| v8 (patterns in sample, b subtracted) | 1.13 | 0 | 0 | 0.0230 | +0.11 / −0.11 |
| patterns left out by flight | 1.17 | +0.0006 (−0.002 / +0.004) | +0.0001 | 0.0230 | +0.11 / −0.14 |
| b not subtracted | 1.12 | −0.010 (−0.021 / 0.000) | −0.0008 | 0.0237 | +0.25 / +0.03 |
| b not subtracted, patterns left out | 1.14 | −0.010 (−0.022 / 0.000) | −0.0009 | 0.0237 | +0.24 / +0.01 |
| no patterns, b not subtracted | 1.16 | −0.008 (−0.021 / +0.002) | −0.0007 | 0.0237 | +0.22 / −0.01 |

- **Patterns: not a circularity problem.**
  - With each flight's pattern rebuilt from the other flights of its group, mr moves by 0.0006 (rms 0.003) and χ²/n rises by 0.04. The rise is in M2 and M4 (1.14 → 1.23 and 1.18 → 1.28), which are one flight each for this purpose (0823; 0916 holds 188 of the 197 M4 cycles) and so get no pattern at all when held out.
  - The patterns follow the calibration, not the aerosol: M1 and M2 share the red and green Rayleigh and polarization calibrations but no flights, and their green patterns correlate at +0.86 (ln F11) and +0.80 (DoLP), red ln F11 at +0.69. Pairs with different calibrations are mostly between −0.5 and +0.5.
  - They stay, as covariance columns only.
- **b(θ): not confirmed, no longer subtracted (v9).**
  - Fit quality does not need it: χ²/n is 1.12 without the subtraction against 1.13 with it. It is the only residual-derived term that moves the products: mr(532) −0.010 without it (M4 −0.019), ln mi +0.03, SSA −0.001.
  - Retrieval-free estimate (`b_direct_lowloading.py`): at low loading the archived X11 is a(θ)·L + b(θ), with L a loading proxy without an offset (chamber-filtered TSI 550, or the PI-Neph's own 10-30° signal). Rows with TSI 8-30 Mm⁻¹; below about 8 the archive only keeps rows whose own PI-Neph scattering exceeds 5 Mm⁻¹, a selected sample that reads high. Mean over 100-160°, median over flights, in Mm⁻¹:

    | Group | 473: TSI proxy / own forward / table | 532: TSI / forward / table | 671: TSI / forward / table |
    |---|---|---|---|
    | M1 | +1.7 / +2.9 / −1.9 | +1.3 / +1.9 / −1.7 | −0.6 / +0.8 / −1.7 |
    | M3 | +9.5 / +13 / −3.8 (0830 and 0902 only) | −1.0 / −0.3 / −2.1 | −2.5 / −0.7 / −1.4 |
    | M4 | −1.0 / −0.7 / −1.1 | −1.1 / −0.5 / −1.5 | +1.4 / +2.3 / −1.4 |

  - The table subtracts a negative offset everywhere. The direct estimate agrees in sign for green in M3 and M4 and for blue in M4 (where the Part B clean-air reading of −5.7 / −1.7 / −0.2 Mm⁻¹ also applies), and has the opposite sign in M1 at 473 and 532 nm and for blue on 0830 and 0902. Adding the TSI Ångström exponent as a size control (slope a + a′·AE) does not change this (M1: +2.5 / +2.1 at 473 / 532).
  - The direct estimate has its own limit: the two proxies differ by 1-3 Mm⁻¹, because the phase function is not constant over the low-loading rows. It is good to about ±1.5 Mm⁻¹, enough to say that the table is not an instrument offset in M1, not enough to replace it.
  - Across flights the table and the direct estimates are uncorrelated at 532 and 671 nm (r between −0.3 and +0.3) and anticorrelated at 473 nm (−0.8 to −0.9, 6 flights).
  - Reading: the residual-fitted b mixes a real offset (M4, part of M3) with loading-correlated aerosol or model error. Subtracting it breaks the rule that fitted patterns are never subtracted from data, and its support is partial. Since v9 the data are left alone and the offset is carried as variance (`stray_X` 3.0 / 2.0 / 0.7 Mm⁻¹, AR1 in angle); `POLARA_ADDITIVE=1` restores the v8 behaviour. Reed confirmed variance only on 2026-12-12.
  - Cost: the pooled mr-loading correlation returns to +0.25 (the within-flight one goes to +0.03, closer to zero than with b), and the M4 flights may read low in mr by up to 0.02 if the offset there is real. A direct, per-group offset from clean-air and low-loading data, with its own uncertainty, is the way to bring a correction back.

### 6.1g Humidified states: dry, wet and ambient from the chamber-RH state (2026-12-11, for V9)

Requested through the V9 session (Reed's decisions there: retrieve the chamber-RH state in every cycle; derive dry, wet and ambient from it with one kappa growth step; dry is 20% RH; kappa from the LARGE f(RH); growth for the spherical fraction only; absorption unchanged by water). Code: `polara/humidify.py`, a post-processing step on the per-flight retrieval files (`python -m polara.humidify <run_dir>`), so the retrieval does not depend on it. Tests: `tests/test_humidify.py`.

- **What is retrieved.** The PI-Neph chamber is not dry (RH up to 60% is now admitted; the screen was 40% until v8), so the retrieved size distribution and refractive index describe the aerosol with whatever water it holds at the chamber RH. That is the un-suffixed product.
- **Growth model.** One kappa per cycle, no Kelvin term, metastable branch (no efflorescence): volume growth from RH = 0 is G = 1 + κ·a/(1 − a), a = RH/100, and the radius ratio between two states is g = [G(RH₂)/G(RH₁)]^(1/3).
  - Only the spherical volume fraction takes up water. The non-spherical fraction of each size group (in practice coarse-mode dust) keeps its size and index.
  - Particles keep their identity: every size bin moves by g and its volume grows by g³. Nothing is re-binned. A kernel at radius r·g and wavelength λ equals the kernel at radius r and wavelength λ/g, so the grown state is evaluated on the retrieval's own size basis; against a forward model rebuilt on the grown nodes the scattering agrees to better than 0.1%.
  - Refractive index by volume mixing with water: m = m_w + (m_chamber − m_w)/g³ (Hale and Querry water index). The imaginary part is diluted the same way (water taken as non-absorbing): mi(state) = mi(chamber)/g³. It is used in the scattering calculation and, since product 0.3.1 (2026-12-12), written to the file as `mi_dry`, `mi_wet`, `mi_ambient` with the uncertainty in ln mi (retrieval σ(ln mi) plus the κ and chamber-RH terms). Median `mi_dry`/`mi` at 532 nm: 1.00 below 20% chamber RH, 1.04 at 20 to 40%, 1.08 at 40 to 50%, 1.14 at 50 to 60%.
  - **Assumption: absorption is unchanged by water uptake.** b_abs of every state is the retrieved one (the PSAP samples dry and the retrieval ties the chamber-state absorption to it), and SSA of a state is b_sca(state)/(b_sca(state) + b_abs).
- **kappa.** The LARGE archive gives `fRH550_RH20to80` (TSI 550 nm scattering at 80% over 20% RH, from the fitted gamma), not the raw wet and dry scattering. The model ratio is the TSI scattering (7-170°, 550 nm, refractive index interpolated between the 532 and 671 nm channels) of the retrieved state grown from the chamber RH to 80% and to 20%, behind the nephelometer size cut, and κ is the root of model = measured (the objective of ISARA's `kappa_fit='ratio'`; no ISARA output is used).
  - κ is allowed from −0.10 to 1.5. It is not truncated at zero, because truncation biases near-zero κ high; a negative κ represents scattering that falls on humidification (seen in smoke).
  - f(RH) and the ambient RH are averaged over the air that is in the chamber during the cycle: the cycle span in LARGE time, extended back by the chamber exchange time (30 s).
  - **Assumption: the f(RH) nephelometers sit behind the submicron cut** (1.0 µm aerodynamic D50, gsd 1.15, density 1.77 g cm⁻³, as ISARA V9 models it). The LARGE header does not say which inlet the f(RH) pair used. `kappa_nocut` is the fit without the cut.
  - **Assumption: σ(f)/f = 5%**, plus the scatter of f within the cycle. Chamber RH σ = 3% RH. Both are placeholders until the instrument values are confirmed.
- **States.** dry = 20% RH (the f(RH) reference, not RH = 0), wet = 80% RH, ambient = the DC-8 housekeeping `Relative_Humidity_H2O` (over liquid water; 1 Hz values outside (0, 96] are dropped, never capped; fill when none is valid). For each state: b_sca and SSA at the three wavelengths, the real index of the hygroscopic particles, fine and coarse volume (modes defined by chamber-state size), and the growth factor.
- **Uncertainty of a state** = the retrieval uncertainty carried through the transformation (same relative uncertainty for b_sca and volume, SSA through b_abs/b_sca, mr divided by g³), plus in quadrature the effect of σ(f) through κ and of the chamber-RH uncertainty (directly and through κ). The state covariance of the retrieval is not propagated through the κ fit; its effect on κ is second order next to σ(f).
- **Flags.** `rh_water_flag` = 1 where the chamber-to-dry change of b_sca(532) or mr(532) exceeds the retrieval σ. `kappa_source`: `frh`, `frh_low` / `frh_high` (measured f outside the model range, κ at the bound), `none` (no valid f(RH); humidified states are fill).
- **Results on SEAC4RS (run v9, `scripts/humidify_checks.py`, `output/humidify_checks_v9.txt`).**
  - 2567 cycles are retrieved with the chamber RH cap at 60% (1589 below 40%, as in v8, plus 978 between 40 and 60%); 97 carry `quality_flag` (χ²/n > 5; 42 of them are flight 0808).
  - κ from f(RH) in 2490 cycles (plus one at the lower bound); 76 cycles without f(RH) use the flight median with its spread (`kappa_source = default`). κ p10 / p50 / p90 = −0.001 / 0.124 / 0.193, σ(κ) 0.025. The smoke flights (0816, 0819, 0826, 0827) have κ of 0.00-0.02 (f(RH) 0.99-1.05); the others 0.12-0.19.
  - **The size-cut assumption barely matters:** κ minus `kappa_nocut` is −0.002 (p10-p90 −0.007 to 0.000).
  - Size of the water correction (dry over chamber state, 532 nm, good cycles):

    | Chamber RH | cycles | b_sca dry / chamber (p10) | mr dry − chamber (p90) | σ(mr) chamber → dry | `rh_water_flag` |
    |---|---|---|---|---|---|
    | < 40% | 1558 | 0.991 (0.960) | +0.002 (+0.009) | 0.0237 → 0.0241 | 0% |
    | 40-50% | 605 | 0.947 (0.924) | +0.012 (+0.018) | 0.0227 → 0.0247 | 35% |
    | 50-60% | 307 | 0.905 (0.858) | +0.020 (+0.036) | 0.0261 → 0.0301 | 94% |

  - **Consistency of the dry state across chamber RH:** the chamber-state mr(532) falls with chamber RH (1.507 at 20-40%, 1.493 at 40-50%, 1.489 at 50-60%), while the dry-state mr does not (1.513, 1.505, 1.510). The cycles below 20% are the smoke flights (1.541) and are a different aerosol.
  - **Pipeline check against LARGE:** ambient over dry scattering, POLARA (532 nm) over the LARGE ambient product (550 nm, same gamma): median 0.974 (p10-p90 0.949-1.039), rank correlation 1.00; 0.972 for ambient RH above 60%. The two use the same f(RH), so this checks the ambient RH handling and the growth step, not κ itself.
  - **Trend tests are confounded.** The ratio of PI-Neph scattering to the LARGE dry TSI scattering rises with chamber RH by 9% per 10% RH within flights, and the water correction removes only a fifth of that (a third for κ > 0.1). Humid cycles are also the low-altitude, moderate-loading cycles, where the PI-Neph / TSI ratio is higher for other reasons (Sect. 1a), so this neither confirms nor refutes the correction.
  - **Fit quality of the newly admitted cycles.** χ²/n depends mainly on loading (2.0-2.6 for b_sca(532) of 20-40 Mm⁻¹ in every RH class). At fixed loading the 50-60% class is slightly worse than 20-40% and like the dry class: 1.43 against 1.00 and 1.39 at 40-80 Mm⁻¹; 1.11 against 0.90 and 1.18 above 80 Mm⁻¹. By group, M1 and M4 degrade most above 40% (1.74-1.92 and 1.50-2.23); their patterns come from drier cycles. 10% of the cycles above 50% RH fail the quality flag, against 2% overall.
- **Not covered:** size-dependent κ (one value for fine and coarse), the Kelvin effect (matters below about 0.05 µm), hysteresis, water on non-spherical particles, any change of absorption with water (lensing), and the mr level prior (1.51 ± 0.05), which was set for dry aerosol and so pulls humid cycles slightly high.

### 6.1h POLARA against ISARA: the imaginary index and the size distribution follow a PI-Neph / TSI scattering trend with chamber RH (2026-12-12)

From the SEAC4RS V9 file (submicronUHSAS variant, 2147 cycle/window pairs, quality_flag 0). Scratch analysis, not a script in the repo.

- **The trend of mi(POLARA)/IRI(ISARA) with chamber RH is absorption per volume.** ln(mi ratio) = −0.94 ln(total dry volume ratio) + 1.00 ln(absorption ratio), and the chamber-RH term is zero once those two are in (+0.004 per 10% RH, against −0.056 alone). The absorption ratio is 1.04 to 1.11 in every RH class. The dry fine-volume ratio (POLARA / ISARA adjusted PSD) is 0.91, 0.94, 1.05, 1.15, 1.22, 1.25, 1.25, 1.25 for chamber RH 0-12, 12-20, 20-30, 30-36, 36-40, 40-45, 45-50, 50-60%.
- **The volume trend is in the measurements.** Archived PI-Neph 532 nm scattering over the measured dry TSI 550 nm scattering: 0.98, 1.00, 1.11, 1.16, 1.23, 1.35, 1.36, 1.42 in the same classes; 0.98 to 1.28 after POLARA's κ drying (κ water is 0 to 11% by volume). About 1.06 is expected from the wavelength difference. Within flights +7.6% per 10% chamber RH. It persists at fixed κ (0.08 to 0.14: 1.06 to 1.29) and below 2 km (1.07 to 1.28), and at ISARA coarse share below 2% (0.96 to 1.17). Chamber RH correlates −0.81 with altitude and +0.72 with κ, so humidity, altitude and air mass are not separable by regression. A second part is the real index: POLARA's dry mr is 1.542 below 20% chamber RH against ISARA's 1.516, which alone lowers POLARA's volume by 9% there.
- **Size.** POLARA fine r_eff (below r = 0.3 µm, dried) over the adjusted PSD: 0.96 and 0.98 below 20% chamber RH, 1.03 to 1.12 above. Radius × 1.12 is volume × 1.4 at equal number, the size of the volume trend.
- **One reading that fits three numbers:** about 25% water by volume in the PI-Neph sample at 45 to 55% chamber RH, where κ from f(RH) gives 10%. That gives volume × 1.33, radius × 1.10 and mr 1.541 → 1.49, each as observed. It needs κ of about 0.4 at 50% RH, or particles at about 70% RH (the ambient RH of those cycles is 64 to 70%). Against it: within flights ambient RH predicts the ratio less well than chamber RH. Not tested further. Open: where the PI-Neph RH sensor sits relative to the scattering volume, and whether the sample equilibrates to it.
- **Size distribution above r = 0.3 µm.** POLARA / ISARA adjusted dV/dln r by node: 0.97 (0.086), 0.95 (0.113), 1.12 (0.148), 1.23 (0.194), 1.73 (0.254), 2.43 (0.333), 2.72 (0.436); information fractions 0.86 to 0.98 there, so not prior. A 12% larger radius on the sizer's slope (d ln V / d ln r of −5.0 between 0.19 and 0.25 µm, −5.6 to 0.33) gives 1.76 and 1.88, so most of the excess up to 0.33 µm is the size shift on a steep edge. Above about 0.4 µm the comparison ends: the UHSAS top bin is r = 0.45 µm, ISARA's PSD is fitted to scattering behind the 1 µm impactor (r about 0.38 µm at ρ 1.77) and the PI-Neph has none. Particles at r ≥ 0.33 µm carry 7 to 12% of POLARA's 532 nm scattering in every RH class (r ≥ 0.57 µm: 1 to 3%), so the tail is not what drives the RH trend.

**Raw housekeeping (2026-12-12, from the Attic).** Sources: `~/Synced/Attic/I-Neph/Experiments/SEAC4RS/ProcessedData/campaign_TPRH_data.mat` (22 runs, 122844 image-time samples, pressure and three T/RH pairs, no time stamps), `ineph_matlab/functions/{PINEPH2_d2_process,PINEPH_data_process,generate_icartt}.m`, dissertation Ch. 2 l. 133, `DataAnalysis/01_FieldStudy_fRH_Error/`. The raw run folders (`E:\PI_Neph\PINEPH2_SEAC4RS\...\Run_*`, `text_data/d2`) are not in the Attic.
- Sensors: inlet and outlet Vaisala HMP60, chamber Vaisala HMP110, columns [inlet, chamber, outlet]. The archived `RH` and `TEMP` of the SCAT file are the mean of the chamber and outlet sensors.
- Sample conditioning: a temperature-controlled heater (set point 35 °C; the f(RH) error study lists 35 °C for 0806 to 0821, 40 °C for 0830 to 0904, 45 °C for 0906). The inlet sensor reads 304 K in the median, so the sample cools before the chamber. A heater cycle is not visible at the inlet sensor (short-period variation 0.02 to 0.3 K).
- The three sensors agree. Median T inlet / chamber / outlet 304.0 / 303.0 / 302.3 K. Vapour mixing ratio relative to the chamber sensor, archived RH 20 to 60%: inlet 0.96 to 1.00, outlet 1.01 to 1.04. RH inlet / chamber / outlet in the 45 to 50% class: 41.1 / 45.9 / 48.8; in the 50 to 60% class 49.7 / 52.8 / 55.4. Below 12% the inlet sensor reads 1.7% against 4.9%. So the choice of sensor moves RH by about ±3 points, and the archived value is on the humid side. A scattering volume at 70% RH would have to be 4 to 5 K colder than the outlet sensor, the coldest of the three.
- Temperature test (2088 pairs of 6.1h; ln RH = ln w + ln P − ln e_s(T) exactly, w the chamber vapour mole fraction). Regression of ln(PI-Neph 532 / TSI dry 550) on the three parts, one intercept per flight: ln w +0.17 (t = 14), ln P +0.31 (t = 10), −ln e_s(T) −0.08 (t = −2); below 2 km +0.21, +0.53, −0.04 (t = −0.9). Without flight intercepts the temperature part is +0.40 (t = 14). Within a flight the ratio follows vapour and pressure and not the chamber temperature, so particle water at the chamber RH (a low RH reading or a low kappa) is not supported by the within-flight variation; the between-flight relation is confounded with air mass and calibration. Chamber T varies 1 to 3 K within a flight (p10 to p90). Open: pressure-dependent causes (the ln P term), particles the TSI does not see, losses in the dried line.
- Hysteresis reading (Reed, 2026-12-12). The PI-Neph sample comes down from ambient RH and its lowest RH is at the heater; the LARGE sample is dried and, for f(RH), rehumidified. RH at the heater set point, RH_h = w P / e_s(T_set), for the 10 flights with a known set point (803 pairs, chamber RH > 10%): regression of ln(raw ratio) on ln RH_chamber and ln RH_h together gives +0.01 (t = 0.4) and +0.28 (t = 15); rms 0.097 with RH_h alone against 0.110 with chamber RH alone; the chamber-temperature term next to RH_h is −0.04 (t = −1.1). Raw ratio by RH_h (0-8, 8-14, 14-20, 20-25, 25-30, 30-35, 35-40, 40-50%): 0.99, 1.03, 1.23, 1.22, 1.32, 1.40, 1.57, 1.67. At chamber RH 40 to 45% the 35 / 40 / 45 °C flights give 1.44 / 1.28 / 1.19; at RH_h 25 to 30% the 35 / 40 °C flights give 1.35 / 1.27, at 30 to 35% 1.40 / 1.41. So the ratio is ordered by the driest point of the sample's history and not by the chamber RH, as expected if particles that did not effloresce at the heater keep their water in the chamber. Limits: the 40 and 45 °C groups are 3 and 1 flights; RH_h is proportional to the vapour partial pressure within a set point, so an air-mass cause is not excluded; no step is seen, only a gradual rise; set points for 0823 to 0827 and after 0906 are not known. The kappa water correction still removes only 1.67 → 1.47 at the top, so this reading also needs a kappa from the rehumidified (lower-branch) f(RH) that is too low for the upper branch.
- Inlet sensor per cycle (2026-12-12). The set points are written down for 11 runs only (dissertation: 35 °C; `01_FieldStudy_fRH_Error`: 35 °C 0806 to 0821, 40 °C 0830 to 0904, 45 °C 0906); the control code logged them in the `d2` files, which are not in the Attic. Instead of labels, the measured inlet sensor is used. `campaign_TPRH_data.mat` has no time stamps, so each run was aligned to the archived SCAT rows by matching the chamber/outlet mean T, RH and P in sequence (dynamic programming). 18 flights align (T residual 0.02 K, RH 0.03 to 0.1%); 0827 is absent (its slot repeats 0826, a failed run in the 2014 script) and 0821 is partial. Scripts and aligned values: `polara/output/tph_alignment/` (git-ignored). 1829 of 2147 cycle pairs get an inlet value; 1520 have chamber RH > 15%.
  - Within flights, ln(raw ratio) on ln RH_chamber and ln RH_inlet together: +0.05 (t = 2.5) and +0.21 (t = 14); for the kappa-dried ratio −0.02 and +0.21. With ln RH_chamber and the inlet-to-chamber term ln e_s(T_in)/e_s(T_ch): +0.28 and −0.35 (t = −14), equal and opposite as the hysteresis reading predicts.
  - On vapour, pressure and the two temperatures: ln w +0.25, ln P +0.34, −ln e_s(T_ch) −0.15, −ln e_s(T_in) +0.34 (t = 14); with altitude, ambient RH and kappa added the inlet term is +0.25 (t = 10). The within-flight inlet-temperature variation is uncorrelated with altitude (+0.05) and with vapour (−0.03). Leaving out any one flight the inlet term stays between 0.33 and 0.79. On 0906 the inlet-to-chamber difference spans 8 K and the ratio follows it with the slope of chamber RH (0.33 against 0.30, t = 12.5); the term is positive in 10 of the 12 flights with 50 or more pairs.
  - Between flights it does not sort the data: pooled, chamber and inlet RH share the effect (+0.15 each) and the rms falls only from 0.111 to 0.108; flight intercepts take it to 0.078. Flight-to-flight offsets of about 0.1 remain (calibration group, air mass).
  - Per-flight inlet medians do not give clean set-point labels (0823 307 K, 0909 312 K, 0916 and 0918 306 K, others 302 to 305 K), so labels are not inferred; the measured inlet RH is the variable to use. It is 3 to 5 K below the set point on the labelled flights, so it overstates the RH at the heater by a roughly constant factor. Reed (2026-12-12): the set point may have been the temperature of the inlet tube and not of the air, which would make the inlet probe the better measure of what the sample saw.
  - Form of the water correction (exploratory, 1464 pairs, flight intercepts; `inlet3.py`). The modelled wet/dry scattering goes as the volume growth to the power 0.76 (p10 to p90 0.70 to 0.83). Same kappa evaluated at the inlet RH instead of the chamber RH: no gain (water factor removed 1.027 against 1.041 in the median; residual slope on ln RH_inlet +0.19 for both, raw +0.25; scatter of ln ratio about the flight means 0.092 for both, raw 0.102). A scaled kappa needs a factor 4 to 5 to flatten the slope (scatter 0.083). A two-state form (share of liquid particles rising linearly from 0 at inlet RH 10% to 1 at 30%, liquid particles holding 3 kappa at the chamber RH) gives scatter 0.079 and residual slopes +0.05 (inlet) and +0.03 (chamber). Three fitted numbers on a coarse grid, and the factor on kappa also absorbs whatever part of the excess is not water; this is a description, not a correction for the product.
  - Solution-branch water with a kappa that varies with water activity (2026-12-14, exploratory; `inlet4.py`). Kappa-Kohler is the equation of the liquid (solution) state and holds on either side of the hysteresis loop; the direction of the RH change decides only whether a particle is liquid (drying: liquid down to its efflorescence RH; wetting: solid up to its deliquescence RH). What a constant kappa misses on the drying side is that the kappa of an electrolyte solution rises as the solution concentrates: from the levitated-droplet data of Tang and Munkelwitz (1994), which reach below the deliquescence point, ammonium sulfate has kappa 0.47, 0.57, 0.74, 0.90 at water activity 0.9, 0.8, 0.6, 0.4 (data end at 0.39) and ammonium bisulfate 0.59, 0.64, 0.72, 0.82, 0.99 at 0.9, 0.8, 0.6, 0.4, 0.2. Polynomial coefficients checked against Table 1 of the paper on 2026-12-15: water activity and density of both salts agree exactly. Mapping with no fitted number: the retrieved kappa (f(RH) 20 to 80%) measures the amount of hygroscopic material, kappa(RH) = kappa_retrieved x kappa_salt(RH) / kappa_salt(80%); the factor is 1.6 (sulfate) or 1.3 (bisulfate) at the chamber RH (median 38%).
    - All 1464 pairs, all particles liquid: residual within-flight slope on ln RH_inlet +0.17 (sulfate shape) and +0.18 (bisulfate) against +0.19 for the constant kappa and +0.25 raw; scatter 0.088 and 0.090 against 0.092. A switch at a fixed efflorescence RH of 35% (inlet) is worse (0.095): the excess is already there at inlet RH 20 to 35%. With the liquid share as a ramp on inlet RH the best fit is 0 at 10 to 15% and 1 at 25%, and still wants 2.5 (sulfate shape) to 3 (bisulfate) times the mapped kappa (scatter 0.078).
    - Ambient RH adds nothing as a history variable: it is above the inlet RH in 99% of the pairs and below 35% in 2%, so the inlet is the driest known point and nearly every sample entered above any plausible efflorescence RH.
    - Pairs with ISARA coarse scattering share below 2% (213): if the whole excess over the driest class were water on liquid particles, the kappa needed at the chamber RH is 0.34 to 0.38 at inlet RH 20 to 35% (170 pairs; baseline class has only 9), against a retrieved 0.14: a factor 2.5, of which the sulfate shape supplies 1.6. The ramp fit there wants 2 times the mapped kappa (1.5 to 2 with low POLARA coarse volume share as well). Over all pairs the same calculation needs kappa 0.7 to 1.1, which is at or above a pure salt, so water cannot be the whole excess when coarse material is present.
    - Reading: a needed kappa of about 0.35 near 40% RH is what a mixture of roughly one third sulfate-like material and two thirds organics would give on the upper branch (composition from memory, not checked against the AMS here), while the retrieved 0.14 at 80% corresponds to about one quarter. The missing factor of about 1.6 is then in kappa at 80% itself (cause C; ammonium sulfate deliquesces at 80%, so a humidified nephelometer at or just below 80% sees it partly or not at all), not in the functional form. Untested: AMS composition through a solution model (closure only), DASH-SP growth factors, POLARA's own real index.
  - Composition closure (2026-12-14; `polara/output/composition_closure/comp.py`, `closure.py`; AMS used for closure only, nothing here feeds the retrieval). AMS 60 s ions paired into compounds (Gysel et al. 2007: nitrate less its organic share with ammonium, the remaining ammonium per sulfate sets sulfate / bisulfate / acid), volumes from compound densities, organic density from O/C and H/C (Kuwata et al. 2012), SP2 black carbon, water added by volume with the solution curves above (sulfuric acid from tabulated water activity, from memory, checked at three points). 1435 pairs. Medians: organics 71% of the dry volume, bisulfate 17%, sulfate 11%, black carbon 1%; ammonium per sulfate 1.35 (p10 to p90 1.10 to 1.82).
    - Kappa at 80%: composition 0.25 with everything dissolved (0.21 to 0.30 for an organic kappa of 0.05 to 0.18) and 0.19 with ammonium sulfate still solid, against the f(RH) kappa of 0.135 (POLARA) and 0.11 (ISARA window): the f(RH) kappa is about half of the dissolved value. DASH-SP (dried, wetted to a median 88%) gives 0.17, 0.73 of the composition value at its RH. By ammonium per sulfate (below 1, 1 to 1.4, 1.4 to 1.7, 1.7 to 2, above 2) the f(RH) kappa falls 0.20, 0.14, 0.13, 0.11, 0.06 while the dissolved prediction stays at 0.22 to 0.25 above 1; the solid-sulfate prediction falls the same way (0.36, 0.21, 0.16, 0.11, 0.09). Apparent kappa per component (least squares on the volume fractions): f(RH) sulfate 0.24, bisulfate 0.43, organics 0.04; DASH-SP 0.37, 0.49, 0.07; dissolved values 0.57, 0.64. So the humidified nephelometer sees ammonium sulfate at about 40% of its dissolved water and everything else at about two thirds. Per-flight fits scatter (sulfate 0.14 to 0.65), so the sulfate / bisulfate split is suggestive only.
    - Water at the chamber RH on liquid particles: 0.22 of the dry volume in the median (bisulfate 0.10, sulfate 0.06, organics 0.04) against 0.09 from the product kappa; effective kappa 0.31 against 0.135. Nothing fitted. All pairs, within flights: slope of the remaining ratio on ln RH_inlet +0.25 raw, +0.19 product, +0.14 composition (TSI sample taken as dried only for ammonium sulfate; +0.12 if fully dry); scatter 0.102, 0.092, 0.085. Median remaining ratio by inlet RH (10-20 ... 45-60): raw 1.05 1.14 1.18 1.23 1.36 1.40 1.30; composition 1.01 1.07 1.09 1.11 1.19 1.19 1.11.
    - Pairs with ISARA coarse share below 2% (201): slope +0.15 raw, +0.07 product, +0.00 composition; medians raw 1.05 1.15 1.17 1.20 1.26 1.32 1.18, composition 1.04 1.09 1.10 1.09 1.10 1.14 1.04. Below 3% (630): medians 1.01 1.08 1.09 1.06 1.09 1.08 1.06, slope still +0.12. The flat 6 to 10% that remains is the size of the 532 against 550 nm difference (about 6% for an Angstrom exponent of 1.8). Above 5% coarse share (259) a step of about 1.25 remains above inlet RH 30%.
    - What remains over all pairs follows the coarse markers within flights: ISARA coarse scattering share (t 5.0), SAGA sodium (t 5.6) and calcium (t 4.0), PALMS mineral fraction (t 3.7; Reed distrusts this product) and sea-salt fraction (t 1.9).
    - Not settled. (i) Acidity: PALMS neutralisation (median 2.1) and the SAGA bulk filters (2.1) both read fully neutralised where the AMS reads 1.35; correlations with the AMS ratio 0.46 and 0.42. The amount of water at the chamber RH hardly depends on this (sulfate 0.90, bisulfate 0.82 near 40%), the question of which material is solid in the humidified nephelometer does. (ii) Sorting by ammonium per sulfate shows no difference in how far down in inlet RH the excess persists, so the excess disappears near inlet RH 10 to 25% whatever the neutralisation. (iii) Ammonium sulfate solid in the chamber as well fits slightly worse over all pairs (slope +0.17, scatter 0.089) and cannot be told apart in the low-coarse pairs. (iv) SAGA bulk sulfate is 0.74 of the AMS submicron sulfate; AMS composition is a mass average, not the composition at the optically important sizes.
  - Real index against the predicted water (2026-12-14; `composition_closure/ri_water.py`). Channel-mean retrieved mr at the chamber state, 1435 pairs; volume mixing with water (1.335) predicts a fall of (n_dry - 1.335) per unit water volume fraction; the mr level prior N(1.51, 0.05) passes a median 0.77 of a true change (exported level response), so the values in brackets are divided by that response.
    - By inlet RH class (3-20, 20-25, 25-30, 30-35, 35-40, 40-45, 45-60%): retrieved mr 1.516, 1.508, 1.505, 1.502, 1.499, 1.497, 1.487 (corrected 1.519 to 1.481). The fall of 0.029 (0.038) compares with 0.030 from the composition water and 0.024 from the product water.
    - Within flights, corrected mr: slope on the composition water fraction -0.17 (t -12.5) over all pairs and -0.21 (t -12.1) at coarse share below 3%, against -0.195 expected for a dry index of 1.53; on the product water fraction -0.19 and -0.30. The slope cannot see a constant offset in water, and about 0.09 of the composition water fraction is such an offset (it is already there in the driest class).
    - Water from mr alone, with the dry index taken from the cycles at inlet RH below 20% (1.519, no AMS): 0.07, 0.10, 0.12, 0.15, 0.16, 0.26 of the dry volume for inlet RH 20-25 ... 45-60%, against 0.15, 0.17, 0.21, 0.25, 0.27, 0.31 from composition and 0.06, 0.07, 0.09, 0.11, 0.13, 0.17 from the product kappa. At coarse share below 3%: 0.07, 0.12, 0.17, 0.26, 0.24, 0.26 against composition 0.16, 0.18, 0.20, 0.26, 0.26, 0.26 and product 0.07, 0.07, 0.09, 0.11, 0.11, 0.12. So the real index reaches the full composition water above inlet RH 35% and about half of it at 20 to 25%, the same rise of the liquid share with inlet RH that the scattering ratio showed, from the angular shape and not from the scattering level.
    - Limits: per cycle the mr uncertainty (0.027) maps to 0.2 to 0.26 in water, as large as the water itself (correlation with the composition water 0.35, 0.51 at low coarse share), so this works in class averages, not as a per-cycle correction. mr also rises with the POLARA coarse volume share (t 5.8) and the BC fraction and falls with the organic fraction; a term in ln RH_inlet stays significant next to the composition water (t -3.4). In the 201 pairs with coarse share below 2% the RH range is too small to show anything (t -2).
  - DASH-SP as the anchor in place of AMS (2026-12-14; `composition_closure/dash_anchor.py`): kappa(RH) = kappa_DASH x kappa_salt(RH) / kappa_salt(RH_DASH), DASH-SP median kappa 0.174 at 88% RH, dry diameter about 240 nm. Water at the chamber RH 0.21 of the dry volume with the sulfate shape and 0.16 with the bisulfate shape, against 0.22 from composition and 0.09 from the product. Within-flight slope on ln RH_inlet over all pairs +0.13 to +0.17 (composition +0.14, product +0.19), at coarse share below 2% -0.02 to +0.02 (composition 0.00). So DASH-SP with a salt shape closes as well as the AMS composition, without AMS; the price is the choice of shape and one dry size.
  - DASH-SP water for the humidified states, **default since 0.4.0** (Reed, 2026-12-15; `polara/water.py`, `polara.humidify --water dash`; comparison `output/dash_water/compare.py`). `--water frh` reproduces the delivered v9 (0.3.1) states exactly (1060 arrays compared). The closure rule is untouched: no AMS and no ISARA output enters.
    - Method. kappa of each DASH-SP row at its own water activity (Kelvin term at the wet diameter; rows at 80 to 95% RH only: below, ammonium sulfate may not have dissolved, above, the RH error dominates), moved to 80% RH and from there to any RH with the solution curves of Tang and Munkelwitz (1994). The salt is not known without composition: the central shape is the mean of sulfate and bisulfate, half their difference goes into the state uncertainties. Per cycle the median of the rows within 60 s (2224 cycles), else 300 s (233), else the flight (110). Uncertainty of kappa: growth factor 3% (header), RH 1.5% (assumed), scatter of the rows.
    - Values p10 / p50 / p90: kappa at 80% 0.105 / 0.196 / 0.304 (f(RH): 0.000 / 0.123 / 0.192), 1 sigma 0.047 (0.025); water at the chamber RH 0.03 / 0.18 / 0.33 of the dry volume (0.00 / 0.08 / 0.17).
    - Effect at 532 nm, median (p10 to p90): b_sca dry -2.6% (-6.0 to +1.3), ambient +3.9% (-0.6 to +15), wet +11% (-0.7 to +34); mr dry +0.006 (-0.004 to +0.015), ambient -0.007, wet -0.012.
    - Real index of the dry state against ln RH_inlet, within flights: -0.022 (chamber state), -0.010 (f(RH) water), -0.002 +- 0.002 (DASH-SP water), 1435 pairs; below 3% coarse share -0.031, -0.018, -0.007 +- 0.003. The dry index should not know the RH of the line, so this favours the larger water content. Below 2% coarse (201 pairs) it overshoots: -0.007, +0.011, +0.029 +- 0.010.
    - PI-Neph dry state / TSI against ln RH_inlet: raw +0.246, f(RH) water +0.192, DASH-SP water +0.155 (all); +0.232, +0.173, +0.125 (below 3% coarse); +0.148, +0.066, 0.000 +- 0.04 (below 2%). The coarse-related excess remains, as with the composition water.
    - The state implies an f(RH) 15% above the measured one in the median (p10 to p90 +2 to +34%, r 0.55): the two instruments disagree and this option sides with DASH-SP.
    - Limits: solution at every RH (no crystallization, also in the 20% dry state); one dry size (0.2 to 0.28 um) stands for all; the organic part of kappa is given the salt shape (a flat one gives less water at low RH, towards the bisulfate end); SEAC4RS only, DISCOVER-AQ has no DASH-SP.
  - LARGE archive (SEAC4RS `LARGE-OPTICAL` R3): `gamma550` and `fRH550_RH20to80` only, no nephelometer RH or temperature. Header: sample dried to below 40% RH, humidified to 80%, gamma reported for wet RH 80 +/- 6%, f(RH) computed from gamma between 20 and 80%.

### 6.1i Structural error of the Li-Neph products (2026-12-17)

Code: `scripts/lineph_structural.py`, `data/lineph/structural_error.json`, `lineph.add_structural`. Tests: `tests/test_lineph.py`. Applies to the FIREX-AQ Li-Neph records; the same test has not been run for the PI-Neph on SEAC4RS.

- **Why.** The persistent errors are residuals of fits. An instrument or model error that a fit can take up in size or index never appears in them, so the retrieval 1σ misses it. Putting a broad error into the covariance mostly pulled the index to the prior, so the estimate is reported beside the retrieval and the retrieval is unchanged.
- **Output.** `sigma` / `sig_*`: retrieval 1σ, as before. `struct_*`: structural 1σ. `total_*`: both in quadrature. NaN where there is no estimate. The structural part is common to the records of a flight and does not shrink when records are averaged.
- **Data splits** (index, ln k, absorption). Leaving data out of an optimal estimate changes it by d with variance s_split² − s_all². Splits: ln P11 | DoLP and 405 | 660 nm, four fits for 16 records on each of 10 flights, less the same on simulated data. Structural 1σ: mr 0.040 / 0.036 / 0.034 at 405 / 532 / 660 nm (bootstrap ± 0.004), ln k 0.09 to 0.11, absorption 5 to 6%; none for SSA, scattering and sphericity. Nearly all of the index term comes from the fits without DoLP: P11 and DoLP do not agree on the index.
- **Sizers** (fine r_eff and volume). LARGE SMPS and LAS on 8 flights, diameters moved from ammonium sulfate to an index of 1.58 + 0.01i, volumes at equal 550 nm scattering. POLARA is 15% lower in r_eff (10 to 20% by flight) and 37% higher in volume.
- **The sizers have errors too** (corrected 2026-12-17; the first version charged the whole difference to POLARA). Their variance is now subtracted along with the retrieval's own:
  - LAS diameters ± 10%: Moore et al. (2021, AMT 14, 4517, the LARGE group) give 10 to 20% for submicron atmospheric aerosol with ammonium sulfate calibration. In their FIREX-AQ comparison the LAS mode is about 10% larger than those of the SMPS and UHSAS, the direction of our difference. It is not corrected for: on 08-03 the UHSAS and the LAS agree in r_eff here (0.149 and 0.150 µm).
  - SMPS against LAS number ± 20% (archive headers), index ± 0.04 for the scattering per volume. Dilution, number and nephelometer level cancel at equal scattering. For the same reason the retrieval part of the volume is the 1σ of volume per scattering, without the 15% of the level.
  - 1σ of the sizers: 10% in r_eff, 19% in volume.
  - **Structural 1σ: 10% in r_eff and 19% in volume** (14% and 25% before). The assumed LAS accuracy matters: with ± 5% it is 13% in r_eff and 22% in volume; with ± 15% the data splits set it (6% and 14%), and the sizers alone explain the r_eff difference.
  - The sizers set the size of an error only, never a value.
- **Result** (medians of 1302 records, run `lineph_v7`): mr(532) ± 0.036 → ± 0.051, r_eff ± 0.011 → ± 0.016 µm, volume ± 19 → ± 26%.
- **The difference has one sign** on every flight with sizer data. A symmetric 1σ does not say that, so it is stated in the product, as a difference between two measurements and not as a known error of either.
- **Not covered.** Errors common to all splits: the nephelometer level (15% in the retrieval 1σ) and the PSAP. SSA(532) is about 0.03 above the NOAA AOP, mostly PSAP against photoacoustic absorption. The structural terms of scattering and SSA are therefore written as missing, not as zero.

### 6.1j Humidified states of the Li-Neph records (2026-12-17)

Code: `polara/lineph_water.py`, `humidify.Humidifier`. Tests: `tests/test_lineph_water.py`.

- **Source.** NOAA AOP extinction at 664 nm, dry and at about 80% RH. Both channels share the dilution, so its error (± 30% by the header) cancels. The LARGE f(RH) is not used: gamma is negative in 96% of the records that have it, against 10% for the AOP, and the two are not correlated here. No AMS data and no ISARA output is used.
- **kappa.** The constant kappa that gives the measured scattering ratio (extinction less photoacoustic absorption) for the retrieved state, per record. Negative values are kept, down to a volume growth of 0.4. Median 0.039, 5 to 95% −0.009 to 0.094.
- **1σ** (median 0.031): calibration (2% dry, 5% humid, header), scatter in the record, and the flight median of the difference between the 80% and the 85% channel (0.02; the 85% channel gives the lower kappa). Records without a ratio take the flight median (112), 08-16 the median over flights (21).
- **States.** 20% RH, 85% RH (the pair of the LARGE f(RH) of this campaign, as in ASCENT-ACP) and ambient (DLH). Chamber RH is not archived: 15 ± 10% assumed, which changes the radius by 0.1%.
- **Sigmas** of the states hold the structural part of Sect. 6.1i.

### 6.2 Calibrating the magnitudes from the archive

1. **Successive-cycle differences** in stable periods give A2, A3, A4, D and B (the B terms from lag-dependent differences, which also give τ_d).
   - First test: whether the C4 broad mode is mostly the A2 template (sign flip across the stitch).
   - Then: whether the residual step at the stitch tracks B1.
2. **Per-flight intercept regression** gives B2.
3. **Group-mean residual patterns** give C1-C5 (an upper bound, since forward-model error is mixed in).
4. **The level** comes from Sect. 4.
5. **Closure:** χ²/dof ≈ 1 by λ, loading and group; whitened residuals with no angular autocorrelation and no step at the stitch.

### 6.3 Computation

- Per cycle: one emulator pass (about 60-100 finite differences on vectors of length about 1000), then S = blockdiag(AR1 parts) + U Σ Uᵀ.
- One dense Cholesky of about 1000², 10-30 ms, then whitening. The persistent and random parts are kept as separate factors for the two posterior covariances.
- The as-flown tables per group are precomputed. Optional 2° binning halves n.

## 7. Open questions for Reed

1. Why DoLP was taken from χ-off runs. Reed does not recall, so it is resolved by the B1' regression test instead.
2. ~~DAQ-CA calibration files~~: found (Sect. 1b).
3. ~~Chamber geometry~~: answered (Sect. 3 D); verify s(θ) against the beam-position files.
4. Calibration dates (as offered), mainly to confirm the M1-M4 grouping and the DAQ-CA single group.
5. ~~Dead spots~~: test per instrument (Sect. 1a). Dead or low-response pixels show up in the Rayleigh slope m(θ) as local dips or discontinuities not explained by the smooth vignetting, and in the ok-pixel masks of the calibration .mat files. Look for them in PI-Neph2 Part A/B and the PI-Neph1 DAQ files. In flight data, check for residuals fixed in angle across aerosol types and loadings.
