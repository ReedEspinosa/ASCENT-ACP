# POLARA (POLar nephelometer Aerosol Retrieval Algorithm): design plan

*Name chosen by Reed 2026-12-11. The package was renamed from `polneph` to `polara` on `main` on 2026-12-12 (directory, imports and the `POLARA_*` environment switches); the branch keeps the name `polneph-retrieval`, and the draft files of v5 to v8 keep their `POLNEPH_` names.*

*Started 2026-12-09 on branch `polneph-retrieval` (worktree `../ASCENT-ACP-polneph`). Status 2026-12-12: SEAC4RS runs end to end (reference run v9, Sect. 11 M3; product file `output/POLARA_SEAC4RS_2013_cycles_v9.nc` for ASCENT-ACP V9); Sects. 1-10 are the original design, and Sect. 11 records what was built and found.*

## 1. Goal and scope

A new, independent single-scattering retrieval of size distribution, particle shape (spherical fraction) and spectral complex refractive index from polar nephelometer phase-matrix measurements plus filter absorption, for eventual inclusion in the ASCENT-ACP netCDF products (integration designed later).

- Not a re-implementation of ISARA and not constrained by it. No ISARA outputs, sizer PSDs or AMS-derived RI are used as constraints in the product mode. Those are for closure only.
- Develop on UMBC PI-Neph first (SEAC4RS 473/532/671 nm, DISCOVER-AQ 2013CA 532 nm). Extend to the NOAA LiNeph (FIREX-AQ, 405/660 nm, 1-179°) at the end through the instrument layer (Sect. 9).
- Must handle many flight hours over a dozen or more campaigns, so it has to be moderately efficient (budget in Sect. 8).

### Why not GRASP

GRASP was used in Espinosa et al. 2017 (AMT) and 2019 (JGR). Here it would be mostly overhead: no radiative transfer or multi-pixel machinery is needed, and GRASP only takes diagonal noise per measurement type, while the errors that matter here are correlated in angle, common to all angles, or tied to nuisance processes. The forward physics does not change: we use GRASP's own kernels (V5 netCDF exports). The archived GRASP products serve as a regression reference (Sect. 10).

## 2. Data inputs

| Campaign | Phase matrix | Absorption (PSAP) | Notes |
|---|---|---|---|
| SEAC4RS (DC-8) | `SEAC4RS-PINEPH-P11-{473,532,671}`, `-P12-{...}`, `-SCAT` (β per λ, g, chamber P/T/RH), about 20 flights | `SEAC4RS-LARGE-OPTICAL` `Abs470/532_total`, STP, Virkkula 2010; bulk-averaged 15 s blocks (< 3500 ft) or 60 s (above). **660 nm is empty** (TSI red channel out). `Inlet` flag: Clarke (0) vs HiCAS (1) | Native 45 s polarized cycle, each λ about 13-15 s. SCAT has interpolated 15 s rows; P12 files have native rows only. Angle grid varies by file (0808: 68 columns labelled 3-70°; 0816: 169 columns), so parse angles from each header. Archived GRASP product: `PINEPH-SSA-PSD-RI` (15 PSD bins, RI at 3 λ, SSA, sphericity). |
| DISCOVER-AQ 2013CA (P-3B) | `DISCOVERAQ-LACO-PINEPH-P11/-P12/-SCAT`, 3-176°, 12 flights | `DISCOVERAQ-LARGE-ABS` `Abs470/532/660tot`, labelled ambient T,P | 532 nm only, about 13 s records. Header: "P11 and P12 uncertainties are not yet available". |
| FIREX-AQ (later) | `FIREXAQ-NOAA-LINEPH-P11/P12-{405,660}` | TBD | Not yet an ASCENT campaign. |

Absorption: **PSAP only** (PAS has known issues).

Intake checks before any retrieval (in the spirit of `CAMPAIGN_INTAKE.md`):
- Measurement basis: PI-Neph labels STP; SEAC4RS PSAP labels STP; DAQ-CA PSAP labels ambient. Verify against `MEASUREMENT_BASIS_DISCOVERAQ.md` and `INSTRUMENT_DISCREPANCIES.md`, and put both on one basis.
- PI-Neph chamber TEMP is in K despite the "deg C" label (CAMPAIGN_INTAKE). Chamber RH can be high (71% seen on SEAC4RS 0814) while the PSAP is dry: needs an RH screen or flag (Sect. 6).
- Size cut: which inlet or impactor fed the PI-Neph versus the PSAP on each platform.
- Clock: PI-Neph and PSAP are not in `clock_alignment_results/variable_shift_table.csv`. Find each lag by cross-correlation (PI-Neph β against TSI 1 Hz scattering, with the 15 s record spans taken into account).
- LLOD/ULOD flags (-8888/-7777) must be masked; do not interpolate across them (see the open merge issue in `ISSUES.md`). Read PI-Neph ICARTT files directly rather than through the 1 s merge.
- Match each wavelength's P11/P12 record to the β row from the same acquisition, not to an interpolated SCAT row.

## 3. Observables

Per wavelength λ and angle θ, taking only angles where the instrument is valid:
- **ln F11(θ, λ)**, with F11 = β_sca(λ)·P11(θ, λ). β·P11 is what the instrument measures; the normalization and extrapolation error in P11 cancels in the product. **β is not fitted separately**: it is the angular integral of F11 plus an extrapolation, so fitting it too would double-count and reintroduce the truncation error.
- **DoLP(θ, λ) = −F12/F11**, absolute errors.
- **b_abs(λ_PSAP)** at 470/532/660 nm. These are modelled at the PSAP's own wavelengths (size parameters exact; RI taken from the nearest PI-Neph λ, 3-11 nm away, or interpolated in λ). The measurement is not adjusted with an AAE.

Angles are kept at the native 1° grid. The oversampling is handled by the error correlation (Sect. 5), not by binning. Binning is an option for speed if needed.

## 4. State vector and forward model

### State
- **Size**: log-amplitudes of a fixed lognormal basis, POLDER-GRASP style: about 4-6 fine-mode and 2-3 coarse-mode functions with fixed r_v and σ, giving dV/dln r = Σ_j a_j B_j(r). It is smooth by construction, so no smoothness constraint is needed, and the forward model is linear in a_j. Alternatives behind the same interface, for comparison: (i) log-spaced bins with a second-difference smoothness prior; (ii) a parametric bimodal lognormal (nonlinear). The retrieved PSD is "as sampled", behind the inlet cut. Coarse functions are expected to be weakly constrained.
- **Shape**: spherical fractions for the fine and coarse groups separately (SPH_f, SPH_c), entering linearly: K = (1−s)·K_sphere + s·K_spheroid. Start with the standard GRASP dust-tuned spheroid mixture (`kernel-grasp-v1.1.3-integrated_V5.nc`, ratio index 1). Other shape sets come later via new NC tables built in the same format (e.g. near-unity spheroids from `kernel-DLS-spheroids-singleAspectRatios_V5.nc`, coated spheres). A.14 preliminary work suggests aggregation matters little except at very high BC/OA.
- **Refractive index**: mr(λ), ln|mi|(λ) at each PI-Neph wavelength, with a weak spectral smoothness prior (a first difference in λ). At DAQ-CA (one λ) this is a single pair.
- **Nuisance parameters** (Sect. 5): a per-λ common-mode gain g(λ) on F11, and later a structured laser-power / two-image term. Both have priors and are marginalized in the reported uncertainties.

### Kernels (V5, `STG_AerosolModelExchange/GRASP-LUT-Export/GRASP-Kernels_netCDF-Versions/`)
- Grid: 22 mr (1.29-1.70) × 16 mi (0 to 0.5) × 41 x nodes (0.012-626, integrated hat functions in ln x) × 6 elements × 181 angles (1°). Conventions are in the folder README: `scama` is normalized so that ½∫F11 sinθ dθ = 1; `sca`/`abs` are C/V at λ_ref = 0.340 µm and scale as λ_ref/λ at fixed x.
- **Gotcha: `mi` is stored negative** (the first node is −0 or −1e-10). Interpolate in ln|mi|. The grid is coarse between 0 and 5e-4, so check accuracy there.
- Only F11, F12 and abs/sca are needed: 2 shapes × 352 RI × 41 x × 2 elements × about 175 angles is about 40 MB at float32.
- **Precompute per instrument and λ** (and per PSAP λ for absorption) the basis-integrated kernels K[λ, shape, j, mr, mi, θ]. The size basis is mapped onto the λ-dependent x nodes by ln x interpolation, so this is done once per configuration (about 50 MB). A forward call then reduces to RI interpolation plus a small matrix product.
- **RI interpolation**: cubic in mr and in ln|mi| (or a smooth local spline) so the Jacobian is continuous. Linear interpolation has kinks at nodes that hurt LM convergence. Validate against direct Mie (Sect. 10).

### Forward model
F11(θ,λ) = Σ_j a_j [(1−s_g(j))·K11_sph + s_g(j)·K11_spd](m(λ), j, θ) × (λ_ref/λ scaling), and the same for F12. b_abs = Σ_j a_j K_abs. Jacobians: analytic in a_j (linear), in s (linear), and in mr and ln|mi| from the derivative of the interpolant.

## 5. Error model (staged)

**Superseded by `ERROR_MODEL.md` (2026-12-10):** a physical model built from a linearized emulator of the dissertation's PI-Neph reduction chain, with per-cycle and persistent error sources and PSAP terms. The text below is the original Stage 1 placeholder and is kept for the record.

Sources to draw on later: Reed's dissertation, Espinosa et al. 2019 JGR §3.1.1 (`Manuscripts/PINephGRASP_withAbsorp/`, PSAP literature in `PSAP_uncertainty/`), and the A.14 notes `Proposals/ROSES_Atmosphere_PI-Neph-Smoke_2025/pineph_error_model_as_built_2026-11-03.md` and `pineph_stability_2026-11-03.md`.

**Stage 1 (build with this; structured but simple).** Per sample, per λ, and per observable (ln F11, DoLP):

S = σ_ra²·I + σ_co²·AR1(ℓ) + σ_cm²·11ᵀ

- AR1 on the uniform 1° grid is exactly the exponential kernel; its precision matrix is tridiagonal and analytic, so this is cheap.
- Starting numbers from the SEAC4RS stability analysis (532 nm, 30-150°, per native 45 s sample): DoLP about 0.06-0.10 and ln P11 about 0.05-0.07; scatter falls roughly as β^−0.4 between 100 and 800 Mm⁻¹; lag correlations 0.85/0.65/0.50/0.33 at 1/3/5/10°, so ℓ is about 8°; errors roughly independent across λ.
- Back-of-envelope check: with ρ ≈ 0.85, 171 angles carry about 171·(1−ρ)/(1+ρ) ≈ 14 independent pieces per λ and per observable. Diagonal errors would overweight angular information about 12× in χ².
- ln F11 and DoLP blocks independent at first. Absorption: relative (PSAP literature, about 20%) plus an additive floor scaled to the averaging time.
- The common-mode gain on F11 can live either in S (σ_cm) or as an explicit nuisance g(λ) with a prior. These are mathematically equivalent; the explicit nuisance is kept so it can be reported. **Important:** with absorption in the fit, SSA depends on absolute F11, so this term together with the PSAP error dominates the IRI uncertainty. These are the priors to get right first. The angular structure mainly controls size, shape and RRI.
- The covariance is an object with one interface, built per sample from (λ, observable, θ, loading). Stage 2 swaps the implementation without touching the solver.

**Stage 2 (later).** Calibration persistence across flights, additive background (Rayleigh-subtraction residual, stray light) bounded by clean-air minima, cross-λ and F11-DoLP correlations, and the laser-power / two-image term. The laser was monitored, but poorly. A first-order "gain ε between the two polarization images" picture is too simple: Rayleigh subtraction and polarization states that are not exactly orthogonal both enter. To be derived from the dissertation before it is coded. Refine all of these by pooled-residual analysis (χ²/dof, residual autocorrelation, first angular modes).

## 6. Sampling, stability and the 60 s products

- **Chamber response:** the PI-Neph chamber is 10 L at 20 L/min, an exchange time of about 30 s (dissertation Sect. 2.1.3), so its contents are an exponentially weighted average of the inlet. Filter all 1 Hz proxies (TSI, CPC, sizers) with this response before using them for stability screens, loading ratios or the clock-lag fit (fit lag and τ together).
- **Unit of retrieval: one native PI-Neph cycle** (SEAC4RS: 44-47 s, order G → R → B, each λ slot = two images 3.5-5 s apart + dark, rows 13-17 s; the SCAT file measures one λ per row and interpolates the others, so take β only from each λ's own rows; see `ERROR_MODEL.md` Sect. 1; DAQ-CA: average the 4-5 records of about 13 s in each window). Optionally pair two consecutive cycles when both pass stability, to reduce noise.
- **Mapping to ASCENT 60 s windows:** assign each cycle to the window that contains its midpoint. Every 60 s window then gets 1 or 2 cycles (1.33 on average), whereas only about 1/3 of windows fully contain a 45 s cycle. A cycle can extend up to about 22 s outside its window, so stability is screened over the cycle's actual span, not the window's.
- **Relative loading correction across the 15 s λ slots** (accepted): PI-Neph sets the absolute level averaged over the cycle; TSI 1 Hz scattering supplies only a *relative* factor per λ slot,
  r_λ = ⟨β_TSI⟩_cycle / ⟨β_TSI⟩_slot(λ),
  applied to F11 and F12 (DoLP unchanged). Because only ratios of the same TSI channel are used, TSI truncation corrections and angular-range differences cancel. Use the TSI channel nearest to each λ (or 550 nm for all), and propagate TSI noise into σ. Run with and without the correction as a check. PSAP absorption is averaged over the whole cycle (it is slow anyway).
- **Stability screen (a requirement to retrieve):** 1 Hz proxies over the cycle span: TSI scattering CV, the TSI Ångström exponent (intensive), PSAP and CPC, and LAS/UHSAS counts. Stricter limits within each λ slot, because P11 and P12 are built from two images taken seconds apart. The relative loading correction relaxes the requirement on loading but not on intensive properties. Reuse the ASCENT stability code where possible, read-only.
- **RH screen:** chamber RH from SCAT against dry PSAP; start with a hard cut (RH < 40%) and flag above it.
- **Loading floor:** archived LLOD is 5 Mm⁻¹ (SEAC4RS) or 3 Mm⁻¹ (DAQ-CA); a practical retrieval floor is probably higher (to be set from Stage 1 noise against loading).

## 7. Solver

1. **Global step (variable projection):** on a coarse RI grid with spectrally flat RI (and SPH from a few values), solve for the amplitudes a_j by non-negative least squares with the full S (via its Cholesky or AR1 factor). This gives a cheap global start and shows the RRI-size degeneracy explicitly.
2. **Local step:** Levenberg-Marquardt on the full state (log a_j, s_f, s_c, mr(λ), ln|mi|(λ), nuisances), with analytic Jacobians and Gaussian priors (weak on a_j, spectral smoothness on RI, nuisance priors from Sect. 5).
3. **Uncertainty:** Laplace posterior (Jᵀ S⁻¹ J + prior precision)⁻¹, the same style as V8, propagated to derived products (SSA(λ), g(λ), r_eff, fine volume fraction, b_ext, lidar ratio, etc.) by linearization. Spot-check with MCMC on a subset.
4. **Diagnostics:** χ²/dof, DFS per parameter group, posterior correlations (especially RRI vs r_eff and SPH vs RRI), convergence flags, and a sphere-only χ² for comparison.

## 8. Computational budget

- Forward call: about 8 basis functions × 2 shapes × 3 λ × 2 elements × 175 angles plus RI interpolation (a 4×4 stencil) is far below 1 ms with vectorized numpy. The Jacobian costs about the same.
- Global step: about 350 RI pairs × NNLS on about 1000 rows × 10-16 columns, about 10-50 ms in total.
- LM: about 10-20 iterations at about 1 ms each.
- **Target under 0.2 s per retrieval on one core.** SEAC4RS has about 20 flights × 8 h × 80 cycles/h, about 13k cycles: under an hour single-core before screening. A dozen campaigns is hours on a laptop with multiprocessing.
- Keep the kernel arrays memory-mapped or shared across worker processes. Use numba only if profiling shows a need. No Fortran and no subprocesses.

## 9. Code layout (self-contained in `polara/`)

```
polara/
  PLAN.md
  config/            per-campaign JSON (paths, instrument, screens)
  polara/
    kernels.py       load V5 NC, subset, basis-integration, RI interpolation (+ derivatives)
    sizebasis.py     lognormal basis, bins+smoothness, bimodal
    forward.py       F11, F12, b_abs and Jacobians
    instruments.py   instrument definitions (λ, angles, validity, error-model params): PINeph_SEAC4RS, PINeph_DAQ, later LiNeph
    errors.py        covariance objects (Stage 1: AR1+common+random; Stage 2 later), nuisance priors
    ingest.py        ICARTT readers for PI-Neph P11/P12/SCAT and PSAP (direct, flag-aware), clock lags
    sampling.py      cycle assembly, relative TSI loading correction, stability/RH screens, window mapping
    retrieve.py      global step + LM + Laplace, derived products
    run.py           batch driver (multiprocessing, per-flight outputs, resumable)
  tests/
  scripts/           validation and diagnostics
```

It does not import `ASCENT_ACP/`. Shared surfaces later: ASCENT window indices (read from V8 netCDF) and the netCDF export. The other agent's work on `main` is untouched; merge later.

## 10. Validation sequence

1. **Kernels:** interpolated vs direct Mie (sphere) over random (mr, mi, x), especially mi < 5e-4 and between RI nodes; check the λ_ref scaling and the basis integration (to within a few × 1e-3 in F11, 1e-3 in DoLP).
2. **Synthetic closed loop:** truths drawn from the same kernels, with noise drawn from Stage 1 S, so self-consistency (bias ≈ 0, pull distributions ≈ N(0,1)). Then add forward-model error: other shape kernels (DLS single aspect ratios, hexahedra) and A.14 coated-sphere / high-BC aggregate truths. Information content: DFS against angular range (3-70° files!), wavelength count (DAQ-CA single λ) and loading.
3. **Archive regression:** run a GRASP-like configuration (diagonal errors, 15-bin PSD with smoothness) on SEAC4RS and compare with `PINEPH-SSA-PSD-RI`; differences should be explainable.
4. **Closure** (never constraints): β at TSI λ against TSI (after the TSI truncation correction); PSD against SMPS/UHSAS/LAS; SSA against PSAP+TSI; IRI against ISARA V8 (RRI qualitatively only); kappa-related consistency via f(RH) where available.

## 11. Milestones

- M0: worktree + plan (this file).
- M1: kernels.py + Mie validation. **Done 2026-12-10.** `polara/kernels.py`, `sizebasis.py`, `mie.py` (BHMIE reference, matches pymiecoated to 1e-7); tests in `tests/test_kernels.py`; full table from `scripts/validate_kernels_vs_mie.py`.
  - Kernel route vs exact Mie (spheres; 9 basis functions × 473/532/671 × 7 RIs, on- and off-node): F11 typically 0.2-0.5%, worst 1.5% (mr 1.68 + 0.15i at 176°, from mi grid spacing); DoLP typically < 0.006, worst 0.012 (coarse); b_sca ≤ 0.17%; b_abs ≤ 0.3% (4% only at mi = 1e-4 for the 2.4 µm function, where absorption is negligible). This is about 10× below measurement noise.
  - Absorption is interpolated as abs/mi, which is smooth to mi → 0 (a direct interpolation was 20% off at mi = 1e-4).
  - The GRASP v1.1.3 spheroid mixture's own scama normalization is 0.99-1.001 at x = 0.3-40 (spheres 1.0000). Its effect on SSA is about 0.001, so it is documented rather than renormalized.
  - Timing: kernel load 0.2 s, channel build 0.04 s, one RI evaluation with Jacobians 0.4 ms.
- M2: forward + size basis + Stage 1 errors; synthetic closed loop and DFS study. **Core done 2026-12-10.**
  - Modules: `instruments.py` (PI-Neph2 SEAC4RS with PSAP 470/532; PI-Neph1 DAQ-CA with PSAP 532); `forward.py` (state = lnV per basis function, logit non-spherical fraction per size group, mr and ln mi per channel, optional ln gain per channel; observables ln X11, DoLP and b_abs; analytic Jacobian, checked against finite differences); `errors.py` (stage-1 placeholder S: white + AR1 + common mode per channel and observable, plus a PSAP block); `retrieve.py` (variable-projection global start at kernel nodes, then LM with priors including spectral smoothness, Laplace covariance, linearized product uncertainties).
  - Speed: forward + Jacobian 2 ms; one retrieval 0.19 s single-thread (use `OMP_NUM_THREADS=1` with multiprocessing).
  - `scripts/synthetic_closed_loop.py` (no forward-model error, stage-1 S), aged smoke / urban / dust-mixed: χ²/n ≈ 0.97-0.99. σ(SSA 532) ≈ 0.009-0.017, σ(mr) ≈ 0.01-0.02, σ(ln mi) ≈ 0.2-0.35, σ(SPH fine) ≈ 0.15-0.25, σ(SPH coarse) 0.04 for dust (unconstrained for fine-dominated cases).
  - With near-flat priors the pulls are ≈ 1 for the well-constrained products. With the default priors they are < 1, because the spectral-smoothness priors are informative when the truth is exactly smooth.
  - **Physical error model (2026-12-10).**
    - `calib.py` reads the SEAC4RS calibration groups M1-M4 (θ(x), q/u per image and beam, polarimeter Stokes, η recovered from S_eta, slopes and offsets, ok masks, C_k) and caches them in `data/cal/` (1.4 MB).
    - `emulator.py` re-implements the as-run reduction: per-pixel 2×2 solve, χ solved from the overlap or fixed, STP at 1000 hPa, Rayleigh subtraction, 1° line-fit binning and stitching. It includes the `smooth_slope` calibration coupling (shape from the strong image, image powers from the extreme-angle pixels). P11 is emulated from the χ-on run and DoLP from the χ-off run. It reproduces input phase matrices to about 5e-4 and matches the closed-form inter-image-gain templates (`tests/test_emulator.py`). 33 parameter templates take 40-75 ms per channel.
    - `errors.PhysicalCovariance` assembles S from: the templates (geometry shared across λ; persistent and per-cycle kept separate); analytic stray light (AR1, forward/back boost), shot noise, a residual AR1 and chamber T/P; and the PSAP block.
  - Template magnitudes at the starting 1σ (rms over angle, ln F11 / DoLP, M3, aged smoke):

    | Template | 532 nm | 473 nm |
    |---|---|---|
    | ξ (level) | 0.067 / 0.005 | 0.44 / 0.056 (via R/F; its σ is 0.30 before the reference pre-pass) |
    | G (inter-image ratio) | 0.019 / 0.025 | |
    | C_f / C_b | 0.026 / 0.014, 0.004 / 0.020 | |
    | η offsets | 0.025-0.029 / 0.009-0.020 | |
    | θ offsets | 0.016-0.022 / ≤ 0.005 | |
    | polarimeter u* | 0.010-0.015 / ≤ 0.010 | |
    | χ-off DoLP | 0 / 0.013 | |
    | inhomogeneity | ≤ 0.008 / ≤ 0.003 | |

  - **Closed loop with the physical S and two passes** (25 realizations each): χ²/n 1.0-1.1; biases small (mr ≤ 0.019, SSA ≤ 0.009; SPH fine −0.13 for urban, prior pull); pulls mostly 0.4-1.0, up to 1.4-1.6 for dust mr and V_fine.

    | Product | 1σ |
    |---|---|
    | SSA(532) | 0.006-0.013 spread (σ 0.015-0.018) |
    | mr(532) | 0.009-0.022 |
    | SPH fine | 0.06-0.18 |
    | SPH coarse (dust) | 0.04 |

    Time 0.78 s per cycle including the two template builds.
  - Not done: DFS / information-content tables; truths with forward-model error (other shapes, coated spheres); the global start does not yet try several starting points; DAQ-CA (rev-49) emulator; magnitudes still starting values (archive calibration is M3 work).
- M3: ingest + sampling for SEAC4RS (intake checks in Sect. 2, clock lag, stability and RH screens, cycle → window map). **In progress 2026-12-10.**
  - `ingest.py` reads the PI-Neph R1 files directly (per-λ own rows, β from the matching SCAT row, chamber P/T/RH; flags to NaN), plus LARGE-OPTICAL, NOAA AEROEXT and the GRASP archive. Basis: PI-Neph STP is 1000 hPa; LARGE and NOAA values are converted by 1000/1013.25.
  - `sampling.py` assembles G → R → B cycles (513-686 per flight). It uses a chamber-filtered TSI (τ = 30 s) with a lag fit per flight (+18 to +30 s), the relative loading correction per slot (median within ±1%), and screens for RH < 40%, β532 ≥ 20 Mm⁻¹, TSI CV ≤ 0.10, Ångström range ≤ 0.3, |d ln β/dt| ≤ 1%/s, ≥ 40 angles per channel and observable, and PSAP valid. About 1/3 of cycles pass.
  - **Per-cycle noise is empirical** (`noise.py`, 1296 successive stable pairs over 20 flights; ln F11 normalized by the cycle-mean TSI so loading changes cancel). At β = 100 Mm⁻¹: σ(ln F11) 0.06-0.21, σ(DoLP) 0.07-0.25 depending on λ and angle; loading exponent 0.26-0.55; angular correlation 0.93-0.95 / 0.5-0.6 / 0.25-0.4 at 1/5/10°; broad first mode 20-24%; lag-1 correlation in time ≈ 0. This agrees with A.14 C4 and the dissertation. It replaces the per-cycle emulator terms. With the physical per-cycle terms alone, real data gave χ²/n ≈ 230 (forward-angle σ about 0.01 against real residuals of 0.05-0.25).
  - **Size basis switched to 16 triangular bins** (0.05-2.9 µm, ratio 1.31, fine < 0.5 µm) with a second-difference smoothness prior on ln V (σ = 1). The 9-lognormal basis could not represent the archived GRASP PSDs (steep rise at 0.07-0.09 µm): projecting them onto it cost 9% L2 and gave -0.26 at 10° and -0.20 at 130° in ln F11. GRASP's own solution, run through our forward model, reproduces the archived P11 to about ±0.05 at 473/532, which validates the kernels and the data handling.
  - **Spectral level from the NOAA CRD** (`scripts/check_pineph_crd_seac4rs.py`, `data/level/seac4rs_crd_spectral.json`): PI-Neph β/(CRD extinction − PSAP absorption) relative to 532 is 1.064 (473) and 0.877 (671), median over 15 flights; 671/532 ranges 0.76-1.28. Red is about 12% low; coarse mode above the CRD cut would bias it the other way, so the deficit is robust. The retrieval had found the same offset independently (red residual about -0.15). Per-flight factors are applied, with green as the absolute anchor (persistent level σ 5% per channel after correction).
  - `run.py`: per-flight driver (multiprocess, two-pass physical S). About 1.4 s per cycle single-core and 40 s per flight on 8 workers. On 0819 and 0827, χ²/n is 1.5-1.8 at the median, mr(532) 1.54-1.58, mi 0.006-0.007, SSA 0.96-0.97, SPH fine ≈ 0.8 (wide scatter). Against the archived GRASP retrievals (0814/0819/0827, 354 matches): mr 532 +0.022 (r 0.50), mr 473 +0.005, mi 532 about 25% lower, SSA 532 +0.013. GRASP's 671 IRI is unconstrained (no PSAP at 660), so mi 671 / SSA 671 are not comparable.
  - Remaining systematics are group-specific persistent residual patterns, e.g. M1 red ln F11 -0.3 beyond about 140°, red DoLP +0.15-0.2 at 95-135°, blue DoLP -0.1 over the back beam. These go in as persistent covariance templates (`patterns.py`, median residual per group and channel, σ = 1), never as corrections.
  - 0808 (first flight) has 532/473 files with 3-70° only and an erratic red channel: low quality, χ²/n ≈ 13. 0921 is clean air (median β532 ≈ 0), so no cycles pass.
  - **Campaign runs** (19 flights, 1566 cycles excluding 0808; outputs in `output/run_v1`, `run_v2`, `output/`):

    | Run | χ²/n median (p90) | mr 532 | mi 532 | SSA 532 | SPH fine | σ(mr) | σ(SSA) |
    |---|---|---|---|---|---|---|---|
    | v1: empirical noise, 16 bins, CRD factors | 1.62 (3.14) | 1.543 | 0.0062 | 0.965 | 0.81 | 0.027 | 0.017 |
    | v2: + group residual patterns | 1.53 (2.92) | 1.540 | 0.0060 | 0.965 | 0.82 | 0.027 | 0.017 |
    | v3: + additive σ 3/2/0.7 Mm⁻¹ | **1.30 (2.30)** | 1.540 | 0.0062 | 0.964 | 0.81 | 0.031 | 0.017 |

    The products are stable across the error-model changes. Against GRASP (1407 matches, v3): mr 532 +0.015 (r 0.42), mr 473 −0.006, SSA 532 +0.028, mi 532 Δln −0.63. Our fits reproduce the PSAP (model/measured 1.04), while GRASP's archived SSA implies 1.9× the R3 PSAP absorption (flight medians 0.4-14×). The archived GRASP IRI is not tied to this PSAP, so the IRI difference is not an error here.
  - Error-model findings from these runs: `ERROR_MODEL.md` Sect. 6.1b (χ not real in the DoLP; back-beam additive term is an over-subtraction of about −2 Mm⁻¹ at 473/532).
  - Worst remaining systematic: M3 red back beam about 0.4-0.5 low in ln F11, with a step at the stitch (M3 red uses the pre-opening A3 Rayleigh calibration). It is carried by the M3 red pattern template. Consider masking the M3 red back beam.
  - **2026-12-10 night (Reed: do items 1-4 and mask the red back beam):**
    - Masks: `sampling.ANGLE_MASKS` (M2/M3 red ≥ 92°; 0911 blue ≥ 90°). The M3 red pattern rms falls from 0.195 to 0.031.
    - `chi_dolp` σ reduced to 0.02.
    - Random/systematic split of the posterior (`retrieve.split_covariance`) for all products. The SSA(532) σ is mostly systematic (0.015 vs 0.005 random).
    - Per-flight additive b(θ) on the back beam (`additive.py`; ERROR_MODEL 6.1b).
    - Draft product `polara/export.py`: one record per cycle with the ASCENT flight and window_index at the midpoint. 1489 of 1589 cycles map (the rest fall after UTC midnight, past the ASCENT time axis); 1-2 cycles per window.
    - DAQ-CA re-reduction test: not possible without per-record pair indices; DoLP envelope stored (ERROR_MODEL 1b).
  - Campaign runs v4 (masks + b + small `chi_dolp`, patterns off) and v5 (+ patterns rebuilt from v4). See `scripts/campaign_summary.py`:

    | Run | χ²/n median (p90) | mr 532 | mi 532 | SSA 532 | SPH fine | ρ(loading) mr / SSA / SPHf | vs GRASP: mr 532 d (r), mr 671 r |
    |---|---|---|---|---|---|---|---|
    | v3 | 1.33 (2.33) | 1.540 | 0.0062 | 0.964 | 0.81 | +0.25 / +0.24 / −0.10 | +0.014 (0.42), 0.13 |
    | v4 | 1.36 (2.48) | 1.553 | 0.0057 | 0.967 | 0.83 | **+0.05** / +0.17 / −0.10 | +0.025 (**0.52**), **0.25** |
    | v5 | **1.27 (2.19)** | 1.548 | 0.0057 | 0.966 | 0.85 | +0.11 / +0.19 / −0.17 | +0.025 (0.50), 0.24 |

    | v9 (current; 2525 cycles, chamber RH < 60%) | 1.21 (2.48) | 1.507 (dry state 1.516) | 0.0052 | 0.969 | 1.00 (not reported) | +0.13 / +0.20 / −0.11 | −0.002 (0.52), 0.22 |
    | v9 on the v8 cycles (RH < 40%) | 1.12 (1.92) | 1.516 | 0.0064 | 0.963 | 1.00 | +0.25 / +0.22 / −0.18 | −0.006 (0.57), 0.11 |
    | v8 | 1.13 (1.94) | 1.528 | 0.0059 | 0.965 | 1.00 (not reported) | +0.11 / +0.16 / −0.26 | +0.004 (**0.59**), 0.13 |
    | v7 | 1.13 (1.94) | 1.532 | 0.0060 | 0.964 | 1.00 | +0.15 / +0.16 / −0.33 | +0.008 (**0.59**), 0.14 |
    | v6 | **1.13 (1.95)** | 1.549 | 0.0058 | 0.965 | 0.84 | +0.11 / +0.22 / −0.15 | +0.025 (**0.56**), 0.25 |

    v9 (2026-12-12, for ASCENT-ACP V9; coordinated with the session that owns `main`): three changes from v8.
    - **b(θ) is no longer subtracted** (ERROR_MODEL 6.1f). Hold-out tests: the group residual patterns are safe (left out by flight, mr moves by 0.0006), but the residual-fitted back-beam offset is not confirmed by a retrieval-free estimate from low-loading rows and the fit does not need it (χ²/n 1.12 without, 1.13 with). It is carried as variance. On the v8 cycles mr(532) falls by 0.010 (M4 flights 0.019), SSA by 0.001, σ(mr) rises from 0.0230 to 0.0237. `POLARA_ADDITIVE=1` restores v8.
    - **Chamber RH cap 60%** (`POLARA_RH_MAX`; 40% until v8): 2567 cycles instead of 1589. The retrieved state is the chamber-RH state.
    - **Humidified states** (`humidify.py`, ERROR_MODEL 6.1g): κ per cycle from the LARGE f(RH), then dry (20% RH), wet (80%) and ambient b_sca, SSA, mr and volumes with uncertainties. κ p10 / p50 / p90 = −0.001 / 0.124 / 0.193; the nephelometer size-cut assumption changes it by 0.002. The dry-state mr is constant across chamber RH from 20 to 60% (1.513 / 1.505 / 1.510) while the chamber-state mr falls (1.507 / 1.493 / 1.489).
    - Product: `python -m polara.humidify output/run_v9 --workers 7`, then `python -m polara.export output/run_v9 output/POLARA_SEAC4RS_2013_cycles_v9.nc` (`polara-0.3`). New: `quality_flag` (χ²/n > 5; 97 cycles), `rh_water_flag` (545), `kappa*`, `<name>_dry|_wet|_ambient`, units and long_name on every variable. `polara-0.3.1` (2026-12-12) adds `mi_dry|_wet|_ambient` with `_unc` in ln mi (the chamber value times g⁻³; water non-absorbing); the other 112 variables are unchanged. The ASCENT window mapping and the conversion to the ambient basis are done by the ASCENT exporter on `main`, not here; export no longer reads an ASCENT file unless `--ascent` is given.
    - **DASH-SP water is the default** (2026-12-15, `polara-0.4.0`, not yet delivered): `python -m polara.humidify output/run_v9`, then `python -m polara.export output/run_v9 <out.nc>`; `--water frh` on both (or on `polara.campaign`) gives the 0.3.1 states. kappa from DASH-SP growth factors with the RH dependence of sulfate solutions (`water.py`, `tests/test_water.py`; ERROR_MODEL 6.1h). File for V10: `output/POLARA_SEAC4RS_2013_cycles_v10.nc`.
    - Fit quality of the cycles above 40% RH and the limits of the humidification checks: ERROR_MODEL 6.1g. The run is identical to the b-off hold-out run on the 1566 shared cycles.
    - 33 tests.
    - 2026-12-12, on `main`: `python -m polara.campaign <run_name> <out.nc> [--workers K]` runs the three steps above for every flight day (a day that is retrieved already is kept unless `--force`). ASCENT-ACP calls it as its `polara` stage (`python -m ASCENT_ACP.run --config configs/seac4rs_2013_full.json --from-stage polara`; config keys `polara.run_name`, `polara.cycles_nc`, `polara.workers`). The stage was run from `main` into a scratch run to check that it reproduces the delivered file (result in `V9_AMBIENT_BASIS_PLAN.md` Sect. 8.5).

    v8 (2026-12-11): v7 plus the SP2-scaled coated-BC forward-model error term (`coatedbc.py`, ERROR_MODEL 6.1d; mean amplitude 0.5 ± 0.5) and the information diagnostics (`retrieve.information`, ERROR_MODEL 6.1e). Same 1566 cycles as v7.
    - Coated-BC term: BC volume fraction of the fine mode p10 / p50 / p90 = 0.4 / 0.7 / 1.1% (max 2.7%; 4 cycles without SP2 use the 0.9% default). mr(532) moves by −0.003 (p10-p90 −0.006 to −0.001); σ(mr) 0.0228 → 0.0230; SSA, mi and χ²/n unchanged. The mr-loading correlation falls from +0.15 to +0.11.
    - AMS closure: offset +0.015 (non-BB) / +0.035 (BB) at n_OA 1.50 (v7: +0.018 / +0.040); closure needs n_OA 1.530 (p16-p84 1.498-1.560). mr still rises with the SP2 BC fraction (1.512 below 0.5%, 1.518 at 0.5-1%, 1.542 at 1-2%; pooled ρ +0.47, within flights +0.25). Expected from the BC itself, per 1% BC by volume: +0.004 from volume mixing of the index (BC n 1.95; +0.005 with Maxwell Garnett) plus at most +0.011 from concentric coating, which is measured relative to that volume-mix index (ERROR_MODEL 6.1d table: +0.010 at 0.9%), i.e. up to +0.015 relative to BC-free particles. v8 already removes half of the coating part. The observed rise is about 0.03 per 1% BC, so BC explains at most about a third of it in v8 (up to half before the correction, and only if every core is concentric); the rest is something that covaries with BC (smoke organics).
    - Information: mr information fraction p10 / p50 / p90 = 0.61 / 0.80 / 0.88; response of mr to a uniform change of the truth 0.62 / 0.81 / 0.89. ln mi averaging-kernel diagonal 0.80 (473), 0.81 (532), 0.01 (671). Degrees of freedom for signal 7.3 / 8.5 / 10.1 of 24 state elements.
    - Draft product `output/POLNEPH_SEAC4RS_2013_cycles_draft_v8.nc` (`polneph-0.2-draft`): `<name>_info`, `<name>_prior_dominated`, `mi_ak`, `mr_level_ak`, `dfs`, `bc_volume_fraction`, `bc_source`. Flagged: mi / SSA / b_abs at 671 nm in 99.5% of cycles (4-8% at 473 / 532), mr in 1%, dV/dln r in 69% of cycles at 0.05 µm and 49-80% above 1.3 µm. `sph_fine` is no longer written; `sph_coarse` is written for 139 of 1589 cycles (information fraction ≥ 0.5).
    - `run.py` now pins BLAS to one thread per process (threaded OpenBLAS inside the worker pool made a flight more than 10× slower) and takes `POLARA_OUT=<subdir>`.

    v7 (2026-12-11): prior v2 (`run.PRIOR_V2`, `scripts/prior_table.py`): linear non-spherical fraction with fine 0 ± 0.15 and coarse 0.5 ± 0.5; mr channel-mean level 1.51 ± 0.05 (`POLARA_MR_LEVEL_SIGMA`); ln V mean a lognormal (r_v 0.18 µm, ln σ_g 0.7) scaled to the measured b_sca(532), σ 3 → 5 (coarse). The v1 fine-mode spheroids (SPHf 0.85) were a logit-prior artefact; under v2, fine SPH goes to 1 even with a near-flat shape prior. AMS closure: offset +0.018 (non-BB) / +0.040 (BB) at n_OA 1.50; closure needs n_OA 1.535. Coarse SPH: information fraction > 0.5 in only 8% of cycles (median coarse volume fraction 0.15 there). mr(532) information fraction (vs the level prior) p10/50/90 0.58/0.79/0.88.

    Volume prior check (2026-12-11, `POLARA_LNV=flat`, flights 0827 / 0906 / 0916, 541 cycles): the lognormal ln V prior mean of v2 against the flat one of v1, everything else as v7. Only the poorly measured edge bins change. Median d ln V (lognormal − flat) per bin:

    | r (µm) | 0.05 | 0.066 | 0.086-0.33 | 0.44-0.75 | 0.98 | 1.29 | 1.69 | 2.21 | 2.9 |
    |---|---|---|---|---|---|---|---|---|---|
    | d ln V | −0.98 | −0.06 | −0.02 to +0.06 | +0.15 to +0.21 | −0.02 | −0.30 | −0.98 | −1.86 | −3.6 |

    The flat prior pulled every unmeasured bin toward 1 µm³ cm⁻³, which made a rising tail above 1.3 µm (dV/dln r 0.3 → 0.76 at 2.9 µm) and doubled the 0.05 µm bin; the lognormal mean removes both. Coarse volume fraction 0.083 → 0.066, fine r_v +0.003 µm, r_eff +0.002 µm. mr(532) moves by ≤ 0.002 (rms), SSA by < 0.001, χ²/n by < 0.01. The ln V σ of the top bins is larger with the lognormal mean (2-3 against 1-2) because a small volume has a small Jacobian; the flat prior's tighter σ there came from its own invented volume.

    v6 (2026-12-11): polarized stray-light variance (`stray_pol_X`) and the sign fix of the unpolarized stray template (ERROR_MODEL 6.1b). mr investigation: ERROR_MODEL 6.1c. Draft product `output/POLNEPH_SEAC4RS_2013_cycles_draft_v6.nc`. Open decisions for Reed: fine-mode shape prior (−0.009 to −0.012 in mr) and the mr prior (mean 1.50 pulls mr down by about 0.01).

    v5 was the reference before v6: patterns rebuilt from v4 residuals (the v3-based set is kept as `data/patterns/seac4rs_from_v3.npz`). Draft product: `output/POLNEPH_SEAC4RS_2013_cycles_draft_v5.nc` (`python -m polara.export output/run_v5 <out.nc>`).

    The b correction removes most of the campaign-wide mr-loading correlation and improves the time correlation with GRASP.
  - Next: a direct per-group additive offset from clean-air and low-loading data with its own uncertainty (ERROR_MODEL 6.1f), to replace the dropped b(θ); confirm with LARGE which inlet the f(RH) nephelometers used and the f(RH) and chamber-RH uncertainties (placeholders 5% and 3% RH); patterns and noise for the humid cycles; ask Schwarz / Perring for the SEAC4RS SP2 mass distributions and coating (LEO) data, to replace the mixing-state bracket of ERROR_MODEL 6.1d; ASCENT integration (averaging cycles onto 60 s windows using `mr_level_ak`, netCDF group layout); DAQ-CA once the pair indices are found; LiNeph / FIREX-AQ; coated truths with noise in the synthetic closed loop (pull distributions).
- M4: retrieval on SEAC4RS flights; archive regression; timing.
- M5: Stage 2 error model (dissertation, 2019 JGR, residual analysis), laser-power term.
- M6: DAQ-CA; LiNeph/FIREX-AQ (added to V10 by re-export, after the ISARA part); alternative shape tables.
- M7: netCDF integration design with ASCENT-ACP.

## 12. Open items

- PI-Neph and PSAP inlet and size cut per platform. SEAC4RS and DC3: both on the LARGE shrouded diffuser inlet (dissertation Sect. 2.1.3); check the Clarke/HiCAS flag.
- Absolute scattering level: the green gain is within about 5% of the TSI; the per-flight additive offset (several Mm⁻¹) needs a pre-pass estimate (`ERROR_MODEL.md` Sect. 4).
- DAQ-CA tier (archive from pre-bugfix code rev 49; `ERROR_MODEL.md` Sect. 1b).
- The fine-mode shape set beyond the dust-tuned mixture (later).
