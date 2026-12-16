# FIREX-AQ 2019 (NASA DC-8): campaign notes

Added for V10 (2026-12-15). Config `configs/firexaq_2019_full.json`,
product `ISARA_FIREXAQ_2019_PM2_60s_V10.nc`. Evidence and scripts:
`processing_logs/firex_v10_20261215/` (local, not in git).

## Inputs

- Dry scattering 450/550/700 nm (LARGE TSI-3563), absorption 470/532/660
  nm (LARGE PSAP), gamma at 550 nm from 85% RH. Dry RH is stated only as
  below 40%; 20% is assumed (the inlet manifold, ahead of the drier, has a
  median of 21.5% in aerosol-loaded air).
- Size distribution: SMPS up to 0.105 um, unheated LAS (`LAScold`, 80 bins,
  ammonium sulfate calibration) above. The heated LAS and the NOAA UHSAS
  sit behind thermal denuders and are not used.
- Everything is archived at STP (273 K, 1013 hPa) and converted. Checks:
  LARGE's own factor agrees with ours to 0.2%; the value of one LAS count is
  constant (47.7) over F = 0.24-0.56 in undiluted air. The counting-noise
  test B1 of `campaign_intake.py` reads "ambient" here; it does not know the
  dilution system (factor up to 16), which varies with altitude.
- Cloud flag: CAPS (University of Vienna). Also carried: NOAA AOP extinction
  and absorption, AMS, SAGA filters and mist chamber, SP2, DLH, DACOM.

## What to know before using it

1. **Six flight days have no retrieval.** The LASCOLD R0 files of 08-26,
   08-29, 08-30 and 08-31 hold the bins of the heated LAS (their sum follows
   the heated count with r = 1.00 and is 6-8% of the unheated count); those
   of 07-16 and 09-03 have no bins. `merge.date_masks` removes the former.
2. **Effective nephelometer cut 2.25 um aerodynamic** (variant PM2). The
   header puts a 1 um cyclone upstream, the variable names say total; the
   sizers support neither (`impactor_note`).
3. **Absorption is the PSAP's.** It reads 0.80 of NOAA's photoacoustic at 532
   nm (746 windows; 0.94 undiluted, 0.71 diluted), so the retrieved
   imaginary index may be low by a similar factor. Modeled extinction is
   1.05 of NOAA's cavity ringdown (1992 windows, r 0.98).
4. **Kappa is slightly negative in dense smoke** because LARGE's gamma is,
   and it is missing where gamma is (45% of the retrieved windows).
5. **The sizers read low:** the median PSD amplitude is 1.22 (flight medians
   1.03-1.94; worst on 07-17, 07-22, 07-24 and 08-23).
6. **Plumes are shorter than the 60 s window.** Scattering varies by more
   than 30% (1-sigma) within a third of the windows, and an SMPS scan takes
   about 60 s.
