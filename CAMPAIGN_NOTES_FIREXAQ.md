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
3. **Absorption is the PSAP's, which is taken as the better measurement**
   (photoacoustic absorption is hard to make on an aircraft). For the record,
   the PSAP reads 0.80 of NOAA's photoacoustic at 532 nm (746 windows; 0.94
   undiluted, 0.71 diluted). The cause of the difference, and of its change
   with dilution, is not known; it is not read as a low bias of the PSAP or
   of the imaginary index. Modeled extinction is 1.05 of NOAA's cavity
   ringdown (1992 windows, r 0.98).
4. **Kappa is negative in 64% of the windows that have one** (1289 of 2337;
   the rest lack LARGE's gamma): 0.33-0.46 of them below 50 Mm-1 of dry
   scattering, 0.83-0.99 above. Wet and ambient products exist only for the
   non-negative ones. LARGE's gamma550 follows the AMS inorganic fraction as
   on SEAC4RS and KORUS-AQ (slope 0.54 against 0.63 and 0.59, r 0.75) but
   from a lower level (intercept -0.09 against -0.03 and +0.14). NOAA's
   humidified extinction (AOP, 664 nm, PM2.5) is higher at every composition
   by 0.13-0.37 and close to KORUS-AQ. Which is right is open. LARGE's
   gamma700 is below gamma550 on 15 of 16 flights, where Mie puts it about
   8% above and KORUS-AQ has it above on 21 of 22. Where gamma550 exceeds
   0.05 the difference is -0.04 instead of +0.01, worth 5-11% or 2-3 Mm-1 of
   the humidified 700 nm scattering. On matched seconds the two correlate
   with r 0.78 (0.94 above 200 Mm-1); compare them on the same seconds, or
   r drops to 0.52. The wavelength itself explains at most 0.03 of the gap
   to the AOP (`processing_logs/firex_gamma_20261217/`, local).
5. **The sizers read low:** the median PSD amplitude is 1.22 (flight medians
   1.03-1.94; worst on 07-17, 07-22, 07-24 and 08-23).
6. **Plumes are shorter than the 60 s window.** Scattering varies by more
   than 30% (1-sigma) within a third of the windows, and an SMPS scan takes
   about 60 s.
