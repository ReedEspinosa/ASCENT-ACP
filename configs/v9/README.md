# V9 configs

The nine configs as they produced the V9 files (2026-12-12), with the one
setting that V10 changed by default made explicit:
`isara.kappa_dry_reference = "zero"` (the measured dry state taken as free
of water in the kappa fit). Use them to re-export a V9 file from its bundle:

    python -m ASCENT_ACP.run --config configs/v9/<campaign>_full.json --from-stage export

The configs one level up are at V10 and fit kappa with the dry reference at
the nephelometer RH (`V9_AMBIENT_BASIS_PLAN.md` Sect. 8.5).
