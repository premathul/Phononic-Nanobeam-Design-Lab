# Curved 4.2 K Ge taper: H43 sweep checkpoint 01

This is a partial raw archive, not a completed frequency sweep or a bandwidth claim. It contains matched straight and full 26-hole taper scattering matrices for [100] and [110] at 6.000 and 6.010 GHz. These are incident-power-normalized ideal elastic simulations, not measured electrical transmission.

Mesh: quadratic curved wall, H43 / 20 × 3 / rim40. Both launch directions are archived; the [100] versus [110] comparison concerns distinct crystal cuts, not interchange of source and receiver. The 6.000 GHz pair reproduced the separately archived H43 center benchmark for all geometry, cut and launch-side combinations within 10⁻⁸ incident power.

To replay the intended-mode transmission, total transmission, total reflection, channel conversion and signed contrast, install NumPy and run:

```bash
python replay_h43_archive_AP_pnc.py 6000000 6010000
```

Directory names are frequencies in kHz. Each `receipt.json` pins the model inputs and independent diagnostics; the consolidated replay JSON contains the raw and receipt SHA-256 values and separately recomputed powers. Mesh-convergence evidence exists separately in `../center_6GHz`. The 6.010 GHz checkpoint is a targeted sample; alone it does not locate the minimum or determine the linewidth.
