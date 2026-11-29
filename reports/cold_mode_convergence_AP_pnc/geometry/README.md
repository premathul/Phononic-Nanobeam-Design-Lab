# Modeled geometry at 4.2 K

![The modeled 26-hole taper and matched straight reference](cold_taper_geometry_AP_pnc.svg)

**Figure.** Top views of (a) the modeled 26-hole suspended Ge taper and (b) its matched straight reference; both are 16.650 µm long, 1.00 µm wide, and 100 nm thick. Both top views are drawn with equal spatial scales. (c) The nominal diameter of each hole as a function of its axial position. Colors preserve the region labels in the original geometry input; those labels do not define different material regions. The panels represent the modeled geometry, not a fabricated device, measured micrograph, or simulated field. The quadratic wall mesh and its numerical checks are separate from this schematic.

The plotter checks the SHA-256 of the [archived geometry CSV](../../../data/geometry/hole_geometry_derived_AP_pnc.csv) against the same pin used to reconstruct the tapered FEM sequence. Regenerate from the repository root with Python, NumPy, and Matplotlib:

```sh
python reports/cold_mode_convergence_AP_pnc/geometry/mei_plot_geometry_AP_pnc.py data/geometry/hole_geometry_derived_AP_pnc.csv reports/cold_mode_convergence_AP_pnc/geometry/cold_taper_geometry_AP_pnc
```

[SVG](cold_taper_geometry_AP_pnc.svg) · [PDF](cold_taper_geometry_AP_pnc.pdf) · [PNG](cold_taper_geometry_AP_pnc.png) · [Input and output checksums](cold_taper_geometry_AP_pnc-receipt.json)
