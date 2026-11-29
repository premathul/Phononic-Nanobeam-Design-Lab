# 6.000 GHz center: mesh and trace check at 4.2 K

Athul Prem | _AP_pnc

The curved-wall 26-hole model with the preselected extensional launch transmits **74.50%** of incident power into the intended [100] mode and **86.33%** into the corresponding [110] mode on the finest tested trace. Both clear the 50% intended-power criterion at this point. The ratio is just **0.640 dB**, compared with the provisional 10 dB target. Both directions of the 10× contrast inequality fail by a wide margin on all three tested discretizations. The successive [110]/[100] contrast values are 0.661, 0.643 and 0.640 dB.

[![Mesh check, both orientations and their matched straight references](six_GHz_mesh_AP_pnc.svg)](six_GHz_mesh_AP_pnc.svg)

The plot shows left incidence at one frequency, not a frequency overlay. Slight x offsets separate orientations visually. H43 uses a 43 nm interior target and 40 projected rim nodes; H34 uses 34 nm and 48 rim nodes. The H34 computations split solid parts of long sections without changing the beam length or any hole positions or diameters. The last step changes the common displacement trace from 20×3 to 22×4. The two 20×3 cases share the same phase-qualified prismatic straight controls; each 22×4 orientation has a newly computed matched control. The displayed points are calculated, not measured.

| Crystal orientation | Intended output | Other transmitted modes | Total transmitted | Total reflected |
| --- | ---: | ---: | ---: | ---: |
| [100] | 74.498% | 8.965% | 83.463% | 16.537% |
| [110] | 86.335% | 6.025% | 92.360% | 7.640% |

At the finest step, the additional [110] lead channel carries 4.464% reflected plus 3.064% transmitted of incident power. The analogous [100] total is about 1.76e−9 of the incident fraction. The complete power balance retains the extra channel. Dropping it only from the list of measured outputs would undercount T and R by the indicated amounts without changing the intended transmission amplitude; replacing it with a reflecting boundary is a different problem. On the H43 lead, the [100] launch and extra traces have opposite width-mirror parity while the [110] pair are both even; this is consistent with the difference in coupling. See the [mode and lead convergence table](../LEAD_CONVERGENCE_AP_pnc.md).

The calculation only tests this local center point for the specified launch, detection and ideal lossless model. The spatial perturbations tested are small relative to the contrast shortfall, but are not a rigorous continuum error bound. No single interval covering 5.9–6.1 GHz is supported by this result; narrower favorable bands and their limits require the separate frequency sweep. Reversed-launch intended transmission is included in the CSV as a reciprocity check, not another orientation. No calibrated device transmission or spin-lifetime inference follows.

The [CSV](six_GHz_mesh_and_power_AP_pnc.csv) includes both launch directions. The [arrays](six_GHz_S_AP_pnc.npz) retain full propagating complex S. The [receipt](six_GHz_receipt_AP_pnc.json) records array names, unit-flux channel indices and data digests. With Python, NumPy and Matplotlib installed, run `python replay_and_plot_AP_pnc.py` in this folder to recheck closure, regenerate the plotted observables and render the figure. This is numerical-observable replay, not reassembly of the FEM mesh.
