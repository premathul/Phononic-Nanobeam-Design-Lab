# Sampled 10 dB contrast edge near 5.93 GHz

Author: Athul Prem | _AP_pnc

This packet validates four discrete frequencies of the ideal 4.2 K, 26-hole Ge taper. The orientation comparison uses physically distinct [100] and [110] crystals; it is not a source/receiver swap. The intended output is the mode matched by its lead trace. The two orientations each use a matched uniform reference.

| Frequency (GHz) | Section resolution / port | [100] intended | [110] intended | [110]/[100] (dB) |
| --- | --- | ---: | ---: | ---: |
| 5.925 | H34 / 22×4 | 0.070433 | 0.848091 | 10.807 |
| 5.927 | H34 / 20×3 | 0.080826 | 0.848897 | 10.213 |
| 5.928 | H34 / 20×3 | 0.086686 | 0.849311 | 9.911 |
| 5.930 | H34 / 22×4 | 0.099879 | 0.850167 | 9.300 |

The two interior samples have opposite contrast verdicts on the same numerical model, and the two outer samples have opposite verdicts on the refined transverse model. There is no inference of a unique crossing, an exact band edge, a continuous passband, or a fabricated-device result. The complete 5.8–6.2 GHz sweep and refinements are not represented by this packet.

Use `python replay_edge_AP_pnc.py` from this directory (Python and NumPy). It recomputes the intended and total transmitted and reflected powers from the flux-normalized complex S matrices, for both incident sides and the two controls, and tests the contrast verdicts. The raw mode order is outgoing left/right and incoming left/right; the left-launch source/detector use the same tracked positive-direction index, and the right-launch pair use the corresponding negative-direction index. Refined-table manifests also preserve the hashes of the geometry and original section receipts; this small packet does not reassemble the finite-element body matrices.
