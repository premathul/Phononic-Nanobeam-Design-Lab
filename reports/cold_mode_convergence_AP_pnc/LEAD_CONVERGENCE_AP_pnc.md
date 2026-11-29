# 4.2 K Ge lead channel convergence

Athul Prem | _AP_pnc

**Scope.** This is a semi-analytical finite-element (SAFE) calculation on the uniform leads only. The lossless rectangular bulk-Ge section is 1 µm wide and 100 nm thick, with free lateral surfaces. The two rows of orientations are different crystal rotations relative to the same beam, not a reversal of the source. The material input is C11 = 132.57 GPa, C12 = 49.79 GPa, C44 = 68.65 GPa, and ρ = 5340.2 kg/m³, from [Swyt, COO-623-167, Tables 6 and 24](https://www.osti.gov/servlets/purl/4700028). The values describe a bulk material model, not an as-fabricated beam.

| Orientation | 20 × 3 P2 trace | 22 × 4 P2 trace | 24 × 5 P2 trace | Propagating per direction below → above the opening |
| --- | ---: | ---: | ---: | ---: |
| [100] | 5.378319 GHz | 5.378268 GHz | 5.378234 GHz | 13 → 14 |
| [110] | 5.568557 GHz | 5.568388 GHz | 5.568276 GHz | 14 → 15 |

The table reports the zero-axial-wavenumber transverse eigenfrequency on each discrete mesh. The [numerical mode-convergence table](lead_cutoff_convergence_AP_pnc.csv) records independent signed-power checks roughly 5 kHz below and above each root. These 10 kHz brackets are checks on the discrete lead, not uncertainty estimates for continuum Ge. The change from 22 × 4 to 24 × 5 is 34.1 kHz for [100] and 111.6 kHz for [110]. All three lead meshes reproduce 14 and 15 channels per direction, respectively, at 5.8, 6.0 and 6.2 GHz. The 20 × 3 grid also gives those counts at every 25 MHz sample spanning the interval; that does not by itself exclude an unsampled turning point.

The cutoff eigenvectors were followed by transverse displacement mass overlap, with the signed axial-power classification and time-reversed partner evaluated independently. At 6 GHz the added branches have k = 2.77283 and 3.05681 µm⁻¹ and energy velocities about 2000 and 1654 m/s. A separately fixed incident branch is the continuation of the long-wave extensional mode. On the [100] trace its zero-based sorted rank changes between 7 and 8 in the 25 MHz inventory, so ranking alone is not a valid identity. See the [tracked-mode data](H43_tracked_modes_AP_pnc.csv).

At 6 GHz the 20 × 3 and 22 × 4 trace comparison gives normalized positive-power overlaps above 0.9999986 for both tracked branches in both orientations. The common refinement of the two affine P2 triangulations integrates mixed mass products using positive 3 × 3 Duffy quadrature; it recovers both native self Grams within 3.0e−15 relative. A related common-refinement method is described by [Farrell and Maddison (2011)](https://doi.org/10.1016/j.cma.2010.07.015). Details are in [100 trace replay](cross_mesh_0_AP_pnc.json) and [110 trace replay](cross_mesh_45_AP_pnc.json).

These lead openings are separate from the older [axial-discretization 13/14 mismatch and 1 GHz mirror controls](ARCHIVED_CONTROLS_AP_pnc.md). This table does not claim patterned-beam mesh convergence or a continuous performance interval. The tapered-device response and the effect of including the added channel are checked separately.
