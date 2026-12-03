# Extra lead channel: passive-return sensitivity at 6.000 GHz

This single-frequency follow-up uses the matched H43 curved, 26-hole, 4.2 K Ge calculation and the same power-normalized extensional input and detector for each crystal cut. Both physical crystal cuts and both sides are retained. The [matched baseline report](../GE_TAPER_4K_AP_pnc.md) is the primary result. The stored scattering packet reconstructs the H43 baseline from 15 paired section matrices and rechecks both concatenation orders, the published center powers, and the matched straight references.

| Crystal cut | Matched intended power | Attainable intended power with passive return |
| --- | ---: | ---: |
| [100] | 74.1393% | 74.1393–74.1393% at shown precision |
| [110] | 86.3288% | 53.9825–98.4442% |

The signed [110]/[100] contrast is bounded by −1.3780 to +1.2315 dB, rounded outward. Even if each cut is allowed a separately optimized passive return, 10 dB at the center cannot be recovered in this model. This check does not establish the behavior of a historical solver with a deleted radiation basis, a real transducer interface, an acoustic pole, or a continuous band.

## Reproduce

From this directory, run `python passive_coupled_bound_AP_pnc.py 6000000` with Python and NumPy. Compare the resulting JSON to [the verified receipt](center_coupled_passive_bound_AP_pnc.json). The script verifies the raw matrix checksum against [the matched reconstruction receipt](6000000/receipt.json), checks full unitarity, and constructs explicit endpoint returns with retained plus absorbed flux checks. This is a post-processing replay of stored matrices, not a fresh finite-element solution.

Partition the propagating ports into retained and extra channels. Let the incoming extra amplitudes be a, the outgoing extra amplitudes b = v + H a, and the measured amplitude t + u a. A linear passive return a = G b with operator norm at most one can realize a value of a if and only if ||a|| ≤ ||v + H a||. Necessity follows from contractivity, and sufficiency follows by taking G = a b†/||b||² (taking G = 0 if b = 0). With Q = I − H†H positive definite, completing the square turns the inequality into an ellipsoid; its complex-linear image under t + u a is a disc. The nearest and farthest distances of that disc from zero give the power extremes after squaring. The extremizing contractions may differ by launch and cut. No assumption about consistency of a return across frequency is made.

The independent solve for the endpoints uses the outgoing-wave unknowns rather than the ellipsoid coordinates; the maximum retained-plus-absorbed flux defect at this frequency is below 2.42 × 10⁻¹¹. The [100] minimum differs from its matched value by less than 7 × 10⁻⁹ in absolute power fraction. This numerical tolerance is not a discretization-error or experimental-interface bound.

## Sweep-wide sampled check

The same passive-return envelope was replayed against **all 81** sealed H43
paired matrices (5.80–6.20 GHz, 5 MHz) and both launch directions. The [point
table](sampled_load_screen_AP_pnc.csv) reports signed intended-power contrast
[110]/[100] and the [110] intended-power range. Each endpoint is pointwise;
it need not be produced by one load at every frequency or by the same load
for both cuts. Infinite contrast bounds encode a zero attainable denominator
or numerator, not a divergent physical signal.

Within 5.9–6.1 GHz the six matched-passing samples remain passing for every
allowed return at H43/20×3. At 34 of the 35 matched-failing samples the 10 dB
target is impossible for all allowed returns; the largest upper bound in
that group is 8.71525 dB at 5.935 GHz. The sole H43 exception is 5.930 GHz
(9.03576–10.09485 dB). Using the independent H34/22×4 matrices at that point,
the range is 8.74276–9.80093 dB and [110] intended power remains
74.7737–95.4038%. Thus even the most favorable passive load on the extra
channel does not rescue this refined point. The 0.19907 dB margin is a
discrete-model result, not a continuum error bound.

These are sampled ideal-planar-lead termination checks, not a continuous
band, a fabricated-device result, or a reconstruction of historical modal
truncation. The fully matched matrices remain the physical baseline.
The worst retained-plus-absorbed flux defect at the reconstructed endpoints
was below 6.10e-9 for H43 and 2.55e-11 at the H34 holdout.

Replay from the repository root (Python 3 + NumPy), and compare numerically
with the committed CSV; last digits can differ by BLAS implementation:

```sh
python3 reports/cold_mode_convergence_AP_pnc/extra_channel_passive_return_AP_pnc/replay_sampled_load_screen_AP_pnc.py > /tmp/sampled_load_screen_AP_pnc.csv
```
