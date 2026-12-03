# Mode-resolved GHz phonon scattering in a curved-hole germanium nanobeam at 4.2 K

Athul Prem | Computational results and numerical validation

> Computational study. No fabricated-device measurements or absolute electrical-to-acoustic efficiency claims are included.

## Figures and numerical records

- [Three-panel orientation and straight-control overlay (PDF)](h43_sweep/h43_three_power_panels_AP_pnc.pdf) · [PNG](h43_sweep/h43_three_power_panels_preview_AP_pnc.png) · [sampled powers](h43_sweep/h43_sampled_power_AP_pnc.csv.gz) · [target-window classifications](h43_sweep/h43_sampled_targets_AP_pnc.csv)
- [Mode-convergence report](LEAD_CONVERGENCE_AP_pnc.md) · [cutoff table](lead_cutoff_convergence_AP_pnc.csv) · [6.000 GHz refinement](center_6GHz/) · [geometry schematic](geometry/cold_taper_geometry_AP_pnc.pdf)
- [Threshold bracket and contrast plot](contrast_edge/target_contrast_AP_pnc.pdf) · [6.050 GHz frequency refinement](frequency_refinement/near6050/H43_near6050_powers_AP_pnc.csv) · [6.010 GHz five-point refinement (PDF)](frequency_refinement/near6010/near6010_mesh_comparison_AP_pnc.pdf) · [reproduction guide](REPRODUCTION_AP_pnc.md)

## Abstract

We compute elastic phonon scattering for a suspended 26-hole Ge taper at 4.2 K. At 6.000 GHz the finer model transmits 74.50% and 86.33% of incident power into the selected output mode for [100] and [110], respectively. The 0.64 dB contrast fails the 10 dB design target despite passing the 50% intended-power target. Six of 41 baseline samples meet both targets within 5.9–6.1 GHz; the data reject an advantage throughout the requested window, and the six samples do not certify uninterrupted passing bandwidth. The power balance distinguishes reflected and forward-converted channels, including at a sharp [100] feature around 6.010 GHz. This is a lossless computation of two distinct crystal cuts, not a demonstration of isolation or fabricated-device performance.

![Mode-resolved power: both taper cuts and both matched straight beams](h43_sweep/h43_three_power_panels_preview_AP_pnc.png)

**Figure 1.** Mode-resolved sweep for the tracked left launch. (a) Intended-mode transmission. (b) All propagating transmission. (c) All propagating reflection. Circles and squares show the sampled [100] and [110] cuts, respectively; their matched straight references are independent and overlap at this figure scale. The shaded region is the 5.9–6.1 GHz design window. Lines connect samples as visual guides, not interpolated results.

## Model and observables

The traction-free taper is 16.650 µm long, 1.000 µm wide, and 0.100 µm thick, with 26 centered cylindrical through-holes, 250–275 nm in diameter. The [001] direction is through thickness. The rotated bulk Ge stiffness at 4.2 K is computed from cubic constants C11 = 132.57 GPa, C12 = 49.79 GPa and C44 = 68.65 GPa; density is 5340.2 kg m⁻³ ([Swyt, COO-623-167, Tables 6 and 24](https://www.osti.gov/servlets/purl/4700028)). Quadratic tetrahedral geometry conforms to the cylindrical sidewalls via projection of the sidewall-edge midpoints, preserving the section traces. Interior unknowns are condensed and section traces are joined. Propagating and evanescent solutions implement outgoing boundary conditions; evanescent modes are not counted as far-field channels.

For each cut the straight reference preserves the end planes, cross section and lead operators. The incident branch is a single power-normalized extensional lead mode; reciprocal modes and frequency continuation are matched by displacement mass overlap rather than fixed eigenvalue index. The power observables are intended transmission P, total propagating transmission T, and total propagating reflection R. The converted forward component is T − P, and T + R = 1 in the lossless model. The signed crystal-cut contrast is 10 log₁₀(P110/P100). Interchanging source and detector within a cut tests reciprocity instead of orientation.

## Lead convergence

On 20 × 3, 22 × 4 and 24 × 5 quadratic transverse sections, the [100] cutoff estimates are 5.378319, 5.378268 and 5.378234 GHz (13→14 per direction); [110] estimates are 5.568557, 5.568388 and 5.568276 GHz (14→15). The last transverse shifts, 34.1 and 111.6 kHz, are distinct from the 10 kHz within-mesh sign-check spacing, which is not a continuum uncertainty bound. A separate historical 13-versus-14 count arose from axial under-resolution at fixed frequency.

At 6.000 GHz the H34/22×4 intended/T/R powers are 74.4977%/83.4629%/16.5371% in [100] and 86.3345%/92.3597%/7.6403% in [110]. The new [110] propagating branch carries 3.0637% transmitted plus 4.4639% reflected; the corresponding [100] sum is about 1.76 × 10⁻⁹ of incident power. A deliberately omitted propagating channel is only a diagnostic, not a basis for production scattering.

## Paired sweep and failure of the design target

We evaluate 81 paired frequencies from 5.800 through 6.200 GHz at 5 MHz spacing. All 324 straight-reference launches are independently calculated. Their largest intended-power defect is 3.14 × 10⁻¹³, and their largest reflected power is 1.27 × 10⁻¹³. The largest entrywise channel-power reciprocity discrepancy is 2.03 × 10⁻¹²; this does not certify coherent phases across the sweep.

[110] delivers 84.454–88.289% intended power over the 41 target samples. Both thresholds pass at the six samples from 5.900 to 5.925 GHz. Thirty-four of the 35 failures cannot be remedied by increasing [110] intended power alone even to unity while holding [100] fixed. On H34/20×3 the 5.927 and 5.928 GHz samples give contrasts +10.2130 and +9.9112 dB; on H34/22×4 the values are +10.1805 and +9.8797 dB. The signed margins P110 − 10P100 on the finer section are +0.034565 and −0.023859. Both meshes thus identify the same discrete 1 MHz pass/fail bracket, not a unique crossing or continuity certificate.

![Sampled orientation contrast and fine-mesh edge bracket](contrast_edge/target_contrast_AP_pnc.png)

**Figure 2.** The marker-based classification of the baseline compares both intended power and contrast. The fine-mesh inset brackets a pass/fail change between 5.927 and 5.928 GHz; the shaded strip is not a certified passing interval.

Substituting total T for P changes the count from six to five in each launch direction, because at 5.925 GHz the intended contrast is +11.1472 dB while total contrast is +9.8588 dB for left launch (+9.8605 dB right). The intended share conditional on transmission is 92.895% for [110] and 69.047% for [100], explaining the discrepancy. At a distinct 6.135 GHz sample outside the target window, [110] transmits 0.932 percentage points more in total but 0.631 fewer into the intended mode than [100]; the excess forward-converted power is 1.562 points. That single example does not establish a mesh-converged crossover.

## Local features

At 6.010 GHz on H43, the [100] intended power is 64.0678%. The 6.0075 and 6.0125 GHz shoulders give 71.3914% and 85.0244%, so the dip relative to their mean is 14.140 points: 6.842 points more reflection and 7.298 points more forward conversion. The corresponding mean-shoulder result on the 5 MHz grid is 14.000 points, split as 6.598 points reflected and 7.402 converted.

On H34/22×4 the same inner three points give 71.2396%, 64.9283%, and 84.8963% [100] intended power. The center remains below both shoulders. Its mean-shoulder deficit is 13.1396 percentage points, split into 5.6842 points reflected and 7.4555 points forward-converted. [110] intended remains 86.5612–86.6413% across these three points. Refinement changes the center depth by 0.8605 percentage points and the shoulder-mean deficit by 1.0004 points; both meshes retain the mixed reflection/conversion interpretation.

On the complete five-point grid, the [100] intended power falls from 73.8475% at 6.005 to 64.9283% at 6.010 GHz, recovers to 84.8963% at 6.0125 GHz, and then falls slightly to 82.5789% at 6.015 GHz on H34/22×4. Across the five jointly sampled frequencies, the largest mesh-configuration difference is 0.861 percentage points in [100] intended power and 0.0080 points in [110] intended power. H34 changes both the body and lead configurations, so these differences cannot be assigned to either alone. Relative to the outer ±5 MHz H34 shoulders, the same center deficit is 13.2849 points, split into 5.6314 reflected and 7.6535 forward-converted. These are sampled features, not a measured or inferred linewidth, pole location, or proof against narrower unsampled structure.

![Paired mesh and frequency refinement near 6.010 GHz](frequency_refinement/near6010/near6010_mesh_comparison_AP_pnc.png)

**Figure 3.** On the common five-point grid, (a) shows intended power for both orientations and (b) separates reflected and forward-converted power for [100]. H43 / 20 × 3 and H34 / 22 × 4 curves use identical tracked mode definitions and are joined only as visual guides. The [110] curves nearly coincide. Both launch sides and straight controls are available in the [numerical table](frequency_refinement/near6010/near6010_mesh_comparison_AP_pnc.csv).

At 6.0475/6.0500/6.0525 GHz, [100] intended powers are 82.9276%/79.1510%/78.1785%. The center is not a sampled local minimum on the 2.5 MHz grid, so the earlier 5 MHz dip does not establish a distinct resonance at 6.050 GHz.

## Spatial diagnostic at the [100] notch

A [three-sample axial field check](spatial_field_AP_pnc/README_AP_pnc.md) separates the notch's transport signature from central storage. At 6.010 GHz, both H43 and H34 place the largest section-averaged energy density approximately 4 µm from the center. The central 1 µm holds only 2.84% and 2.52% of patterned-beam energy, respectively. On H34, moving from 6.015 to 6.010 GHz raises total stored energy per incident power by 2.91× but the central integral by only 1.46%. The [plotted profile](spatial_field_AP_pnc/comparison_mesh_AP_pnc.png) therefore does not support identifying this driven feature as a centrally localized cavity under the tested launch. The peak amplitude is mesh-sensitive, and this diagnostic neither identifies all cavity poles nor evaluates qubit coupling.

## 6.000 GHz: sensitivity to returning power from the extra lead modes

A [replay with the complete scattering matrix](extra_channel_passive_return_AP_pnc/README_AP_pnc.md) changes the extra-channel terminations while leaving the retained ports and finite-element model fixed. Independent passive return for either cut, even allowing coupling between the extra ports, cannot raise [110]/[100] intended-power contrast above 1.232 dB at 6.000 GHz on H43. This is a termination-sensitivity diagnostic, not a replay of a historical truncated radiation basis. An [81-frequency replay](extra_channel_passive_return_AP_pnc/sampled_load_screen_AP_pnc.csv) rules out rescue at 34 of 35 failing H43 target samples under this load class. The one marginal exception, 5.930 GHz, also falls short on the finer H34/22×4 mesh (maximum 9.801 dB). This result is pointwise, not a continuum bandwidth or mesh-error bound.

## Separate 1 GHz mirror control

A [distinct matched study with nominal cubic Ge](https://github.com/premathul/Phononic-Nanobeam-Design-Lab/tree/e92c9ec0fb5c66355837bfd6818bcad1e010ceba/reports/mirror_mode_exchange_AP_pnc) shows that adding cells from one to eight increases power in an exchanged reflected branch from 0.8476% to 37.2102%. The two branches are ranks 3 and 5 by signed-direction wavenumber magnitude. This is fixed-mesh, mode-selective reflection, not absorption, a complete bandgap, or part of the 4.2 K taper data.

## Prior work and experimental limits

[Chen et al., Nat. Commun. 14, 7594 (2023)](https://doi.org/10.1038/s41467-023-43393-x) report cryogenic phononic transport and time-gated electrical readout on GaP/ZnO. [Madiot et al., Phys. Rev. Lett. 130, 106903 (2023)](https://doi.org/10.1103/PhysRevLett.130.106903) demonstrate an integrated silicon platform near 6.8 GHz. Neither calibrates absolute mode power in this Ge geometry. The two-cut comparison is not source reversal in a single sample; see [Maznev, Every and Wright, Wave Motion 50, 776–784 (2013)](https://doi.org/10.1016/j.wavemoti.2013.02.006) for reciprocal power-normalized ports.

Before a fabricated-device claim, model the as-built stack, supports and transducers. An initial measurement is low-power complex S₂₁ near 4 K for patterned and straight devices with identical transducers and independently measured direct electrical feedthrough. This compares relative spectra; absolute acoustic efficiency needs transducer calibration, and spin-relaxation improvement needs a direct T₁ measurement. For the next mask, suppress [100] intended transmission without materially sacrificing [110] intended delivery rather than interpreting total transmission as the selected-mode signal.
