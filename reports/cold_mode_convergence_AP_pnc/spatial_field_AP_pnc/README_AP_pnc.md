# Check whether the [100] 6.010 GHz transmission feature stores energy in the central defect

This is a driven field diagnostic, not an eigenmode or a qubit simulation. It uses the published 26-hole curved Ge model, measured 4.2 K material inputs, and unit incident power in the left extensional lead mode. H43 and H34 denote two coupled mesh/port discretizations. The three archived samples are H43 and H34 at 6.010 GHz, and H34 at 6.015 GHz. Each uses its own straight semi-analytical finite-element (SAFE) pure-mode reference. The straight traces differ by less than 0.02% and overlap at plotting resolution.

| Quantity | H43, 6.010 GHz | H34, 6.010 GHz | H34, 6.015 GHz |
|:---|---:|---:|---:|
| Total patterned U/P (ns) | 19.6915 | 22.3435 | 7.6895 |
| Matched straight U/P (ns) | 5.6714 | 5.6718 | 5.6724 |
| U/P in central ±0.5 µm (ns) | 0.55953 | 0.56196 | 0.55388 |
| Share of patterned energy in central ±0.5 µm | 2.84% | 2.52% | 7.20% |
| Center-to-immediate-shoulder energy-density ratio | 1.0223 | 1.0159 | 1.0361 |

Straight-beam central U/P is about 0.3406 ns, or 6.01% of its total. The center is therefore above the straight reference, but it changes only 1.46% from flank to notch on H34, while the total energy increases by about 2.91×. Both notch meshes put their largest section-averaged energy density in the same interval (−4.225 to −3.675 µm from center); its density is 7.39–8.43× straight. The two notch meshes differ by about 13% in total energy (relative to H43), so this is qualitative spatial agreement, not convergence of the peak amplitude. The central integral differs by less than 0.5%.

The evidence does not support assigning this particular driven transmission feature to central energy localization under this launch. It does not exclude a cavity pole or localization at another frequency, excitation, or geometry. It does not measure Q or strain sampled by the qubit, and provides no evidence of fabricated-device behavior or spin-state contrast.

## Numerical and provenance details

1. At each sample, the retained port state sets the boundary displacement, unrolled through the assembled 3D sections. The interior complex displacement is then recovered with `(K − ω²M)ᵢᵢ uᵢ = −(K − ω²M)ᵢᵦ uᵦ`.
2. CSV rows give kinetic and elastic strain energy separately, normalized to unit incident power. With peak phasors, their sum is `(u†Ku + ω²u†Mu)/4`. The figure divides that section integral by section length. A nanosecond here is a stored-energy/incident-power unit, not a fitted lifetime, group delay, or impulse-response time.
3. The center uses the two bins with edges from −0.5 to +0.5 µm; the adjacent shoulders use −1.005 to −0.5 and +0.5 to +1.005 µm. Right and left positions are physical beam coordinates. The first and last bins differ between mesh partitions; the central and shoulder boundaries agree.
4. Across the three runs, archived modal power-vector errors are at most 1.01×10⁻¹² and interface traction mismatch at most 1.44×10⁻¹². The H43 notch also matches its sealed complex propagating scattering column to 5.33×10⁻¹² in the same modal gauge. Independent recomputation of both central-frequency field archives from the saved K/M and displacement vectors agrees with all CSV energy entries to 1.24×10⁻¹⁴ ns.
5. The plots, numeric rows, field receipts and original generating sources are included here. The solver source and logs are a provenance record; rerunning the field recovery requires the frozen transport source bundle and its original workspace layout, with large intermediate operators and vectors not checked into the repository. The lightweight plot replay below needs only the included CSVs and receipts.

Run `python reproduce_axial_figure_AP_pnc.py` from this folder with NumPy and Matplotlib. The exact rendering bytes may depend on Matplotlib and fonts.
