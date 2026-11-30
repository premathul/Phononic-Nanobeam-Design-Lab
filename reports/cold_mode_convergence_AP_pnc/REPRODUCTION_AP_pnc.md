# Reproduction: cold Ge taper

Two levels of reproduction are provided. **Raw-matrix replay** recomputes the reported observables from the checked numerical scattering arrays, without recomputing the mesh. **FEM reconstruction** starts from the archived geometry and solver source; a new floating-point run can differ in bytes, so compare and report numerical observables and controls. The matrices describe the discrete lossless 4.2 K Ge model, not a measurement.

## Independent replay from a checkout

In the directory containing this README, use Python 3.12, NumPy 2.3.5 and, for plotting, Matplotlib 3.10.8. The 162 files of the 81-frequency paired sweep are enumerated in [the archive manifest](h43_sweep/H43_baseline_archive_manifest_AP_pnc.csv). Files in the earlier checkpoint subdirectories are part of the same grid. Use Bash from this report directory:

```bash
set -e
cd h43_sweep
points=([0-9]*/ checkpoint[0-9][0-9]/[0-9]*/)
python replay_h43_archive_AP_pnc.py "${points[@]}" > baseline_replay_AP_pnc.json
python replay_straight_track_AP_pnc.py H43_paired_5MHz_lead_track_AP_pnc.csv "${points[@]}"
python replay_h43_block_power_AP_pnc.py "${points[@]}"
python plot_h43_sweep_AP_pnc.py --out reproduced_AP_pnc . checkpoint[0-9][0-9]/
```

The replayer checks raw hashes, mode count, power balance, power reciprocity of the intended branch and all straight launches. The independently generated matrix-block replay tests power reciprocity across all represented channels, not coherent phase reciprocity. All points are discrete samples. Reproduction of a plot is not independent replication of the physical model.

The 6.0075 and 6.0125 GHz H43 refinements, which are kept out of the baseline, are in [the near-6.010 GHz folder](frequency_refinement/near6010/). Unpack both tarballs into one empty scratch directory; run the folder's `replay_h43_halfstep_6010_AP_pnc.py` with its `leads` directory and the two extracted frequency directories as arguments. Add the sweep directory to `PYTHONPATH` for the shared replayer. The independent edge reconstruction is in [contrast_edge](contrast_edge/). Its original meshes and independently reconstructed meshes are not asserted to be byte identical.

## Reconstructing the FEM inputs

The [source bundle](cold_fem_source_AP_pnc.tar.gz) contains the exact driver, geometry, finite-element dependencies written for this project, and small reference inputs. Extract into an empty directory and check `sha256sum -c SHA256SUMS_AP_pnc.txt` there before running. Preserve the paths in the archive. This archive does not bundle system libraries. The verified numerical environment used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, scikit-fem 12.0.2, and a Gmsh 4.15.2 Python wrapper bound to the **native** libgmsh 4.13.1. The included native smoke receipt records its SHA-256, options, geometry and Jacobian checks. A newer native Gmsh version can generate a different topology even with identical wrapper settings.

With these dependencies installed, set the module paths from the root of the extracted archive:
```bash
export PYTHONPATH="$PWD/pnc_recovery/model/src:$PWD/pnc_recovery/pinned"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python .pnc_rehydrate/lead_reconstruction/rebuild_uniform_AP_pnc.py
cd .pnc_rehydrate/taper_recovery
python mei_restore_track_v3_AP_pnc.py
python mei_restore_dense_v3_AP_pnc.py 5900000
```
The control point argument is in kHz. The full body solves are much heavier than replay: run unique designated frequencies in a single writer per checkpoint directory, keep memory and wall-time headroom, and retain the receipts. V2 provenance for the two designated baseline points is preserved. The native H34 feature driver uses the H34 preflight lead manifests and the independently reconstructed 5.925 GHz control. Place the verified edge inputs in the expected relative location or regenerate that anchor before calling the feature driver. For the distinct 1 GHz study use its own archive rather than these scripts.
