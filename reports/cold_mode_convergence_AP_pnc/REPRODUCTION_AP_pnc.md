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

## Replay the local frequency refinements

From this report directory, replay the off-grid pairs without adding them to the uniform grid:

```bash
set -e
export PYTHONPATH="$PWD/h43_sweep${PYTHONPATH:+:$PYTHONPATH}"
scratch=$(mktemp -d)
for spec in '6010 6007500 6012500' '6050 6047500 6052500'; do
  read -r center f0 f1 <<< "$spec"
  near="frequency_refinement/near$center"
  mkdir "$scratch/raw$center"
  for f in "$f0" "$f1"; do
    tar xzf "$near/H43_halfstep_${f}_AP_pnc.tar.gz" -C "$scratch/raw$center"
  done
  python "$near/replay_h43_halfstep_${center}_AP_pnc.py" "$near/leads" \
    "$scratch/raw$center/$f0" "$scratch/raw$center/$f1" > "$scratch/h43_$center.json"
  cmp "$scratch/h43_$center.json" "$near/H43_halfstep_${center}_replay_AP_pnc.json"
done
```

For the full H34 fine panel and its figure, use the same scratch directory:

```bash
near=frequency_refinement/near6010
mkdir "$scratch/rawfine"
for f in 6005000 6007500 6010000 6012500 6015000; do
  tar xzf "$near/H34_feature_${f}_AP_pnc.tar.gz" -C "$scratch/rawfine"
done
python "$near/replay_h34_feature_reconstructed_AP_pnc.py" "$near" \
  b737af3dc888eb8ce437025fc22fa0c53c6b2ea91d6a9c4561d99cb9eb51335d \
  85823e53a5246096826044c5b31d0b009b7eea1b8e68c123e963c30b25afec0b \
  "$scratch/rawfine/"{6005000,6007500,6010000,6012500,6015000} > "$scratch/h34_full.json"
cmp "$scratch/h34_full.json" "$near/H34_feature_5point_replay_AP_pnc.json"
python "$near/plot_near6010_AP_pnc.py" --out "$scratch/figure" \
  --baseline h43_sweep/{6005000,6010000,6015000} \
  --halfstep "$scratch/h43_6010.json" --h34 "$scratch/h34_full.json"
```

The section JSON receipts and the final matrices are archived; replay does not regenerate the large intermediate section matrices. The H34 reconstruction driver is separate from the raw-matrix replay.

The contrast-threshold figure is regenerated with:
```bash
python contrast_edge/plot_target_contrast_AP_pnc.py \
  h43_sweep/h43_sampled_targets_AP_pnc.csv \
  contrast_edge/H34_reconstructed_edge_replay_AP_pnc.json \
  --out "$scratch/figure"
```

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
