# Archived controls: channel count and mirror reflection

Athul Prem | _AP_pnc

These controls are independent of the new curved-wall 4.2 K sweep. Neither is a measured-device result or evidence of a continuous band.

## 6 GHz: a documented numerical 13/14 discrepancy

In the prior nominal-property model, the 16-by-2 transverse section had 14 positive-power SAFE channels at 6 GHz. The same guide discretized with 173.4375 nm axial cells supported just 13 positive-power discrete Bloch channels; 86.71875 nm and finer cells recovered 14. With identical fine exterior leads, the all-solid guide with a coarse central section reflected up to 98.6016% for the worst individual mode. A uniform fine reference was effectively reflection-free; the intermediate central axial size reflected at most 0.01411%. These are sampled controls without holes. They demonstrate that under-resolving the axial grid can masquerade as physically strong reflection. They do not establish which physical branch is the first to open as frequency increases in the new measured-constant model.

Pinned inputs: [discrete channel inventory](https://github.com/premathul/Phononic-Nanobeam-Design-Lab/blob/e92c9ec0fb5c66355837bfd6818bcad1e010ceba/reports/tapered_6GHz_fixed_launch_AP_pnc/blank_dispersion_AP_pnc.jsonl), [all-solid mismatch control](https://github.com/premathul/Phononic-Nanobeam-Design-Lab/blob/e92c9ec0fb5c66355837bfd6818bcad1e010ceba/reports/tapered_6GHz_fixed_launch_AP_pnc/discrete_blank_AP_pnc.jsonl).

## 1 GHz: separate periodic-mirror control

In the archived lossless nominal-Ge, 100 nm periodic mirror, the converted reflection channel between the third and fifth propagating branches by absolute wavenumber increased from 0.8476% at one period to 37.2102% at eight periods, for either of the two fixed pure launches. At eight periods, the respective same-branch reflected powers were 1.1599% and 0.0040%. The whole cell and modal basis were held fixed as cell count changed. The response is reflection into another mode, not absorption; other symmetry classes provide propagating Bloch pairs. The numerical conclusion is mode selective at 1 GHz, not a complete bandgap, calibrated attenuation or a 4.2 K tapered-device result.

Pinned inputs and replay: [mode-exchange report](https://github.com/premathul/Phononic-Nanobeam-Design-Lab/tree/e92c9ec0fb5c66355837bfd6818bcad1e010ceba/reports/mirror_mode_exchange_AP_pnc), [reflection figure](https://github.com/premathul/Phononic-Nanobeam-Design-Lab/blob/e92c9ec0fb5c66355837bfd6818bcad1e010ceba/reports/mirror_mode_exchange_AP_pnc/mirror_mode_exchange_AP_pnc.svg), [source CSV](https://github.com/premathul/Phononic-Nanobeam-Design-Lab/blob/e92c9ec0fb5c66355837bfd6818bcad1e010ceba/reports/mirror_mode_exchange_AP_pnc/reflection_AP_pnc.csv).
