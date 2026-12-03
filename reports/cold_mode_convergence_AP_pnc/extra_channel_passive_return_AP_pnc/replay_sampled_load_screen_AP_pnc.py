"""Replay pointwise extra-channel load bounds from the archived scattering data."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from passive_coupled_bound_AP_pnc import bounds, run

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "h43_sweep"))
from replay_h43_archive_AP_pnc import compute, digest, replay


def unpack(cases):
    for side, k in (("left", 0), ("right", 1)):
        x, y = cases["0"][k], cases["45"][k]
        lo = 10 * np.log10(y["intended_power_lower"] / x["intended_power_upper"]) if y["intended_power_lower"] else -np.inf
        hi = 10 * np.log10(y["intended_power_upper"] / x["intended_power_lower"]) if x["intended_power_lower"] else np.inf
        plo, phi = y["intended_power_lower"], y["intended_power_upper"]
        grade = ("pass_all_loads" if lo >= 10 and plo >= .50 else
                 "fail_all_loads" if hi < 10 or phi < .50 else "load_dependent")
        yield [side, float(lo), float(hi), plo, phi, grade]


def h34_at_5930():
    edge = ROOT / "contrast_edge"
    raw = edge / "H34_22x4_5930_S_AP_pnc.npz"
    receipt = edge / "H34_22x4_5930_receipt_AP_pnc.json"
    rec = json.loads(receipt.read_text())
    assert rec["frequency_Hz"] == 5930000000
    assert digest(receipt) == "877f33762c2af36a87ea0d893f409a30a2386779c7f7fc58fe3eb4246f4e1451"
    assert digest(raw) == rec["output_sha256"][raw.name]
    values = {}
    with np.load(raw, allow_pickle=False) as z:
        for a in ("0", "45"):
            key = f"a{a}_taper"
            m, i, j = rec["sources"][key]["mode_indices"]
            S = z[key]
            # Native 22×4 tracking assigns the respective extra branches index 0
            # on both ends. Verify against archived outgoing channel powers.
            assert S.shape == (2 * m, 2 * m)
            val, _ = compute(S, i, j, 0, 0)
            s0, _ = compute(z[f"a{a}_straight"], i, j, 0, 0)
            assert min(side["intended"] for side in s0.values()) > .9999
            assert abs(val["left"]["intended"] - rec["P100" if a == "0" else "P110"]) < 1e-12
            saved = rec["sources"][key]["omitted_channel_diagnostic"]
            for k, label in (("extra_T", "extra_transmitted"), ("extra_R", "extra_reflected")):
                assert abs(val["left"][k] - saved[label]) < 1e-12
            values[a] = bounds(S, {"extensional": [i, j], "extra": [0, 0]})
    return values, digest(raw)


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["mesh", "frequency_Hz", "launch_side", "contrast_low_dB",
                     "contrast_high_dB", "intended_110_low", "intended_110_high",
                     "point_class", "raw_sha256"])
    entries = sorted((int(p.parent.name), p.parent)
                     for p in (ROOT / "h43_sweep").rglob("S.npz"))
    assert [f for f, _ in entries] == list(range(5800000, 6200001, 5000))
    for f, path in entries:
        pins = replay(path)
        result = run(path)
        assert result["matrix_sha256"] == pins["raw_sha256"]
        for row in unpack(result["cases"]):
            writer.writerow(["H43/20x3", f * 1000, *row, pins["raw_sha256"]])
    cases, sha = h34_at_5930()
    for row in unpack(cases):
        writer.writerow(["H34/22x4", 5930000000, *row, sha])


if __name__ == "__main__":
    main()
