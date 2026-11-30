"""Reciprocity diagnostic in modal powers, insensitive to reciprocal phase gauge."""
import argparse
import json
from pathlib import Path

import numpy as np

from replay_h43_archive_AP_pnc import replay


def inspect(point):
    receipt = json.loads((point / "receipt.json").read_text())
    record = replay(point)
    rows = []
    with np.load(point / "S.npz", allow_pickle=False) as input_data:
        for cut, degrees in [("[100]", 0), ("[110]", 45)]:
            i, j = receipt["results"][str(degrees)]["extensional"][:2]
            for kind in ("taper", "straight"):
                tag = f"{kind}_{degrees}"
                S = input_data[tag]
                m = S.shape[0] // 2
                F, B = abs(S[m:, :m])**2, abs(S[:m, m:])**2
                forward = float(F[:, i].sum())
                reverse = float(B[:, j].sum())
                residual = float(np.max(abs(F - B.T)))
                bsum = float(abs(F.sum() - B.sum()))
                assert residual < 1e-8 and bsum < 1e-7
                assert abs(forward - record["powers"][tag]["left"]["transmitted"]) < 1e-13
                assert abs(reverse - record["powers"][tag]["right"]["transmitted"]) < 1e-13
                rows.append(dict(frequency_Hz=record["frequency_Hz"], cut=cut, kind=kind,
                                 raw_sha256=record["raw_sha256"], receipt_sha256=record["receipt_sha256"],
                                 mode_ranks_1_based=[i+1, j+1], incident_mode_count=m,
                                 max_transpose_power_error=residual, block_power_sum_discrepancy=bsum,
                                 forward_block_total=float(F.sum()), reverse_block_total=float(B.sum()),
                                 intended_forward=float(F[j, i]), intended_reverse=float(B[i, j]),
                                 selected_forward_total=forward, selected_reverse_total=reverse))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("points", nargs="+", type=Path)
    args = p.parse_args()
    assert len({q.name for q in args.points}) == len(args.points)
    records = [row for q in sorted(args.points, key=lambda q: int(q.name)) for row in inspect(q)]
    print(json.dumps(records, indent=2, allow_nan=False))
