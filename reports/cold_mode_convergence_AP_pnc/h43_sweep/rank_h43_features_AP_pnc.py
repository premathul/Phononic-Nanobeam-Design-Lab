"""Rank strict sampled minima and decompose their depth. Athul Prem | _AP_pnc."""
import argparse
import json
from pathlib import Path

from replay_h43_archive_AP_pnc import FREQ, replay

STEP = 5_000_000


def rank(paths, partial=False):
    points = {}
    for path in paths:
        row = replay(path)
        f = row["frequency_Hz"]
        if f in points:
            raise ValueError(f"Duplicate paired sample: {f} Hz")
        points[f] = row
    if not points or (not partial and set(points) != FREQ):
        raise ValueError("The complete 81-point grid is required for final ranking.")
    eligible = sorted(f for f in points if f-STEP in points and f+STEP in points)
    cuts = {}
    for a, label in ((0, "[100]"), (45, "[110]")):
        features = []
        for f in eligible:
            lo, mid, hi = [points[g]["powers"][f"taper_{a}"]["left"]
                           for g in (f-STEP, f, f+STEP)]
            if mid["intended"] >= min(lo["intended"], hi["intended"]):
                continue
            depth = (lo["intended"] + hi["intended"])/2 - mid["intended"]
            dr = mid["reflected"] - (lo["reflected"] + hi["reflected"])/2
            dc = mid["other_mode_T"] - (lo["other_mode_T"] + hi["other_mode_T"])/2
            if abs(dr+dc-depth) > 2e-8:
                raise ValueError(f"Energy-balance mismatch: {label}, {f} Hz")
            features.append(dict(frequency_Hz=f, intended=mid["intended"],
                                 depth=depth, reflected_increment=dr,
                                 other_forward_increment=dc,
                                 signed_contrast_dB=points[f]["contrast_dB"],
                                 triplet_raw_sha256=[points[g]["raw_sha256"]
                                                     for g in (f-STEP, f, f+STEP)]))
        cuts[label] = sorted(features, key=lambda x: (-x["depth"], x["frequency_Hz"]))
    return dict(scope="H43 sampled minima, not poles, linewidths or a continuum bound.",
                samples=len(points), partial=set(points) != FREQ,
                eligible_triplet_centers_per_cut=len(eligible), cuts=cuts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial", action="store_true", help="Internal QA only")
    ap.add_argument("points", type=Path, nargs="+")
    args = ap.parse_args()
    print(json.dumps(rank(args.points, args.partial), indent=2))
