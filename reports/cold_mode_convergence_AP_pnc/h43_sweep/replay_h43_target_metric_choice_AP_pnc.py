"""Replay how replacing intended power with total transmission changes the target test."""
import argparse
import csv
from math import isclose, log10
from pathlib import Path
import sys

from replay_h43_archive_AP_pnc import replay
from replay_h43_contrast_ceiling_AP_pnc import GRID

def audit(points):
    indexed = {int(point.name): point for point in points}
    if len(indexed) != len(points) or set(indexed) != GRID:
        raise ValueError("Expected exactly one sealed point per target-grid sample")
    for f, point in sorted(indexed.items()):
        p = replay(point)["powers"]
        for side in ("left", "right"):
            a, b = (p[f"taper_{i}"][side] for i in (0, 45))
            pa, pb, ta, tb = a["intended"], b["intended"], a["transmitted"], b["transmitted"]
            if not (0 < pa <= ta <= 1 and 0 < pb <= tb <= 1):
                raise ValueError(f"Nonpassive values at {point}, {side}")
            intended, total = 10*log10(pb/pa), 10*log10(tb/ta)
            share_a, share_b = pa/ta, pb/tb
            delta = 10*log10(share_b/share_a)
            if not isclose(intended-total, delta, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Contrast decomposition failed")
            yield (f*1000, side, pa, pb, ta, tb, intended, total, share_a, share_b,
                   delta, int(pb >= max(.5, 10*pa)), int(tb >= max(.5, 10*ta)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path, nargs="+")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("frequency_Hz","launch","P100","P110","T100","T110","intended_contrast_dB",
                     "total_contrast_dB","conditional_share_100","conditional_share_110",
                     "contrast_difference_dB","intended_pass","total_pass"))
    writer.writerows(audit(parser.parse_args().points))
