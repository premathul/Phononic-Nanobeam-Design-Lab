"""Recompute sampled contrast-bracket and center values from sealed complex S."""
import argparse
import csv
import importlib.util
from pathlib import Path
import sys
from math import log10
from replay_h43_archive_AP_pnc import replay

def load(name, p):
    s = importlib.util.spec_from_file_location(name,p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

def pair(by_angle):
    return [by_angle[a] for a in (0,45)]

def rows(report, h43):
    edge = load("edge",report/"contrast_edge/replay_edge_AP_pnc.py")
    center = load("center",report/"center_6GHz/replay_and_plot_AP_pnc.py").read()
    for f in (5925,5927,5928,5930,6000):
        variants = {}
        if f in (5925,5930):
            raw = replay(h43/str(1000*f))
            variants["H43/20x3"] = [raw["powers"][f"taper_{a}"]["left"]["intended"] for a in (0,45)]
            variants["H34/22x4"] = pair(edge.fine(f))
        elif f in (5927,5928):
            variants["H34/20x3"] = pair(edge.common(1000*f))
        else:
            for key,m in (("H43","H43/20x3"),("H34 same trace","H34/20x3"),
                          ("H34 finer trace","H34/22x4")):
                variants[m] = [center[key,o,"patterned","left"][0] for o in ("[100]","[110]")]
        for m,(x,y) in variants.items():
            db = 10*log10(y/x)
            yield (f/1000,m,x,y,db,int(y >= .5),int(db >= 10),
                   int(max(x,y) >= .5 and abs(db) >= 10))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report_root",type=Path)
    p.add_argument("h43_edge_replay_root",type=Path,help="directory with 5925000/ and 5930000/")
    a=p.parse_args()
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(("frequency_GHz","body_trace_resolution","T100_intended","T110_intended",
                     "contrast110_over100_dB","T110_at_least_0p5","contrast110_at_least_10dB",
                     "both_targets_for_higher_throughput_cut"))
    writer.writerows(rows(a.report_root,a.h43_edge_replay_root))
