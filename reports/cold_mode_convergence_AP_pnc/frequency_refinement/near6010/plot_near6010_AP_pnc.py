"""Plot measured-model simulation powers near 6.010 GHz from independently replayed matrices."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from replay_h43_archive_AP_pnc import replay

FREQ = (6005000, 6007500, 6010000, 6012500, 6015000)
GRID = {6005000, 6010000, 6015000}
HALF = set(FREQ)-GRID
KEYS = ('intended','transmitted','reflected','other_mode_T')
CUTS = {'0':'[100]', '45':'[110]'}


def rows(data, key):
    out = {}
    for r in json.loads(data.read_text()):
        f = r['frequency_kHz']
        if f in out:
            raise ValueError(f'Duplicate frequency {f}')
        out[f] = r[key]
    return out


def main(a):
    h43 = {int(p.name):replay(p)['powers'] for p in a.baseline}
    h43_inner = rows(a.halfstep, 'powers')
    h34 = rows(a.h34, 'power')
    assert set(h43)==GRID and set(h43_inner)==HALF and set(h34)==set(FREQ)
    series = {'H43 / 20 × 3':{**h43, **h43_inner}, 'H34 / 22 × 4':h34}
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out/'near6010_mesh_comparison_AP_pnc.csv').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(('frequency_kHz', 'mesh', 'geometry', 'crystal_cut', 'launch_side', *KEYS))
        for mesh, ps in series.items():
            for f,p in sorted(ps.items()):
                for geo in ('taper','straight'):
                    for cut,label in CUTS.items():
                        for launch in ('left','right'):
                            row = p[f'{geo}_{cut}'][launch]
                            w.writerow((f,mesh,geo,label,launch,*(row[k] for k in KEYS)))
    fig, ax = plt.subplots(2,1,figsize=(7,6),sharex=True,layout='constrained')
    colors = {'0':'#0a5a96', '45':'#bd4a0b'}
    lns = ('-', '--')
    mrk = ('o', 's')
    fx = [(f-6010000)/1000 for f in FREQ]
    for j,(mesh,ps) in enumerate(series.items()):
        for cut,label in CUTS.items():
            ax[0].plot(fx,[100*ps[f][f'taper_{cut}']['left']['intended'] for f in FREQ],
                       lns[j],marker=mrk[j],color=colors[cut],label=f'{label} {mesh}',ms=5)
        for k, name, color in [('reflected','Reflected','#8f3453'),
                               ('other_mode_T','Other transmitted modes','#287454')]:
            ax[1].plot(fx,[100*ps[f]['taper_0']['left'][k] for f in FREQ],
                       lns[j],marker=mrk[j],color=color,label=f'{name}, {mesh}',ms=5)
    ax[0].set_title('(a) Intended-mode power by crystal cut',loc='left',fontsize=11)
    ax[1].set_title('(b) Where the remaining [100] power goes',loc='left',fontsize=11)
    ax[1].set_xlabel('Frequency offset from 6.010 GHz (MHz)')
    ax[1].xaxis.set_major_locator(MultipleLocator(2.5))
    for x in ax:
        x.set_ylabel('Incident power (%)')
        x.grid(alpha=.18)
        x.legend(loc='best',fontsize=8)
        x.set_xlim(-5.25,5.25)
    fig.suptitle('4.2 K Ge taper: paired local mesh and frequency refinement',fontsize=12)
    for ext in ('pdf','png'):
        fig.savefig(a.out/f'near6010_mesh_comparison_AP_pnc.{ext}',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--baseline', type=Path, nargs=3, required=True)
    p.add_argument('--halfstep', type=Path, required=True)
    p.add_argument('--h34', type=Path, required=True)
    main(p.parse_args())
