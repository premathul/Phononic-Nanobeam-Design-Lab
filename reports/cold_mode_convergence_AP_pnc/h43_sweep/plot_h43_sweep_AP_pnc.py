"""Recompute every plotted point from archived S, then render three power panels.

Example: python plot_h43_sweep_AP_pnc.py --out results h43_sweep
Require the full 81-pair grid by default; use --partial for an explicitly marked QA figure.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from replay_h43_archive_AP_pnc import FREQ, replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots', nargs='+', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--partial', action='store_true')
    args = p.parse_args()
    points = {}
    for root in args.roots:
        for path in sorted(root.glob('*/receipt.json')):
            r = replay(path.parent)
            hz = r['frequency_Hz']
            if hz in points and points[hz]['raw_sha256'] != r['raw_sha256']:
                p.error(f'conflicting raw receipts at {hz} Hz')
            points[hz] = r
    if not points or (not args.partial and set(points) != FREQ):
        p.error(f'found {len(points)} replayable pairs, expected {len(FREQ)}')
    args.out.mkdir(parents=True, exist_ok=True)
    grid = np.array(sorted(FREQ))
    cuts = ((0, '[100]', '#28598d', 'o'), (45, '[110]', '#ad4a17', 's'))
    panels = [('intended', 'Intended-mode transmission'), ('transmitted', 'Total transmission'),
              ('reflected', 'Total reflection')]
    with matplotlib.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                               'axes.spines.right':False,'axes.linewidth':.75,'pdf.fonttype':42,
                               'svg.fonttype':'none','svg.hashsalt':'h43-sweep-AP'}):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.2, 7.3))
        fig.subplots_adjust(left=.115,right=.975,bottom=.095,top=.79,hspace=.32)
        title = '4.2 K Ge: 26-hole taper vs. matched straight controls'
        fig.suptitle(title, y=.98, fontsize=13, fontweight='bold')
        status = ('Partial raw checkpoint' if len(points) < len(FREQ) else 'Full 5 MHz sampled grid')
        fig.text(.5,.929,f'{status} ({len(points)}/{len(FREQ)} pairs); H43 / 20 × 3 / rim40; left launch',
                 ha='center', fontsize=9)
        handles = [Line2D([0],[0],color=c,marker=m,lw=1.35,label=f'{label} taper',ms=4)
                   for _,label,c,m in cuts]
        handles += [Line2D([0],[0],color=c,marker=m,ls='--',mfc='none',lw=.9,
                           label=f'{label} straight',ms=4) for _,label,c,m in cuts]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.905),ncol=4,
                   frameon=False,handlelength=1.55,columnspacing=1.25)
        for j, (ax,(field,label)) in enumerate(zip(axes,panels)):
            ax.axvspan(5.9,6.1,color='#eeeeee',zorder=0)
            for a,cut,color,marker in cuts:
                for kind in ('straight','taper'):
                    y = [points[f]['powers'][f'{kind}_{a}']['left'][field] if f in points
                         else np.nan for f in grid]
                    ax.plot(grid/1e9,y,'--' if kind=='straight' else '-',color=color,
                            marker=marker,ms=2.65,mfc='none' if kind=='straight' else color,
                            lw=.9 if kind=='straight' else 1.45,alpha=.93)
            if j==0:
                ax.axhline(.5,color='#414141',ls=':',lw=.8)
                ax.text(5.806,.522,'50% target',ha='left',fontsize=8)
            ax.set(xlim=(5.795,6.205),ylim=(-.045,1.045),yticks=[0,.25,.5,.75,1])
            ax.set_title(f'({chr(97+j)})  {label}',loc='left',pad=4)
            ax.grid(axis='y',linewidth=.33,color='#bdbdbd',alpha=.56)
        axes[-1].set(xticks=np.arange(5.8,6.201,.05),xlabel='Frequency (GHz)')
        fig.supylabel('Fraction of incident acoustic power',x=.031)
        fig.text(.115,.024,'Shaded: 5.9–6.1 GHz target window. Lines guide the eye between sampled points.',
                 fontsize=7.6)
        for extension in ('pdf','svg','png'):
            fig.savefig(args.out/f'h43_three_power_panels_AP_pnc.{extension}',dpi=360)
        plt.close(fig)
    with (args.out/'h43_sampled_power_AP_pnc.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['frequency_Hz','orientation','geometry','launch','intended','total_T','total_R',
                    'other_forward','added_mode_T','added_mode_R','paired_raw_sha256'])
        for f,r in sorted(points.items()):
            for a,label,_,_ in cuts:
                for kind in ('taper','straight'):
                    for side,v in r['powers'][f'{kind}_{a}'].items():
                        w.writerow([f,label,kind,side,*[v[k] for k in
                            ('intended','transmitted','reflected','other_mode_T','extra_T','extra_R')],
                            r['raw_sha256']])
    with (args.out/'h43_sampled_targets_AP_pnc.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['frequency_Hz','[100]_intended','[110]_intended','signed_contrast_dB_110_over_100',
                    'favored_cut','cut_100_intended_ge_0p5','cut_110_intended_ge_0p5',
                    'favored_intended_ge_0p5','absolute_contrast_ge_10dB',
                    'sample_meets_both','in_target_window'])
        for f,r in sorted(points.items()):
            p0,p1=[r['powers'][f'taper_{a}']['left']['intended'] for a in (0,45)]
            c=r['contrast_dB']; i=max(p0,p1)>=.50; a=abs(c)>=10.0
            w.writerow([f,p0,p1,c,'[110]' if c>0 else '[100]' if c<0 else 'tie',
                        p0>=.50,p1>=.50,i,a,i and a,5900000000<=f<=6100000000])


if __name__=='__main__':
    main()
