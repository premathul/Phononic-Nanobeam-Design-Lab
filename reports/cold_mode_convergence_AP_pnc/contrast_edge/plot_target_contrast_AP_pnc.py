"""Plot sampled cold-taper orientation contrast and convergence of the discrete threshold bracket."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sampled_targets',type=Path)
    p.add_argument('fine_edge',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    with a.sampled_targets.open() as f:
        baseline = [r for r in csv.DictReader(f) if r['in_target_window']=='True']
    fine = json.loads(a.fine_edge.read_text())
    fx = [float(r['frequency_Hz'])*1e-9 for r in baseline]
    vals = [float(r['signed_contrast_dB_110_over_100']) for r in baseline]
    passed = [r['sample_meets_both']=='True' for r in baseline]
    edge_f = [x['frequency_kHz']*1e-6 for x in fine]
    edge_y = [x['signed_contrast_dB'] for x in fine]
    assert len(fx)==41 and sum(passed)==6
    assert [x['frequency_kHz'] for x in fine]==[5925000,5927000,5928000]
    assert [x['target_pass'] for x in fine]==[True,True,False]
    fig, (ax, bx) = plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for x in (ax,bx):
        x.axhline(10,ls='--',color='.3',lw=1,label='10 dB criterion')
        x.set_xlabel('Frequency (GHz)')
        x.grid(alpha=.16)
    ax.plot(fx,vals,color='#345779',lw=1)
    ax.scatter([f for f,b in zip(fx,passed) if b],[v for v,b in zip(vals,passed) if b],
               s=22,c='#246d4e',marker='o',label='Both criteria met',zorder=3)
    ax.scatter([f for f,b in zip(fx,passed) if not b],[v for v,b in zip(vals,passed) if not b],
               s=18,c='#8d3353',marker='x',label='At least one criterion missed',zorder=3)
    ax.set_title('(a) Target window, 5 MHz baseline',loc='left',fontsize=10)
    ax.set_ylabel('Signed intended-power contrast (dB)')
    ax.legend(fontsize=7,loc='upper right')
    bx.axvspan(5.927,5.928,alpha=.13,color='#345779',label='1 MHz pass/fail bracket')
    bx.plot(edge_f,edge_y,'s-',ms=4,color='#246d4e',label='H34 / 22 × 4')
    bx.set_xticks(edge_f,[f'{f:.3f}' for f in edge_f])
    bx.set_xlim(5.9245,5.9285)
    bx.set_ylim(9.78,11.02)
    bx.set_title('(b) Fine-mesh threshold bracket',loc='left',fontsize=10)
    bx.legend(fontsize=7,loc='upper right')
    fig.suptitle('4.2 K Ge taper: [110] relative to [100] (left launch)',fontsize=12)
    a.out.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png'):
        fig.savefig(a.out/f'target_contrast_AP_pnc.{ext}',dpi=140)

if __name__=='__main__':
    main()
