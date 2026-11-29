"""Render the exact archived hole pattern used in the 4.2 K FEM, not a fabricated-device image."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D
import numpy as np

DEFAULT_PIN='2c44d944ca9a161a5571a145d129972bb808e3e038f20765ea915f5ce0020771'
L,W,H=16.650,1.000,.100
TEAL='#255D70'
ORANGE='#A44D30'
DARK='#273341'
PALE='#E6ECEF'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def render(source,out):
    if digest(source)!=DEFAULT_PIN: raise ValueError('The geometry CSV is not the pinned solver input.')
    with source.open(newline='') as f: rows=list(csv.DictReader(f))
    if [int(r['hole_number']) for r in rows]!=list(range(1,27)):
        raise ValueError('Expected exactly 26 original holes in input order')
    x=np.array([float(row['position_nm'])/1000 for row in rows])
    d=np.array([float(row['diameter_nm']) for row in rows])
    r=d/2000
    if min(np.diff(x)-r[:-1]-r[1:])<=0 or max(abs(x)+r)>=L/2 or max(r)>=W/2:
        raise ValueError('Overlapping or out-of-bounds holes')
    fig=plt.figure(figsize=(7.5,4.05),layout='constrained')
    axs=fig.subplots(3,1,sharex=True,gridspec_kw=dict(height_ratios=(1,1,1.9)))
    for i,ax in enumerate(axs[:2]):
        ax.add_patch(Rectangle((-L/2,-W/2),L,W,facecolor=PALE,edgecolor=DARK,linewidth=.9))
        ax.set(xlim=(-8.6,8.6),ylim=(-.58,.58),ylabel=r'$y$ (µm)',yticks=[-.5,.5])
        ax.set_aspect('equal',adjustable='box')
        ax.grid(False)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(axis='both',length=0,labelbottom=False)
        ttl='26-hole taper' if i==0 else 'Matched straight reference'
        ax.set_title(f'({"ab"[i]}) {ttl}',loc='left',fontsize=10,pad=3,fontweight='semibold')
    regions=[row['region'].strip() for row in rows]
    colors={k:([TEAL,ORANGE,'#6F744F','#664E80','#8B6B39'][i]) for i,k in enumerate(sorted(set(regions)))}
    for q,v,k in zip(x,r,regions):
        axs[0].add_patch(Circle((q,0.),v,facecolor='white',edgecolor=colors[k],linewidth=.85))
    axs[1].text(L/2-.13,0.,'Both beams: 16.650 µm × 1.00 µm × 100 nm',va='center',ha='right',fontsize=8,color=DARK)
    ax=axs[2]
    for k in colors:
        m=np.asarray(regions)==k
        ax.scatter(x[m],d[m],color=colors[k],s=23,zorder=3)
    ax.grid(axis='y',color='#E2E7EA',linewidth=.75,zorder=0)
    ax.set(title='(c) Hole diameters from the pinned geometry',xlabel='Axial coordinate from beam center (µm)',
           ylabel='Diameter (nm)',ylim=(246,284),yticks=(250,255,260,265,270,275),xticks=(-8,-6,-4,-2,0,2,4,6,8))
    ax.title.set_position((0,1)); ax.title.set_ha('left'); ax.title.set_fontsize(10); ax.title.set_fontweight('semibold')
    ax.legend(handles=[Line2D([0],[0],color=c,marker='o',linestyle='None',markersize=4.4,label=k) for k,c in colors.items()],
              ncol=len(colors),loc='upper center',fontsize=8,frameon=False)
    for spine in ('top','right'):ax.spines[spine].set_visible(False)
    fig.suptitle('Modeled geometry of the 4.2 K germanium nanobeam',fontsize=13)
    out.parent.mkdir(parents=True,exist_ok=True)
    files=[out.with_suffix('.'+x) for x in ('svg','png','pdf')]
    with plt.rc_context({'svg.hashsalt':'mei-cold-nanobeam-geometry-v1'}):
        for p in files:
            opts={'metadata':{'Date':None}} if p.suffix=='.svg' else {'metadata':{'CreationDate':None}} if p.suffix=='.pdf' else {}
            fig.savefig(p,dpi=300,**opts)
    out.with_name(out.name+'-receipt').with_suffix('.json').write_text(json.dumps(dict(
          scope="Geometry schematic from actual model input; no fabrication or field data.",
          geometry_csv_sha256=digest(source),plot_source_sha256=digest(Path(__file__)),
          length_um=L,width_um=W,thickness_um=H,holes=len(rows),
          outputs_sha256={p.name:digest(p) for p in files}),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('geometry_csv',type=Path)
    p.add_argument('output_stem',type=Path)
    a=p.parse_args()
    render(a.geometry_csv,a.output_stem)
