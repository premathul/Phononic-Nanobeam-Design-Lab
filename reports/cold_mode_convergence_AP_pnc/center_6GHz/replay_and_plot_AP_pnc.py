"""Replay 6 GHz total and mode-resolved powers from sealed scattering matrices."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read():
    meta=json.loads((HERE/'six_GHz_receipt_AP_pnc.json').read_text())
    p=HERE/'six_GHz_S_AP_pnc.npz'; f=HERE/'six_GHz_mesh_and_power_AP_pnc.csv'
    assert sha(p)==meta['payload_sha256'] and sha(f)==meta['csv_sha256']
    powers={}
    with np.load(p,allow_pickle=False) as q:
        assert set(q.files)==set(meta['keys'])
        for tag,row in meta['keys'].items():
            S=q[tag];n=row['modes'];i=row['left_index'];j=row['right_index']
            assert S.shape==(2*n,2*n);u=float(max(abs(np.linalg.eigvalsh(S.conj().T@S-np.eye(2*n)))))
            assert u<2e-7
            for side,k,T,R in [('left',i,S[n:,:n],S[:n,:n]),('right',j,S[:n,n:],S[n:,n:])]:
                P=abs(T[:,k])**2;Q=abs(R[:,k])**2
                a,t,r,c=float(P[k]),float(P.sum()),float(Q.sum()),float(np.delete(P,k).sum())
                assert abs(t+r-1)<2e-7 and abs(t-a-c)<2e-7
                powers[row['mesh'],row['orientation'],row['kind'],side]=(a,t,r,c,u)
    with f.open() as s:
        given=[(r['mesh'],r['crystal_orientation'],r['geometry'],r['launch_side'],
                tuple(float(r[k]) for k in ('intended_power','total_transmitted','total_reflected','transmitted_conversion','full_unitarity_defect')))
               for r in csv.DictReader(s)]
    assert len(given)==len(powers)
    for m,o,g,s,z in given:np.testing.assert_allclose(powers[m,o,g,s],z,atol=1e-13,rtol=0)
    return powers

def draw(rows):
    lv=['H43','H34 same trace','H34 finer trace']; labels=['H43\n20 × 3','H34\n20 × 3','H34\n22 × 4']
    color={'[100]':'#28628D','[110]':'#A03B3B'}; offsets={'[100]':-.045,'[110]':.045}
    fig,axes=plt.subplots(3,1,figsize=(5.85,6.1),sharex=True,layout='constrained')
    opts=[('Intended-mode power','(a)'),('Total transmitted power','(b)'),('Total reflected power','(c)')]
    for k,(ax,(lab,p)) in enumerate(zip(axes,opts,strict=True)):
        for o,w in color.items():
            x=np.arange(len(lv))+offsets[o]
            a=[rows[m,o,'patterned','left'][k] for m in lv];b=[rows[m,o,'straight','left'][k] for m in lv]
            ax.plot(x,a,'o-',lw=1.3,ms=4,color=w,label=o+' taper')
            ax.plot(x,b,'s--',lw=1.,ms=3.8,color=w,mfc='white',label=o+' straight')
        if k==0:ax.axhline(.5,color='0.45',linestyle=':',lw=.9)
        ax.set_ylabel(lab+'\n(fraction of incident power)',fontsize=9)
        ax.set_ylim(-.035,1.045);ax.grid(axis='y',alpha=.28)
        ax.text(.02,.86 if k==2 else .07,p,transform=ax.transAxes,fontsize=10,weight='bold')
    axes[0].legend(frameon=False,ncol=2,loc='lower right',fontsize=8)
    axes[-1].set_xticks(range(3),labels)
    axes[-1].set_xlabel('Mesh and transverse trace divisions')
    fig.suptitle('4.2 K bulk-Ge nanobeam · 6.000 GHz center check',fontsize=11)
    for ext in ('svg','png','pdf'):
        fig.savefig(HERE/f'six_GHz_mesh_AP_pnc.{ext}',dpi=300,bbox_inches='tight')
if __name__=='__main__':draw(read())
