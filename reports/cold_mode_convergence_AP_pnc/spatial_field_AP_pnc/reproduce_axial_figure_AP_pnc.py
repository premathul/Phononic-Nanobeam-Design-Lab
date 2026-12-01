"""Compare the sealed center feature and prespecified 6.015 GHz upper flank."""
import csv, hashlib, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

H=Path(__file__).resolve().parent

def sha(p):
    with p.open('rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()

def load(folder):
    p=H/folder
    rec=p/'receipt.json'
    r=json.loads(rec.read_text())
    assert r['scattering_power_vector_error']<1e-7
    assert max(r['end_residual'],r['interface_residual'])<1e-8
    if '6015000' in folder:
        man=json.loads((p/'flank_manifest.json').read_text())
        assert man['field_receipt']==sha(rec)
        assert man['center_field_receipt']==sha(H/'nearfield_6010_a0_AP_pnc'/'receipt.json')
    f=p/'energies.csv'
    assert sha(f)==r['sha'][f.name]
    with f.open() as fp: rows=list(csv.DictReader(fp))
    V=lambda c:np.array([float(x[c]) for x in rows])
    lo=V('left_nm_from_center')/1000; hi=V('right_nm_from_center')/1000
    A=V('strain_energy_per_incident_W_ns')
    B=V('kinetic_energy_per_incident_W_ns')
    E=V('uniform_energy_per_incident_W_ns')
    assert len(lo)==(28 if "H43" in folder else 32) and np.array_equal(lo[1:],hi[:-1])
    assert np.array_equal(np.arange(len(lo)),V('section'))
    assert V('local_residual').max()<1e-8
    U=A+B
    assert np.allclose(U/E,V('energy_ratio'),rtol=1e-12)
    assert np.isclose(E.sum(),r['uniform_analytic_energy_ns'],rtol=1e-12)
    w=hi-lo; edges=np.r_[lo,hi[-1]]
    ctr=(lo>=-.5)&(hi<=.5)
    sh=(lo>=-1.005)&(hi<=1.005)&~ctr
    arms=(hi<=-3.675)|(lo>=3.675)
    assert np.isclose(w[ctr].sum(),1) and np.isclose(w[sh].sum(),1.01)
    k=int(np.argmax(U/w))
    return edges,U/w,E/w,{
        'csv_sha256':sha(f),'receipt_sha256':sha(rec),'full_ns':float(U.sum()),'straight_full_ns':float(E.sum()),
        'center_ns':float(U[ctr].sum()),'center_straight_ns':float(E[ctr].sum()),
        'center_fraction':float(U[ctr].sum()/U.sum()),'straight_center_fraction':float(E[ctr].sum()/E.sum()),
        'center_over_shoulder_density':float(np.mean([U[ctr].sum()/w[ctr].sum()])/(U[sh].sum()/w[sh].sum())),
        'outer_fraction':float(U[arms].sum()/U.sum()),'max_density_location_um':[float(lo[k]),float(hi[k])],
        'max_local_density_over_uniform':float(U[k]/E[k])}

def main():
    names=['nearfield_6010_a0_AP_pnc','nearfield_H43_6010_a0_AP_pnc',
           'nearfield_6015000_a0_AP_pnc']
    a,b,c=[load(n) for n in names]
    out=Path.cwd()
    fig,axs=plt.subplots(2,1,figsize=(7.0,5.2),sharex=True,sharey=True,layout='constrained')
    plt.rcParams.update({'svg.hashsalt':'pnc-energy-mesh'})
    for ax,title,L in zip(axs,('6.010 GHz: notch sample, two meshes','H34: notch and upper flank'),
                         (((a,'H34, 6.010 GHz','#102b49','-'),(b,'H43, 6.010 GHz','#825031','--')),
                          ((a,'H34, 6.010 GHz','#102b49','-'),(c,'H34, 6.015 GHz','#217654','--')))):
        ax.axvspan(-.5,.5,color='#d3d9e5',alpha=.5,label='Central ±0.5 µm')
        for d,label,col,style in L:
            ax.stairs(d[1],d[0],label=label,color=col,linewidth=1.3,linestyle=style)
        ax.stairs(a[2],a[0],label='Matched straight, H34',color='#505050',linestyle=':')
        ax.set_title(title,loc='left',fontsize=10)
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.14),ncol=2,frameon=False,fontsize=8)
        ax.set_ylim(bottom=0)
    axs[1].set_xlabel('Axial position relative to beam center (µm)')
    fig.supylabel('Stored energy / incident power / length (ns/µm)')
    for s in ('png','svg'):
        fig.savefig(out/f'comparison_mesh_AP_pnc.{s}',dpi=230,metadata={'Date':None} if s=='svg' else None)

if __name__=='__main__':
    main()
