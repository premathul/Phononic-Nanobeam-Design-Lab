"""Bounded [100], 6.010 GHz field recovery; endpoints must reproduce the sealed H43 result."""
import csv, os, resource
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.sparse import load_npz, save_npz
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTetP2, ElementVector
from skfem.helpers import ddot,dot,sym_grad
from phononic.elasticity_AP_pnc import ElasticSystem
from phononic.port_modes_AP_pnc import assemble_port
from curved_batched_validate_AP_pnc import CubicMaterial
from mei_restore_dense_v3_AP_pnc import here as HERE, chain, shapes, wide, constants, modes, layout, lead
from curved_taper_layout_AP_pnc import sha
from types import SimpleNamespace

def mapping(p, local):
    cast=lambda x: np.rint(x/1e-18).astype(np.int64)
    x,y=cast(local.basis.doflocs),cast(p.basis_doflocs)
    d={(*x[:,i],i%3):i for i in range(local.basis.N)}
    j=np.array([d[(*y[:,i],i%3)] for i in range(local.basis.N)])
    assert len(set(j))==p.basis.N
    assert np.max(abs(local.basis.doflocs[:,j]-p.basis_doflocs))<1e-17
    for n in ('K0','M','Q','G'):
        a=getattr(p,n)
        assert np.linalg.norm(getattr(local,n)[np.ix_(j,j)]-a)<=1e-11*np.linalg.norm(a)
    return np.r_[local.left_dofs[j],local.right_dofs[j]]
from mei_restore_dense_v3_AP_pnc import cat,digest,powers,read,save,schur,write

f=6010000
w=2*np.pi*f*1e3
ref=HERE/'mei_delivery_staging'/'baseline_feature'/str(f)
dest=HERE/'nearfield_H43_6010_a0_AP_pnc'
m=CubicMaterial(132.57e9,49.79e9,68.65e9,5340.2,np.eye(3))
C=m.stiffness_tensor()
@BilinearForm
def kform(u,v,ww):
    return ddot(np.einsum('ijkl,kl...->ij...',C,sym_grad(u)),sym_grad(v))
@BilinearForm
def mform(u,v,ww):
    return 5340.2*dot(u,v)

def assemble(key,old):
    from scipy.sparse import csr_matrix
    mesh=wide(key)
    assert sha(mesh.doflocs,'<f8')==old['coordinates_sha256'] and sha(mesh.t,'<i8')==old['connectivity_sha256']
    b=Basis(mesh,ElementVector(ElementTetP2()),intorder=8,elements=np.array([0],dtype=int))
    M=csr_matrix((b.N,b.N)); K=M.copy()
    for j in range(0,mesh.nelements,384):
        sub=b.with_elements(np.arange(j,min(j+384,mesh.nelements)))
        M+=mform.assemble(sub); K+=kform.assemble(sub)
    return mesh,b,(K+K.T)*.5,(M+M.T)*.5

def get_sections(p,z,keys,sealed,pins):
    D={}
    for j,key in enumerate(keys):
        old=shapes[key]
        section_pin=sealed['section_pins'][f'k{j:02d}.npz']
        root=dest/f's{j:02d}'
        root.mkdir(exist_ok=True)
        files={n:root/f'{n}.npz' for n in ('K','M','condensed')}
        rec=root/'receipt.json'
        if not rec.exists():
            mesh,b,K,M=assemble(key,old)
            local=assemble_port(ElasticSystem(mesh,b,K,M),m,max_dofs=1200)
            ids=mapping(p,local)
            out,s=schur(K,M,ids,w)
            for n,A in [('K',K),('M',M)]:
                tmp=files[n].with_suffix('.tmp.npz')
                save_npz(tmp,A,compressed=False);tmp.replace(files[n])
            save(files['condensed'],D=out,ids=ids)
            write(rec,dict(pins=pins,published_section=section_pin,geo=old,
                           checks=s,sha={n:digest(v) for n,v in files.items()}))
            del mesh,b,K,M,local,out
        h=read(rec)
        assert h['pins']==pins and h['published_section']==section_pin
        for n,v in files.items(): assert h['sha'][n]==digest(v)
        with np.load(files['condensed'],allow_pickle=False) as x: D[key]=x['D']
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert peak<5_500_000, peak
        print('SEALED_SECTION',j,key,peak,flush=True)
    return D

def reduce(sub,D):
    if len(sub)==1:return D[sub[0]],None,None
    j=len(sub)//2
    a,b=reduce(sub[:j],D),reduce(sub[j:],D)
    return cat(a[0],b[0]),a,b

def unroll(t,l,r):
    X,a,b=t
    if a is None:return [(l,r)]
    d=len(l); A,B=a[0],b[0]
    v=solve(A[d:,d:]+B[:d,:d],-A[d:,:d]@l-B[:d,d:]@r,assume_a='sym')
    return unroll(a,l,v)+unroll(b,v,r)

def run():
    dest.mkdir(exist_ok=True)
    sealed=read(ref/'receipt.json'); assert digest(ref/'S.npz')==sealed['raw_sha256']
    assert digest(layout)==sealed['pins']['layout'] and digest(lead/'receipt_AP_pnc.json')==sealed['pins']['lead']
    p=SimpleNamespace(**constants[0],basis=SimpleNamespace(N=861))
    z,ids,ex,extra=modes(0,f)
    q=ids[0][ex[0]]
    U,F=z.displacements,z.axial_forces
    pos,neg=z.positive_indices,z.negative_indices
    up,un=U[:,pos],U[:,neg]; fp,fn=F[:,pos],F[:,neg]
    Zl=solve(un.T,-fn.T).T;Zr=solve(up.T,fp.T).T
    d=p.basis.N
    seq=chain; keys=list(shapes)
    assert set(seq)==set(keys) and abs(sum(x[0] for x in seq)-16650)<1e-6
    pins={'script':digest(Path(__file__)),'reference':digest(ref/'receipt.json'),
          'source':sealed['pins']}
    if (dest/'receipt.json').exists():
        rec=read(dest/'receipt.json')
        assert rec['pins']==pins and all(digest(dest/n)==v for n,v in rec['sha'].items())
        print('ALREADY_SEALED'); return
    D=get_sections(p,z,keys,sealed,pins)
    t=reduce(seq,D)
    A=t[0].astype(complex); A[:d,:d]-=Zl;A[d:,d:]-=Zr
    rhs=np.r_[-F[:,q]-Zl@U[:,q],np.zeros(d)]
    state=solve(A,rhs)
    end_res=float(np.linalg.norm(A@state-rhs)/np.linalg.norm(rhs)); assert end_res<1e-8
    r=solve(un,state[:d]-U[:,q]);s=solve(up,state[d:])
    rp,sp=r[z.propagating[neg]],s[z.propagating[pos]]
    with np.load(ref/'S.npz',allow_pickle=False) as pkt: target=pkt['taper_0'][:,ex[0]]
    e=float(np.linalg.norm(abs(np.r_[rp,sp])**2-abs(target)**2))
    c=float(np.linalg.norm(np.r_[rp,sp]-target)); assert e<1e-7 and c<1e-7, (e,c)
    ui=unroll(t,state[:d],state[d:]); assert len(ui)==len(seq)
    traction=[D[key]@np.r_[l1,r1] for key,(l1,r1) in zip(seq,ui)]
    trmax=float(max(np.linalg.norm(a[d:]+b[:d])/(np.linalg.norm(a[d:])+np.linalg.norm(b[:d]))
                    for a,b in zip(traction[:-1],traction[1:])))
    assert trmax<1e-8, trmax
    rows=[None]*len(seq)
    k=float(z.wavenumbers_rad_m[q].real); u=U[:,q]
    b1=(p.K0+k*k*p.Q+1j*k*(p.G.T-p.G))
    straight_K=float(np.vdot(u,b1@u).real); straight_M=float(w*w*np.vdot(u,p.M@u).real)
    energy_per_m=(straight_K+straight_M)/4
    assert abs(straight_K-straight_M)<1e-8*straight_M
    assert abs(z.powers_w[q]-1)<1e-10
    print('BOUNDARY_REPLAY',e,'TRACTION',trmax,'STRAIGHT_NS',energy_per_m*16650,flush=True)
    cx=np.r_[0.,np.cumsum([x[0] for x in seq])]
    for j,key in enumerate(keys):
        root=dest/f's{j:02d}'
        with np.load(root/'condensed.npz',allow_pickle=False) as x: bd=x['ids']
        K=load_npz(root/'K.npz'); M=load_npz(root/'M.npz'); AA=(K-w*w*M).tocsc()
        iz=np.setdiff1d(np.arange(K.shape[0]),bd)
        C=AA[iz,:][:,iz].tocsc(); L=AA[iz,:][:,bd].tocsr()
        ls=[i for i,k1 in enumerate(seq) if k1==key]
        u=np.zeros((K.shape[0],len(ls)),complex)
        u[bd]=np.column_stack([np.r_[*ui[i]] for i in ls])
        tar=-(L@u[bd]); lu=splu(C)
        u[iz]=lu.solve(tar.real)+1j*lu.solve(tar.imag)
        re=float(np.linalg.norm(C@u[iz]-tar)/np.linalg.norm(tar)); assert re<1e-8
        for l,i in enumerate(ls):
            v=u[:,l]
            eK=np.vdot(v,K@v).real/4; eM=w*w*np.vdot(v,M@v).real/4
            eb=energy_per_m*key[0]*1e-9
            rows[i]=[i,cx[i]-8325,cx[i+1]-8325,key[1] if len(key)>1 else '',eK*1e9,eM*1e9,eb*1e9,(eK+eM)/eb,re]
        save(root/'displacements.npz',values=u,indices=np.array(ls))
        print('BACKSOLVED',j,key,re,flush=True)
        del K,M,AA,C,L,u,lu
    path=dest/'energies.csv'
    with path.open('w') as out:
        ww=csv.writer(out)
        ww.writerow(['section','left_nm_from_center','right_nm_from_center','hole_center_nm_from_left','strain_energy_per_incident_W_ns','kinetic_energy_per_incident_W_ns','uniform_energy_per_incident_W_ns','energy_ratio','local_residual'])
        ww.writerows(rows)
    write(dest/'receipt.json',dict(pins=pins,sha={'energies.csv':digest(path)},end_residual=end_res,
          scattering_power_vector_error=e,complex_scattering_vector_error=c,interface_residual=trmax,uniform_analytic_energy_ns=energy_per_m*16650,
          scope='One real frequency, one [100] launch. No pole, Q, strain-at-dot, or mesh convergence claim. Uniform reference is the pure SAFE Bloch mode.'))
    print('SEALED_NEARFIELD',digest(dest/'receipt.json'),flush=True)

if __name__=='__main__': run()
