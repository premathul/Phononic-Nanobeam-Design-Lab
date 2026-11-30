"""Restartable cold native H34/22x4 modal-feature study, separately from the H43 grid."""
import argparse
import json
import os
import resource
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from curved_batched_validate_AP_pnc import both
from plan_h34_recovery_AP_pnc import build, chain
from preflight_h34_feature_AP_pnc import make_port
from mei_restore_dense_v3_AP_pnc import (base, cat, digest, powers, radiation, read,
                                        repeat, save, schur, write)
from phononic.port_modes_AP_pnc import solve_port_modes

HERE=Path(__file__).resolve().parent
DIR=HERE/'h34_feature_reconstructed'
ANCHOR=5925000
ALLOW={6005000,6007500,6010000,6012500,6015000,6045000,6047500,6050000,6052500,6055000}

def lead_data():
    m, geo=build((500.,),4)
    oo={}
    for a in (0,45):
        src=HERE/f'h34_native_feature_a{a}_AP_pnc.json'
        r=read(src)
        assert geo=={**r['geometry'],'section_nm':tuple(r['geometry']['section_nm'])}
        assert r['source']==digest(HERE/'preflight_h34_feature_AP_pnc.py')
        assert r['anchor']==digest(base/f'cross_mesh_{a}_AP_pnc.json')
        oo[a]=(make_port(m,a),r['frequencies'],digest(src))
    return oo

def tracked(p,a,f,from_receipt):
    z=solve_port_modes(p,f*1e3)
    pos,neg=z.positive_indices,z.negative_indices
    ids=[i[z.propagating[i]] for i in (pos,neg)]
    assert [len(i) for i in ids]==[14+(a==45)]*2 and max(z.relative_residuals)<1e-10
    def get(key):
        i,j,k,r=from_receipt[key]
        assert r>1-1e-8
        vi,vj=z.displacements[:,ids[0][i]],z.displacements[:,ids[1][j]]
        norm=lambda v: np.sqrt((v.conj()@p.M@v).real)
        overlap=float(abs(vj.conj()@p.M@vi.conj())/(norm(vi)*norm(vj)))
        assert overlap>1-1e-8
        assert abs(z.wavenumbers_rad_m[ids[0][i]]-k)<.01
        assert abs(z.wavenumbers_rad_m[ids[1][j]]+k)<.01
        return i,j,k,overlap
    return z,ids,get('extensional'),get('extra')

def blank(p,f,z,ids):
    xx,ww=np.polynomial.legendre.leggauss(4)
    h=16650e-9/1536
    n=p.basis.N
    D=np.zeros((3*n,3*n))
    B=p.K0-(2*np.pi*f*1e3)**2*p.M
    for x,w in zip(xx,ww):
        N=np.array([x*(x-1)/2,x*(x+1)/2,1-x*x])
        P=np.array([x-.5,x+.5,-2*x])*2/h
        for i in range(3):
            for j in range(3):
                D[i*n:(i+1)*n,j*n:(j+1)*n]+=w*h/2*(N[i]*N[j]*B+P[i]*P[j]*p.Q+
                                                       P[i]*N[j]*p.G+N[i]*P[j]*p.G.T)
    E=D[:2*n,:2*n]-D[:2*n,2*n:]@solve(D[2*n:,2*n:],D[2*n:,:2*n],assume_a='sym')
    S,r=radiation(repeat((E+E.T)/2,1536),z,ids)
    pp,nn=ids
    m=len(pp)
    tleft=np.diag(np.exp(1j*z.wavenumbers_rad_m[pp]*16650e-9))
    tright=np.diag(np.exp(-1j*z.wavenumbers_rad_m[nn]*16650e-9))
    u=float(max(abs(S[m:,:m]-tleft).max(),abs(S[:m,m:]-tright).max()))
    assert u<.03 and max(np.sum(abs(S[:m,:m])**2,axis=0))<1e-6
    return S,{**r,'all_mode_phase_error':u}

def mapping(native, local):
    q=lambda x:np.rint(x/1e-18).astype(np.int64)
    x,y=q(local.basis.doflocs),q(native.basis.doflocs)
    table={(*x[:,i],i%3):i for i in range(x.shape[1])}
    j=np.array([table[(*y[:,i],i%3)] for i in range(y.shape[1])])
    assert len(set(j))==x.shape[1]==y.shape[1]
    assert np.max(abs(local.basis.doflocs[:,j]-native.basis.doflocs))<1e-17
    for k in ('M','K0','Q','G'):
        v,w=getattr(local,k)[np.ix_(j,j)],getattr(native,k)
        assert np.linalg.norm(v-w)<1e-11*np.linalg.norm(w)
    return np.r_[local.left_dofs[j],local.right_dofs[j]]

def point(f, data):
    from phononic.elasticity_AP_pnc import ElasticSystem
    from phononic.port_modes_AP_pnc import assemble_port
    dest=DIR/str(f)
    dest.mkdir(parents=True,exist_ok=True)
    seq=chain()
    keys=list(dict.fromkeys(seq))
    assert len(keys)==14
    pins=dict(frequency_kHz=f, source=digest(Path(__file__)),
              geometry=digest(HERE/'plan_h34_recovery_AP_pnc.py'),
              solver=digest(HERE/'mei_restore_dense_v3_AP_pnc.py'),
              assembly=digest(HERE/'curved_batched_validate_AP_pnc.py'),
              leads={str(a):v[2] for a,v in data.items()})
    if (dest/'receipt.json').exists():
        rec=read(dest/'receipt.json')
        assert rec['pins']==pins and rec['raw_sha256']==digest(dest/'S.npz')
        return
    mod={a:tracked(p,a,f,rr[str(f)]) for a,(p,rr,h) in data.items()}
    ss={}
    result={}
    for a,(z,ids,ext,extra) in mod.items():
        x,q=blank(data[a][0],f,z,ids)
        ss[f'straight_{a}']=x
        result[a]={'extensional':ext,'extra':extra,'straight':{**q,**powers(x,ext,extra)}}
        print(f,a,'blank',q,flush=True)
    paths={}
    receipts={}
    for k,key in enumerate(keys):
        fn=dest/f's{k:02d}.npz'; j=fn.with_suffix('.json')
        if not j.exists():
            mesh,geo=build(key,4)
            b,K,M,mats=both(mesh,8,batch=384)
            checks={}
            mat={}
            for ia,a in enumerate((0,45)):
                loc=assemble_port(ElasticSystem(mesh,b,K[ia],M),mats[ia],max_dofs=1600)
                j0=mapping(data[a][0],loc)
                mat[f'D{a}'],checks[a]=schur((K[ia]+K[ia].T)/2,(M+M.T)/2,j0,2*np.pi*f*1e3)
                del loc
            save(fn,**mat)
            write(j,dict(pins=pins,geo=geo,checks=checks,raw_sha256=digest(fn)))
            del mesh,b,K,M,mats,mat
            print(f,k,key,checks,'peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        rec=read(j)
        assert rec['pins']==pins and rec['raw_sha256']==digest(fn)
        assert rec['geo']['section_nm']==list(key)
        paths[key]=fn
        receipts[fn.name]=digest(j)
    for a,(z,ids,ext,extra) in mod.items():
        D={}
        for k,fn in paths.items():
            with np.load(fn,allow_pickle=False) as packet:
                D[k]=packet[f'D{a}']
        ds=[D[k] for k in seq]
        A=ds[0]
        for B in ds[1:]: A=cat(A,B)
        while len(ds)>1:
            ds=[cat(ds[i],ds[i+1]) if i+1<len(ds) else ds[i] for i in range(0,len(ds),2)]
        alt=ds[0]
        assert np.linalg.norm(A-alt)/np.linalg.norm(alt)<1e-8
        x,q=radiation(A,z,ids); y,_=radiation(alt,z,ids)
        assert np.linalg.norm(x-y)<1e-7
        ss[f'taper_{a}']=x
        result[a]['taper']={**q,**powers(x,ext,extra)}
        del D,ds,A,alt
    anchor_diff=None
    if f==ANCHOR:
        import csv
        src=base/'contrast_edge/H34_22x4_5925_AP_pnc.csv'
        by={(int(r['orientation']),r['kind'],r['launch_side']):r for r in csv.DictReader(src.open())}
        cols={'intended':'intended_power','transmitted':'total_transmitted','reflected':'total_reflected'}
        anchor_diff=max(abs(v[k]-float(by[a,b,s][c])) for a,b,s,v in
                        [(a0,kind,side,result[a][kind][side]) for a,a0 in [(0,100),(45,110)]
                         for kind in ('straight','taper') for side in ('left','right')] for k,c in cols.items())
        # Keep both the independent candidate anchor and the historical anchor even if distinct.
        print('ARCHIVED_ANCHOR_POWER_DELTA',anchor_diff,flush=True)
    save(dest/'S.npz',**ss)
    write(dest/'receipt.json',dict(pins=pins,sections=receipts,raw_sha256=digest(dest/'S.npz'),
          results=result,archived_anchor_max_power_delta=anchor_diff,scope='Reconstructed independent curved candidate; section mesh bytes not claimed equal to historical H34.'))
    for key,fn in paths.items():
        assert read(fn.with_suffix('.json'))['raw_sha256']==digest(fn)
        fn.unlink()
    print(f,'SEALED',digest(dest/'receipt.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('frequency',type=int,nargs='+')
    args=p.parse_args().frequency
    assert len(set(args))==len(args) and set(args)<=ALLOW
    control=read(HERE/'h34_edge_reconstructed'/str(ANCHOR)/'receipt.json')
    assert control['archived_anchor_max_power_delta']<5e-4
    assert control['pins']['geometry']==digest(HERE/'plan_h34_recovery_AP_pnc.py')
    assert control['pins']['solver']==digest(HERE/'mei_restore_dense_v3_AP_pnc.py')
    assert control['pins']['assembly']==digest(HERE/'curved_batched_validate_AP_pnc.py')
    data=lead_data()
    for f in args:
        point(f,data)
