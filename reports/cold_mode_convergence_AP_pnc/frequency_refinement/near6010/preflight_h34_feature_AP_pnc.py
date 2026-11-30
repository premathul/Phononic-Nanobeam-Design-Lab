"""Qualify reconstructed native 22×4 trace against archived SAFE roots and mode IDs."""
from pathlib import Path
from math import sqrt
import numpy as np
from scipy.sparse import csr_matrix
from skfem import Basis, ElementTetP2, ElementVector
from plan_h34_recovery_AP_pnc import build
from mei_restore_dense_v3_AP_pnc import read, write, base, digest
from phononic.elasticity_AP_pnc import ElasticSystem
from phononic.material_AP_pnc import CubicMaterial
from phononic.port_modes_AP_pnc import assemble_port, solve_port_modes

HERE=Path(__file__).resolve().parent
FREQ=[6000000,6005000,6007500,6010000,6012500,6015000,6020000,6025000,6030000,6035000,6040000,6045000,6047500,6050000,6052500,6055000]

def make_port(mesh,a):
    b=Basis(mesh,ElementVector(ElementTetP2()),elements=np.array([0],dtype=int))
    c,s=np.cos(np.deg2rad(-a)),np.sin(np.deg2rad(-a))
    m=CubicMaterial(132.57e9,49.79e9,68.65e9,5340.2,np.array([[c,-s,0],[s,c,0],[0,0,1]]))
    Z=csr_matrix((b.N,b.N))
    p=assemble_port(ElasticSystem(mesh,b,Z,Z),m,max_dofs=1600)
    assert p.basis.N==1215
    return p

def modes(p,a,fr,anchor,prev):
    z=solve_port_modes(p,fr*1e3)
    ids=[j[z.propagating[j]] for j in (z.positive_indices,z.negative_indices)]
    n=14+(a==45)
    assert [len(j) for j in ids]==[n,n] and max(z.relative_residuals)<1e-10
    U=[z.displacements[:,i] for i in ids]
    M=p.M
    def normalized(A):
        return A/np.sqrt(np.sum(A.conj()*(M@A),axis=0).real)
    U=[normalized(A) for A in U]
    data={}
    for tag, rec in anchor['rows'].items():
        if prev is None:
            both=rec['fine_rank']
        else:
            both=[]
            for V,q in zip(U,prev[tag]):
                o=np.abs(V.conj().T@(M@q))
                ii=int(o.argmax())
                assert o[ii]>.99 and np.partition(o,-2)[-2]<.95
                both.append(ii)
        pp,nn=both
        k=z.wavenumbers_rad_m[ids[0][pp]]
        assert abs(k+z.wavenumbers_rad_m[ids[1][nn]])<1e-4
        rev=abs(U[1][:,nn].conj()@(M@U[0][:,pp].conj()))
        assert rev>1-1e-8 and abs(k.imag)<1e-4
        if prev is None: assert abs(k.real-rec['fine_k'])<.01
        if fr in (5925000,5930000):
            m=read(base/f'contrast_edge/H34_22x4_{fr//1000}_receipt_AP_pnc.json')
            src=m['sources'][f'a{a}_taper']
            if tag=='extensional': assert src['mode_indices']==[n,pp,nn]
        data[tag]=[pp,nn,float(k.real),float(rev)]
    return z,ids,U,data

if __name__=='__main__':
    m,geo=build((500.,),4)
    for a in (0,45):
        p=make_port(m,a)
        k0=read(base/f'cross_mesh_{a}_AP_pnc.json')
        safe=read(base/f'receipts/y22_z4_a{a}_AP_pnc.json')
        out={}; prev=None
        for f in FREQ:
            z,ids,U,r=modes(p,a,f,k0,prev)
            if f==6000000:
                expected=next(x for x in safe['rows'] if x['frequency_kHz']==f)
                np.testing.assert_allclose(np.sort(z.wavenumbers_rad_m[ids[0]].real),
                                           np.sort(expected['k_rad_m']),rtol=1e-9,atol=.01)
            prev={tag:[U[0][:,v[0]],U[1][:,v[1]]] for tag,v in r.items()}
            out[f]=r
            print(a,f,r,flush=True)
        write(HERE/f'h34_native_feature_a{a}_AP_pnc.json',dict(geometry=geo,source=digest(Path(__file__)),
            anchor=digest(base/f'cross_mesh_{a}_AP_pnc.json'), frequencies=out))
