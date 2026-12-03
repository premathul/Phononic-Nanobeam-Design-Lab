"""Sharp intended-mode range at one frequency for any contractive 2-port return.
Both extra channels may be connected together; retained ports are unchanged.
a=G(v+Ha) is achievable iff ||a||<=||v+Ha||: choose a b^H/||b||².
Completing the square gives the ellipsoid of all attainable a.
Each tested single launch may have its own optimal G. No frequency claim.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

def bounds(S, rec):
    m=len(S)//2
    ie,oe=rec['extra'][:2]
    il,ir=rec['extensional'][:2]
    ainds=[ie,m+oe]; binds=[oe,m+ie]
    A=np.delete(np.arange(2*m),ainds)
    B=np.delete(np.arange(2*m),binds)
    H=S[np.ix_(binds,ainds)]
    E=np.eye(2,dtype=complex)
    Q=E-H.conj().T@H
    assert np.linalg.eigvalsh(Q)[0]>1e-7
    assert np.linalg.norm(S.conj().T@S-np.eye(2*m),2)<1e-7
    case=[]
    for ii,oo in ((il,m+il),(m+ir,ir)):
        v=S[binds,ii]; u=S[oo,ainds]; t=S[oo,ii]
        ac=np.linalg.solve(Q,H.conj().T@v)
        w=np.linalg.solve(Q,u.conj())
        q=float(np.real(np.vdot(v,v)+np.vdot(ac,Q@ac)))
        R=np.sqrt(q*float(np.real(u@w)))
        C=t+u@ac
        lo=max(0,abs(C)-R)
        hi=abs(C)+R
        assert lo-1e-12<=abs(t)<=hi+1e-12
        errs=[]
        # Reconstruct reachable endpoints with explicit passive G and a
        # different linear solve; verify retained and absorbed flux together.
        phase=C/abs(C) if C else 1
        for z,i in ((phase*R,hi),(-phase*min(R,abs(C)),lo)):
            a=ac+w*(z/(u@w))
            b=v+H@a
            G=np.outer(a,b.conj())/np.vdot(b,b)
            assert np.linalg.norm(G,2)<=1+1e-9
            bet=np.linalg.solve(E-H@G,S[np.ix_(binds,A)])
            F=S[np.ix_(B,A)]+S[np.ix_(B,ainds)]@G@bet
            err=np.linalg.norm(F.conj().T@F+bet.conj().T@(E-G.conj().T@G)@bet-np.eye(len(A)),2)
            assert err<1e-7
            idx=np.where(A==ii)[0].item(),np.where(B==oo)[0].item()
            assert abs(abs(F[idx[1],idx[0]])-i)<1e-10
            errs.append(float(err))
        case.append(dict(intended_power_lower=lo**2,intended_power_upper=hi**2,
                         matched_power=abs(t)**2,max_flux_closure_defect=max(errs)))
    return case

def run(path):
    r=json.loads((path/'receipt.json').read_text())
    d=hashlib.sha256((path/'S.npz').read_bytes()).hexdigest()
    assert d==r['raw_sha256']
    with np.load(path/'S.npz',allow_pickle=False) as n:
        cases={i:bounds(n[f'taper_{i}'],r['results'][i]) for i in ('0','45')}
    contrast=[]
    for c0,c45 in zip(cases['0'],cases['45']):
        contrast.append([float(10*np.log10(c45['intended_power_lower']/c0['intended_power_upper'])) if c45['intended_power_lower'] else None,
                         float(10*np.log10(c45['intended_power_upper']/c0['intended_power_lower'])) if c0['intended_power_lower'] else None])
    return dict(matrix_sha256=d, cases=cases, contrast_dB=contrast)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('packet',type=Path)
    print(json.dumps(run(p.parse_args().packet),indent=2))
