"""Replay the four sampled edge probes of the 4.2 K ideal taper. Author: Athul Prem | _AP_pnc."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def replay(S,n,i,j):
    assert S.shape==(2*n,2*n) and abs(np.linalg.norm(S.conj().T@S-np.eye(2*n),ord=2))<1e-7
    row={}
    for side,col,det,T,R in (('left',i,n+i,slice(n,None),slice(None,n)),('right',n+j,j,slice(None,n),slice(n,None))):
        pow=abs(S[:,col])**2
        row[side]=dict(intended_power=pow[det],total_transmitted=np.sum(pow[T]),total_reflected=np.sum(pow[R]))
        assert abs(sum(row[side][k] for k in ('total_transmitted','total_reflected'))-1)<2e-7
    return row
def same(v,r):
    assert all(abs(float(r[k])-x)<1e-13 for k,x in v.items())
def fine(f):
    s=f'H34_22x4_{f}'
    m=read(P/f'{s}_receipt_AP_pnc.json')
    for q,h in m['output_sha256'].items(): assert sha(P/q)==h
    with (P/f'{s}_AP_pnc.csv').open() as q: rows=list(csv.DictReader(q))
    with np.load(P/f'{s}_S_AP_pnc.npz',allow_pickle=False) as z:
        ret={}
        for a,o in ((0,'100'),(45,'110')):
            for case in ('taper','straight'):
                tag=f'a{a}_{case}'
                r=replay(z[tag],*m['sources'][tag]['mode_indices'])
                for side,v in r.items():
                    hit=[x for x in rows if (x['orientation'],x['kind'],x['launch_side'])==(o,case,side)]
                    assert len(hit)==1
                    same(v,hit[0])
                    if case=='straight': assert v['intended_power']>.9999
                if case=='taper':ret[a]=r['left']['intended_power']
    return ret
def common(f):
    p=P/str(f); doc=read(p/'checked_AP_pnc.json'); ret={}
    for a in (0,45):
        br=read(P/f'bridge_a{a}_5925_5930_AP_pnc.json')['modes'][str(f)]['forward']['extensional']
        idx=[br[k] for k in ('count','positive_order','negative_order')]
        for case in ('taper','straight'):
            s=p/f"{case}_{a}{'_1536' if case=='straight' else ''}_AP_pnc.npz"
            m=doc['orientations'][str(a)][case]
            assert sha(s)==m['raw_sha256']
            with np.load(s,allow_pickle=False) as z: r=replay(z['S'],*idx)
            for side,v in r.items():
                same(v,m['metrics'][side])
                if case=='straight': assert v['intended_power']>.9999
            if case=='taper':ret[a]=r['left']['intended_power']
    return ret
if __name__=='__main__':
    for f,ret in ((5925,fine(5925)),(5927,common(5927000)),(5928,common(5928000)),(5930,fine(5930))):
        a,b=ret[0],ret[45]; db=10*math.log10(b/a)
        assert b>.5 and (db>=10)==(f<5928)
        print(f'{f/1000:.3f} GHz: {a:.8f}, {b:.8f}; {db:.6f} dB')
