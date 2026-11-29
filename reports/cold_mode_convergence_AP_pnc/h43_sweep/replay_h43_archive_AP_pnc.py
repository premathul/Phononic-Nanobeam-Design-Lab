"""Independent raw S replay. Requires only NumPy. No output for missing points."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

V2='e08cfba5512b9cff1c12c089f39d30e2deed8009c87bc64223bb1dc02501a51b'
V3='ae9d97f49e84d9b471382f114d3a3caf767864bae2267d0a1cc99b2a6ae46110'
LAYOUT='f008f4b259ce44f866cfb9df04daa0e39c38ffb62c9967dd8f53c7fd57242f8f'
LEAD='cfaff6235201edc5b971904b62b5c17b4eaaac2467e3c0655a84d70d4cd73833'
FREQ=set(range(5800000000,6200000001,5000000))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_text())
def compute(S,i,j,g,h):
    m=S.shape[0]//2
    assert m in (14,15) and S.shape==(2*m,2*m) and S.dtype==np.complex128 and np.isfinite(S).all()
    assert 0<=i<m and 0<=j<m and 0<=g<m and 0<=h<m and i!=g and j!=h
    u=float(np.max(abs(np.linalg.eigvalsh(S.conj().T@S-np.eye(len(S))))))
    assert u<1e-7
    r={}
    for key,c,d,l,t in [('left',i,m+j,h,m+g),('right',m+j,i,m+g,h)]:
        p=abs(S[:,c])**2
        q=p[:m] if c>=m else p[m:]
        s=p[m:] if c>=m else p[:m]
        assert abs(p.sum()-1.)<1e-7
        r[key]=dict(intended=float(p[d]),transmitted=float(q.sum()),reflected=float(s.sum()),
                    other_mode_T=float(q.sum()-p[d]),extra_T=float(p[t]),extra_R=float(p[l]))
    assert abs(r['left']['intended']-r['right']['intended'])<1e-8
    return r,u

def replay(point):
    x=load(point/'receipt.json'); raw=point/'S.npz'; pins=x['pins']; f=pins['frequency_kHz']*1000
    assert f==int(point.name)*1000 and f in FREQ
    assert pins['source'] in (V2,V3) and pins['layout']==LAYOUT and pins['lead']==LEAD
    assert len(x['section_pins'])==15 and all(len(h)==64 for h in x['section_pins'].values())
    assert digest(raw)==x['raw_sha256']
    powers={}; hashes={}
    with np.load(raw,allow_pickle=False) as z:
        assert set(z.files)=={f'{b}_{a}' for b in ('straight','taper') for a in (0,45)}
        for a,m in [('0',14),('45',15)]:
            old=x['results'][a]; i,j=old['extensional'][:2];g,h=old['extra'][:2]
            for sense in ('extensional','extra'):assert old[sense][3]>1-1e-8
            for kind in ('straight','taper'):
                tag=f'{kind}_{a}'; S=z[tag]
                assert S.shape==(2*m,2*m)
                hashes[tag]=hashlib.sha256(np.ascontiguousarray(S,dtype='<c16').tobytes()).hexdigest()
                val,u=compute(S,i,j,g,h); rec=old[kind]
                assert abs(u-rec['full_unitarity_defect'])<1e-13 and rec['radiating_residual']<1e-8
                for side,row in val.items():
                    for k,v in row.items():assert abs(v-rec[side][k])<1e-13,(f,a,kind,side,k)
                if kind=='straight':
                    assert rec['all_mode_phase_error']<.03
                    assert min(val[s]['intended'] for s in val)>.9999
                powers[tag]=val
    contrast=10*math.log10(powers['taper_45']['left']['intended']/powers['taper_0']['left']['intended'])
    return dict(frequency_Hz=f,mesh='H43/20x3/rim40',scope='One paired sampled frequency; no interval assertion.',
                array_sha256_little_endian_c128=hashes,raw_sha256=digest(raw),receipt_sha256=digest(point/'receipt.json'),
                contrast_dB=contrast,powers=powers)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('points',type=Path,nargs='+');a=ap.parse_args()
    data=[replay(p) for p in a.points];fs=[r['frequency_Hz'] for r in data]
    assert len(set(fs))==len(fs)
    print(json.dumps(sorted(data,key=lambda r:r['frequency_Hz']),indent=2))
