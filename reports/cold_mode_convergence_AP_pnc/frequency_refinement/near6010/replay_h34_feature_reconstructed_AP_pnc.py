"""Independent raw readback of H34/22x4 paired frequency-feature reconstruction, Athul Prem | _AP_pnc."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from replay_h43_archive_AP_pnc import compute, digest, load

FREQ={6005000,6007500,6010000,6012500,6015000,6045000,6047500,6050000,6052500,6055000}
SOURCE='711c28ef4f5f0657bc82a3068ebcd0a4bf291f9d2ed4810d317cfd9c2b357680'
GEO='0b6490d83b8c191020afe2a12cd349a98506dafb35b162191a15fb201095bf07'
PREFLIGHT='abc620e4909eea0c147274b61c1434453483203838cb1c4c73f9eba34bdfff71'
ASSEMBLY='90f92f4009dff8062fe0cdc9bd852e961873b2244b9ef575f984bd1e1320e1f1'
SOLVER='ae9d97f49e84d9b471382f114d3a3caf767864bae2267d0a1cc99b2a6ae46110'

def point(path, lead_root, leads):
    f=int(path.name)
    r=load(path/'receipt.json')
    p=r['pins']
    assert f in FREQ and p['frequency_kHz']==f
    assert p==dict(frequency_kHz=f, source=SOURCE, geometry=GEO, leads=leads, solver=SOLVER, assembly=ASSEMBLY)
    assert set(r['sections'])=={f's{i:02d}.npz' for i in range(14)}
    sections=[]
    for fn,pin in r['sections'].items():
        j=path/Path(fn).with_suffix('.json')
        s=load(j)
        assert digest(j)==pin and s['pins']==p and len(s['raw_sha256'])==64
        g=s['geo']
        assert g['j_bound']<.5 and g['volume_rel_diff']<1e-6 and g['n_dof']<75000
        assert len(g['coords'])==len(g['cells'])==64
        assert set(s['checks'])=={'0','45'}
        assert all(v['solve_residual']<1e-9 and v['skew']<1e-9 for v in s['checks'].values())
        sections.append(tuple(g['section_nm']))
    assert len(set(sections))==14
    assert digest(path/'S.npz')==r['raw_sha256']
    values={}
    with np.load(path/'S.npz',allow_pickle=False) as z:
        assert set(z.files)=={f'{t}_{a}' for a in (0,45) for t in ('straight','taper')}
        for a,n in [('0',14),('45',15)]:
            q=r['results'][a]
            ml=lead_root/f'h34_native_feature_a{a}_AP_pnc.json'
            trace=load(ml)
            assert digest(ml)==leads[a] and trace['source']==PREFLIGHT
            for t in ('extensional','extra'):
                ref=trace['frequencies'][str(f)][t]
                assert q[t][:3]==ref[:3] and q[t][3]>1-1e-8
            for t in ('straight','taper'):
                key=f'{t}_{a}'
                S=z[key]
                assert S.shape==(2*n,2*n)
                v,u=compute(S,*q['extensional'][:2],*q['extra'][:2])
                saved=q[t]
                assert abs(u-saved['full_unitarity_defect'])<1e-13 and saved['radiating_residual']<1e-8
                for side,x in v.items():
                    assert all(abs(pw-saved[side][k])<1e-13 for k,pw in x.items())
                    if t=='straight':
                        assert saved['all_mode_phase_error']<.03 and x['intended']>.9999
                values[key]=v
    x,y=(values[f'taper_{a}']['left']['intended'] for a in (0,45))
    return dict(frequency_kHz=f,receipt_sha256=digest(path/'receipt.json'), raw_sha256=r['raw_sha256'],
                lead_manifest_sha256=leads, signed_contrast_dB=10*math.log10(y/x),
                contrast_margin=y-10*x, target_pass=y>=max(.5,10*x), power=values)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lead_root',type=Path)
    p.add_argument('lead_hash_100')
    p.add_argument('lead_hash_110')
    p.add_argument('points',nargs='+',type=Path)
    a=p.parse_args()
    keys={int(x.name) for x in a.points}
    assert len(a.points)==len(keys) and keys<=FREQ
    hashes={'0':a.lead_hash_100,'45':a.lead_hash_110}
    assert all(len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in hashes.values())
    print(json.dumps([point(x,a.lead_root,hashes) for x in sorted(a.points)],indent=2))
