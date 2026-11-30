"""Matched straight-beam control and tracked index regression, Athul Prem | _AP_pnc."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from replay_h43_archive_AP_pnc import FREQ, digest, load, replay


def audit(paths, track, partial=False):
    lead={(int(r['frequency_Hz']),int(r['crystal_rotation_deg'])):r for r in csv.DictReader(track.open())}
    assert set(lead)=={(f,a) for f in FREQ for a in (0,45)}
    seen={}
    mx={}
    for p in paths:
        r=replay(p)
        f=r['frequency_Hz']
        assert f not in seen
        seen[f]=p
        d=load(p/'receipt.json')
        for a in (0,45):
            y=lead[f,a]
            x=d['results'][str(a)]
            for b,tag in [('extensional','ext'),('extra','added')]:
                i,j,k,_=x[b]
                assert (i,j)==(int(y[f'{tag}_forward_index_0']),int(y[f'{tag}_backward_index_0']))
                assert abs(k-float(y[f'{tag}_k_rad_m'])) < .01
            u=x['straight']['all_mode_phase_error']
            for side,power in r['powers'][f'straight_{a}'].items():
                vals=dict(intended_defect=abs(1-power['intended']),
                          transmitted_defect=abs(1-power['transmitted']),
                          reflected=power['reflected'], other_forward=power['other_mode_T'],
                          phase_proxy_complex_distance=u)
                for key,v in vals.items():
                    if key not in mx or v>mx[key]['value']:
                        mx[key]=dict(value=v,frequency_Hz=f,angle_degrees=a,side=side)
    if not partial:
        assert set(seen)==FREQ,'Full baseline required'
    f0,f=5900000000,5905000000
    assert f0 in seen and f in seen
    old=load(seen[f0]/'receipt.json')['results']['0']['extensional']
    new=load(seen[f]/'receipt.json')['results']['0']['extensional']
    assert old[:2]==[8,8] and new[:2]==[7,7] and 0<new[2]-old[2]<20000
    with np.load(seen[f]/'S.npz',allow_pickle=False) as packet:
        S=packet['straight_0']
        old_i,old_j=old[:2]
        i,j=new[:2]
        m=S.shape[0]//2
        result=dict(correct_intended=float(abs(S[m+j,i])**2),
                    obsolete_readout_power=float(abs(S[m+old_j,i])**2),
                    wrong_matched_pair_power=float(abs(S[m+old_j,old_i])**2),
                    obsolete_readout_upper_bound=float(np.sum(np.delete(abs(S[m:,i])**2,j))))
    assert result['correct_intended']>.9999 and result['wrong_matched_pair_power']>.9999
    assert result['obsolete_readout_power']<=result['obsolete_readout_upper_bound']<1e-9
    return dict(scope='Mesh-discrete raw replay. Baseline phase proxy is complex through-amplitude distance, not a certified phase error.',
                matched_pairs=len(seen), launches=len(seen)*4, partial=set(seen)!=FREQ,
                track_sha256=digest(track),maxima=mx,rank_change_5900_to_5905=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('track',type=Path)
    p.add_argument('points',nargs='+',type=Path)
    p.add_argument('--partial',action='store_true',help='Internal QA only')
    a=p.parse_args()
    print(json.dumps(audit(a.points,a.track,a.partial),indent=2))
