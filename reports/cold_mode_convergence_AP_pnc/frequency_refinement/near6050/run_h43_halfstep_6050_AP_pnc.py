"""Paired off-grid H43 body refinement, separate from 81-point sweep. Athul Prem | _AP_pnc."""
from pathlib import Path
import sys

import mei_restore_dense_v3_AP_pnc as d

ALLOWED = {6047500,6052500}

def main(args):
    fs=tuple(map(int,args))
    if not fs or len(set(fs))!=len(fs) or not set(fs)<=ALLOWED:
        raise ValueError("Provide unique frequencies from the two preselected half-steps.")
    d.run=d.here/'replay_h43_halfstep_6050'
    d.run.mkdir(exist_ok=True)
    root=d.lead/'halfstep_6050_v3'
    expected=dict(source=d.digest(d.here/'verify_h43_halfstep_6050_leads_AP_pnc.py'),
                  engine=d.digest(Path(d.__file__)),
                  lead=d.digest(d.lead/'receipt_AP_pnc.json'),
                  anchors=d.digest(d.base/'H43_tracked_modes_AP_pnc.csv'))
    for f in fs:
        stamps={}
        for a in (0,45):
            p=root/f'a{a}_AP_pnc.json'
            x=d.read(p)
            assert x['pins']==expected and str(f) in x['rows']
            assert len(x['links'])==4
            for l in x['links']:
                assert len(l['directions'])==4
                assert all(y['min_best']>.99 and y['max_runner_up']<.95 for y in l['directions'])
            z,ids,ext,extra=d.modes(a,f)
            assert list(ext)==x['rows'][str(f)]['extensional']
            assert list(extra)==x['rows'][str(f)]['extra']
            stamps[a]=d.digest(p)
        d.point(f)
        path=d.run/str(f)
        m=d.read(path/'receipt.json')
        assert m['raw_sha256']==d.digest(path/'S.npz')
        overlay=dict(frequency_kHz=f, source=d.digest(Path(__file__)), lead_manifests=stamps,
                     main_engine_receipt=d.digest(path/'receipt.json'),
                     scope='Paired half-step H43 point; not part of the strict baseline grid.')
        d.write(path/'offgrid_manifest_AP_pnc.json',overlay)

if __name__=='__main__':
    main(sys.argv[1:])
