"""Independent readback of the two H43 half-step calculations; does not alter the baseline grid."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from replay_h43_archive_AP_pnc import LAYOUT, LEAD, V3, compute, digest, load

FREQ = {6047500, 6052500}
LEADFILES = {
    '0': 'b04914df7051afe7e604c49604909c8dc295b5bf1dd6ea67cbdc6e130780585a',
    '45': '6a475a244c829b2e0316d9747df1faf712a55be8b4567a9f309e61c8027c6a69',
}
SOURCE = '0de9e579489e8e53a2e55fd927900aebadefd2aa38436bf69798e47eab14183f'
ANCHORS = 'e4ee13fc5172b84cf230032d78e74632567c9a8ad2dbe9c1a7ec2c7ac3045d17'


def replay(point, leads):
    f = int(point.name)
    assert f in FREQ
    rec, raw = point/'receipt.json', point/'S.npz'
    audit = load(point/'offgrid_manifest_AP_pnc.json')
    assert audit['frequency_kHz'] == f and audit['source'] == SOURCE
    assert audit['main_engine_receipt'] == digest(rec) and audit['lead_manifests'] == LEADFILES
    x = load(rec)
    assert x['pins'] == dict(source=V3, layout=LAYOUT, lead=LEAD,
                             mode_anchors=ANCHORS, frequency_kHz=f)
    assert digest(raw) == x['raw_sha256'] and len(x['section_pins']) == 15
    assert set(x['section_pins']) == {f'k{i:02d}.npz' for i in range(15)}
    for key, section_hash in x['section_pins'].items():
        j = load(point/Path(key).with_suffix('.json'))
        assert j['pins'] == x['pins'] and j['raw_sha256'] == section_hash
        assert len(section_hash) == 64 and set(j['checks']) == {'0', '45'}
        assert all(0 <= m['solve_residual'] < 1e-9 and 0 <= m['skew'] < 1e-9
                   for m in j['checks'].values())
    results = {}
    with np.load(raw, allow_pickle=False) as s:
        assert set(s.files) == {'straight_0', 'straight_45', 'taper_0', 'taper_45'}
        for a, n in (('0', 14), ('45', 15)):
            lp = leads/f'a{a}_AP_pnc.json'
            assert digest(lp) == LEADFILES[a]
            row = load(lp)['rows'][str(f)]
            y = x['results'][a]
            for tag in ('extensional', 'extra'):
                assert y[tag] == row[tag] and y[tag][3] > 1-1e-8
            for body in ('straight', 'taper'):
                key = f'{body}_{a}'
                S = s[key]
                assert S.shape == (2*n, 2*n)
                values, u = compute(S, *y['extensional'][:2], *y['extra'][:2])
                saved = y[body]
                assert abs(u-saved['full_unitarity_defect']) < 1e-13
                assert saved['radiating_residual'] < 1e-8
                for side, powers in values.items():
                    assert all(abs(v-saved[side][k]) < 1e-13 for k, v in powers.items())
                    if body == 'straight':
                        assert saved['all_mode_phase_error'] < .03 and powers['intended'] > .9999
                results[key] = values
    contrast = 10*math.log10(results['taper_45']['left']['intended'] /
                             results['taper_0']['left']['intended'])
    return dict(frequency_kHz=f, receipt_sha256=digest(rec), raw_sha256=digest(raw),
                lead_manifest_sha256=LEADFILES, signed_contrast_dB=contrast, powers=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('leads', type=Path)
    p.add_argument('points', type=Path, nargs=2)
    a = p.parse_args()
    assert {int(x.name) for x in a.points} == FREQ
    print(json.dumps([replay(x, a.leads) for x in sorted(a.points)], indent=2))
