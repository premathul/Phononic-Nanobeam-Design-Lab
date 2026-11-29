"""Check index-matched duplicate H43 complex S and robust four-entry cycles."""
import argparse
import json
from pathlib import Path
import numpy as np
from replay_h43_archive_AP_pnc import digest, load, replay


def compare(center, checkpoint):
    archived = center / 'six_GHz_S_AP_pnc.npz'
    meta = load(center / 'six_GHz_receipt_AP_pnc.json')
    archived_sha = digest(archived)
    assert meta['payload_sha256'] == archived_sha
    rebuilt = replay(checkpoint)
    assert rebuilt['frequency_Hz'] == 6000000000
    result = {}
    floor = 1e-5
    with np.load(archived, allow_pickle=False) as old, np.load(
            checkpoint / 'S.npz', allow_pickle=False) as new:
        for tag, r in meta['keys'].items():
            if r['mesh'] != 'H43':
                continue
            angle = '0' if r['orientation'] == '[100]' else '45'
            kind = 'taper' if r['kind'] == 'patterned' else 'straight'
            newtag = f'{kind}_{angle}'
            current = load(checkpoint/'receipt.json')['results'][angle]['extensional']
            assert tuple(current[:2]) == (r['left_index'], r['right_index'])
            A, B = old[tag], new[newtag]
            assert A.shape == B.shape and np.isfinite(A).all() and np.isfinite(B).all()
            delta = float(np.max(abs(A-B)))
            assert delta < 1e-10
            use = (abs(A)>floor) & (abs(B)>floor)
            q = np.zeros_like(A)
            q[use] = B[use]/A[use]
            q[use] /= abs(q[use])
            phase = []
            for i in range(A.shape[0]):
                for j in range(i):
                    z = q[i,use[i]&use[j]] * np.conj(q[j,use[i]&use[j]])
                    k,l = np.triu_indices(len(z),1)
                    phase.extend(np.angle(z[k]*np.conj(z[l])))
            result[newtag] = dict(max_absolute_complex_entry_difference=delta,
                                  max_absolute_amplitude_difference=float(np.max(abs(abs(A)-abs(B)))),
                                  robust_cycle_count=len(phase),
                                  max_robust_cycle_phase_rad=max(map(abs,phase)) if phase else None)
    assert set(result)=={'taper_0','taper_45','straight_0','straight_45'}
    return dict(frequency_Hz=6000000000, archived_raw_sha256=archived_sha,
                rebuilt_raw_sha256=rebuilt['raw_sha256'],
                scope='Same-mesh single-anchor direct index audit; not a cross-frequency phase gauge.',
                robust_entry_min_abs=floor, checks=result)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('center',type=Path)
    ap.add_argument('checkpoint',type=Path)
    a = ap.parse_args()
    print(json.dumps(compare(a.center,a.checkpoint),indent=2))
