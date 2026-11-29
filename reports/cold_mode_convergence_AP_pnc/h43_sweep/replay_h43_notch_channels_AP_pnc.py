"""Check mass-overlap identities of dominant converted H43 [100] outputs."""
import json
import numpy as np
import mei_restore_dense_v3_AP_pnc as d
from replay_h43_archive_AP_pnc import replay

frequencies = (6005000, 6010000, 6015000)

def audit():
    M = d.constants[0]['M']
    def normalize(U):
        return U / np.sqrt(np.sum(U.conj()*(M@U),axis=0).real)
    def match(target, candidates, ranks):
        scores = abs(target[:, ranks].conj().T @ (M@candidates))
        idx = scores.argmax(axis=1)
        best = scores[np.arange(len(ranks)),idx]
        runner_up = np.partition(scores,-2,axis=1)[:,-2]
        assert min(best) > .99 and max(runner_up) < .95
        return idx.tolist(), best.tolist(), runner_up.tolist()
    samples, links, previous = [], [], None
    for f in frequencies:
        path = d.here / ('replay_dense_v2' if f == 6010000 else 'replay_dense_v3') / str(f)
        verified = replay(path)
        meta = d.read(path/'receipt.json')['results']['0']
        z, ids, ext, added = d.modes(0,f)
        assert list(ext[:2]) == meta['extensional'][:2]
        assert list(added[:2]) == meta['extra'][:2]
        plus, minus = (normalize(z.displacements[:,ids[j]]) for j in (0,1))
        rank = [3,4]
        recip, best, second = match(plus.conj(),minus,rank)
        reverse, _, _ = match(minus.conj(),plus,recip)
        assert (recip == rank and reverse == rank and max(abs(
            z.wavenumbers_rad_m[ids[0][rank]] + z.wavenumbers_rad_m[ids[1][recip]])) < 1e-4)
        k = z.wavenumbers_rad_m[ids[0][rank]].real
        if previous:
            for j, v in enumerate((plus,minus)):
                a, b, c = match(previous[j],v,rank)
                x, y, w = match(v,previous[j],a)
                assert a == x == rank
                links.append(dict(from_kHz=previous[2],to_kHz=f,signed_list=j,
                                  ranks=rank,overlap=b,runner_up=c,
                                  reverse_overlap=y,reverse_runner_up=w))
        previous = (plus, minus, f)
        with np.load(path/'S.npz',allow_pickle=False) as p:
            S=p['taper_0']; n=len(S)//2
            left, right = abs(S[:,ext[0]])**2, abs(S[:,n+ext[1]])**2
        samples.append(dict(frequency_kHz=f,raw_sha256=verified['raw_sha256'],
                            positive_k_rad_m=k.tolist(),reciprocal_overlap=best,
                            reciprocal_runner_up=second,
                            left_T=left[n+np.array(rank)].tolist(),
                            left_R=left[rank].tolist(),
                            right_T=right[rank].tolist(),
                            right_R=right[n+np.array(rank)].tolist()))
    changes = {name:(np.array(samples[1][name]) -
                    .5*(np.array(samples[0][name])+samples[-1][name])).tolist()
               for name in ('left_T','left_R','right_T','right_R')}
    return dict(scope='Same H43 [100] SAFE displacement shape branches, not a symmetry, pole or linewidth assignment.',
                ranks_zero_based=[3,4], engine_sha256=d.digest(d.Path(d.__file__)),
                lead_receipt_sha256=d.digest(d.lead/'receipt_AP_pnc.json'),
                source_sha256=d.digest(d.Path(__file__)), samples=samples,
                consecutive_shape_matches=links, center_minus_mean_shoulders=changes)

if __name__ == '__main__':
    print(json.dumps(audit(),indent=2))
