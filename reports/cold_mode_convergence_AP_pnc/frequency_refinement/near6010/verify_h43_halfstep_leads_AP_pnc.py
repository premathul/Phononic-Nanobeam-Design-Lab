"""Verify half-step lead mode identity against both 5 MHz anchors. Athul Prem | _AP_pnc."""
import numpy as np
import mei_restore_dense_v3_AP_pnc as d
from replay_h43_archive_AP_pnc import replay


def main():
    out = d.lead/'halfstep_6010_v3'
    out.mkdir(exist_ok=True)
    pins = dict(source=d.digest(d.Path(__file__)), engine=d.digest(d.Path(d.__file__)),
                lead=d.digest(d.lead/'receipt_AP_pnc.json'),
                anchors=d.digest(d.base/'H43_tracked_modes_AP_pnc.csv'))
    fs = (6005000, 6007500, 6010000, 6012500, 6015000)
    for a in (0,45):
        M = d.constants[a]['M']
        states, rows = {}, {}
        for f in fs:
            z, sides, ext, extra = d.modes(a,f)
            ind = np.array([ext[:2],extra[:2]])
            U = []
            for side in sides:
                v = z.displacements[:, side]
                U.append(v / np.sqrt(np.sum(v.conj() * (M @ v), axis=0).real))
            row = dict(extensional=ext, extra=extra, count=len(sides[0]),
                       max_eigen_residual=float(max(z.relative_residuals)))
            if f in (6005000,6010000,6015000):
                path = d.here/('replay_dense_v2' if f==6010000 else 'replay_dense_v3')/str(f)
                frozen = d.read(path/'receipt.json')['results'][str(a)]
                payload = replay(path)
                assert list(ext[:2]) == frozen['extensional'][:2]
                assert list(extra[:2]) == frozen['extra'][:2]
                row['h43_receipt_sha256'] = payload['receipt_sha256']
            states[f] = (ind, U)
            rows[f] = row

        links = []
        for lo,hi in zip(fs[:-1],fs[1:]):
            link = dict(lo_kHz=lo, hi_kHz=hi, directions=[])
            for f,g in ((lo,hi),(hi,lo)):
                xi,x = states[f]; yi,y = states[g]
                for j in range(2):
                    o = abs(x[j][:,xi[:,j]].conj().T @ (M @ y[j]))
                    best = o.max(axis=1)
                    second = np.partition(o,-2,axis=1)[:,-2]
                    assert (o.argmax(axis=1)==yi[:,j]).all()
                    assert min(best) > .99 and max(second) < .95
                    link['directions'].append(dict(from_kHz=f, to_kHz=g, signed_side=j,
                                                   min_best=float(min(best)),
                                                   max_runner_up=float(max(second))))
            links.append(link)
        path = out/f'a{a}_AP_pnc.json'
        data = dict(scope='H43 lead identity checks only, no taper response', pins=pins,
                    rows=rows, links=links)
        if path.is_file():
            assert d.read(path)==__import__('json').loads(__import__('json').dumps(data))
        else:
            d.write(path,data)
        print(a,d.digest(path), min(x['min_best'] for l in links for x in l['directions']),flush=True)


if __name__=='__main__':
    main()
