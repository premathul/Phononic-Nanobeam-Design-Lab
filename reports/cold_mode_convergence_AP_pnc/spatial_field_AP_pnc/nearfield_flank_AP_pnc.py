"""Bounded left-launch [100] flank replay using only the center's sealed K, M and maps."""
import argparse
import os
import resource
import numpy as np
from scipy.sparse import load_npz
import nearfield_6010_AP_pnc as model

H = model.HERE
center = model.dest
digest, read, write, save = model.digest, model.read, model.write, model.save

def flank_sections(p,z,keys,sealed,pins):
    out = {}
    flank = model.dest
    center_seal = center/'receipt.json'
    cs = read(center_seal)
    assert cs['scattering_power_vector_error'] < 1e-7
    assert digest(center/'energies.csv') == cs['sha']['energies.csv']
    for j,key in enumerate(keys):
        src = center/f's{j:02d}'
        ref = model.ref/f's{j:02d}.json'
        assert digest(ref) == sealed['sections'][f's{j:02d}.npz']
        ar = read(ref)
        ss = read(src/'receipt.json')
        assert ss['pins'] == cs['pins'] and ss['geo'] == ar['geo']
        for name,h in ss['sha'].items():
            assert digest(src/f'{name}.npz') == h
        op = flank/f's{j:02d}'
        op.mkdir(exist_ok=True)
        for n in ['K.npz','M.npz']:
            d = op/n
            if not d.exists():
                os.link(src/n,d)
            assert digest(d) == ss['sha'][n[:-4]]
        r, data = op/'receipt.json', op/'condensed.npz'
        pin = {**pins,'flank_adapter':digest(H/'nearfield_flank_AP_pnc.py'),
               'center_field':digest(center_seal),'center_coefficients':digest(src/'receipt.json'),
               'reference_section':digest(ref)}
        if not r.exists():
            with np.load(src/'condensed.npz',allow_pickle=False) as pkt:
                ids = pkt['ids']
            K,M = (load_npz(op/n) for n in ('K.npz','M.npz'))
            D,checks = model.schur(K,M,ids,model.w)
            save(data,D=D,ids=ids)
            write(r,dict(pins=pin,checks=checks,sha=digest(data)))
            del K,M,D
        hr=read(r)
        assert hr['pins']==pin and hr['sha']==digest(data)
        with np.load(data,allow_pickle=False) as a:
            out[key]=a['D']
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert peak<5_500_000
        print('SEALED_FLANK_SECTION',j,key,peak,flush=True)
    return out

def run(f):
    model.f=f
    model.w=2*np.pi*f*1e3
    model.ref=model.DIR/str(f)
    model.dest=H/f'nearfield_{f}_a0_AP_pnc'
    model.get_sections=flank_sections
    model.run()
    root=model.dest
    manifest={'flank_script':digest(H/'nearfield_flank_AP_pnc.py'),
              'field_receipt':digest(root/'receipt.json'),
              'center_field_receipt':digest(center/'receipt.json'),
              'frequency_kHz': f,
              'flank_section_receipts':{p.parent.name:digest(p) for p in sorted(root.glob('s*/receipt.json'))},
              'flank_displacements':{p.parent.name:digest(p) for p in sorted(root.glob('s*/displacements.npz'))}}
    assert len(manifest['flank_section_receipts'])==len(manifest['flank_displacements'])==14
    write(root/'flank_manifest.json',manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('frequency_kHz',type=int,choices=[6005000,6015000])
    run(p.parse_args().frequency_kHz)
