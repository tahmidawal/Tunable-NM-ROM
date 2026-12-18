"""Cross-panel consistency and failure checks independent of the simulation."""
from pathlib import Path
import numpy as np
from audit2 import JOBS


def evidence(raw):
    paths={panel:Path("runs")/a/"output" for panel,a in JOBS.items()}
    original=Path("runs/n2l/output")
    with np.load(original/"weights.npz") as u, np.load(paths["learnL"]/"weights.npz") as v:
        change=max(float(abs(u[k]-v[k]).max()) for k in u if k not in ("loss","refine","spectrum"))
    assert change<1e-10
    ref_gap=0.
    invalid=0
    for kind in "LT":
        train=raw["learn"+kind]
        for i,params in enumerate(train["test"]):
            file=f"case{i}.npz"
            if kind=="L":
                with np.load(original/file) as failed:
                    q=failed["40_24_512_1"]
                    assert np.array_equal(params,failed["params"])
                    invalid+=int(not np.isfinite(q).all() or np.max(abs(q))>1e140)
            with np.load(paths["learn"+kind]/file) as base:
                for panel in ("extra","match","challenge"):
                    with np.load(paths[panel+kind]/file) as other:
                        for name in ("proj64","rem64","amp64","norm64"):
                            section=slice(-1,None) if panel in ("match","challenge") else slice(None)
                            ref_gap=max(ref_gap,float(np.max(abs(base[name][section]-other[name]))))
                        if panel=="extra":
                            np.testing.assert_allclose(base["40_96_512_1"],other["40_96_512_1"],
                                                       rtol=1e-10,atol=1e-12)
        for panel in ("ref","extra","match","challenge"):
            assert train["test"]==raw[panel+kind]["test"]
    with np.load(paths["refL"]/"case0.npz") as data, np.load(paths["scaleL"]/"case0.npz") as sample:
        ref_gap=max(ref_gap,float(np.max(abs(data["ref"][-1:]-sample["ref"]))))
    assert invalid==len(raw["learnL"]["test"]) and ref_gap<1e-8
    return dict(weight_change=change,invalid=invalid,reference_gap=ref_gap)
