"""One closed panel per GPU. Execute from a snapshot, never the upstream lanes."""
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import jax
import jax.numpy as j
import numpy as np

OUT = Path("output")
PLAN = json.loads(Path("plan.json").read_text())
GATE = 1e-8


def write(name, obj):
    path = OUT / name
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, default=lambda x: np.asarray(x).tolist(), allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@jax.jit
def heat(x):
    return x @ x


def burn():
    x = j.ones((1536, 1536), j.float64)
    heat(x).block_until_ready()
    end = time.perf_counter() + PLAN["burn"]
    while time.perf_counter() < end:
        heat(x).block_until_ready()


@jax.jit
def score(y, ref, den):
    return j.linalg.norm((y-ref).reshape(len(y), -1), axis=1) / den


@jax.jit
def independent(y, ref, base):
    # Group by rows, then contract. Recompute normalization from physical fields.
    def sumsq(u):
        u = u.reshape(len(u), -1, u.shape[-1])
        return j.einsum('ijk,ijk->ij', u, u).sum(axis=1)
    return j.sqrt(sumsq(y-ref)/sumsq(base))


def specs(panel, cfg, mult, full=True):
    menu = {}
    for idx, (w, q, s) in enumerate(zip(cfg["widths"], cfg["rules"], cfg["steps"], strict=True)):
        menu[f"R{w}"] = dict(kind="model", width=w, rule=q, steps=s*mult, level=idx)
    if not full:
        return menu
    finest = menu[f"R{w}"]
    finer = {"b2":"gauss224", "b3":"lat131072", "n2":128, "sh":1152, "n3":80, "vl":160, "vt":160}
    menu["double"] = dict(finest, kind="sensitivity", steps=2*s*mult)
    menu["finer"] = dict(finest, kind="sensitivity", rule=finer[panel])
    for size, steps in itertools.product(*cfg["full"]):
        methods = ["cnr"] if panel.startswith("b") else ["strang"] if panel.startswith("v") else ["cnab2"]
        if panel == "n3" and steps <= 120:
            methods.append("rk4")
        for method in methods:
            shape = "x".join(map(str, size)) if isinstance(size, list) else str(size)
            menu[f"{method}_{shape}_{steps}"] = dict(kind="full", mesh=size, steps=steps, method=method)
    return menu


def choose(dev):
    pairs = [(case["base"][key], case["twice"][key]) for case in dev for key in case["base"]]
    failures = [sum(not pair[i]["valid"] for pair in pairs) for i in range(2)]
    ratios = [b["e"]/a["e"] for a, b in pairs if a["valid"] and b["valid"] and min(a["e"], b["e"]) > 0]
    ratio = float(np.exp(np.mean(np.log(ratios)))) if ratios else None
    better = failures[1] < failures[0] or (failures[1] == failures[0] and ratio is not None and ratio <= .95)
    return dict(multiplier=2 if better else 1, failures=failures, ratio=ratio, pairs=len(ratios))


class Panel:
    def __init__(self, name, smoke=False):
        self.name = name
        self.cfg = PLAN["panels"][name].copy()
        self.smoke = smoke
        self.solver = importlib.import_module(
            dict(b2="burgers", b3="burgers", n2="ns2", sh="ns2", n3="ns3", vl="kinetic", vt="kinetic")[name])
        self.audit = dict(max=0., swapped=0., shifted=0., checks=0, replays=0, controls={})
        self.dual = os.getenv("JR_DUAL")=="1"
        if self.dual:
            assert name=="b3" and (smoke or os.getenv("SLURM_JOB_NAME")=="jr_b3_2")
        info = dict(panel=name, config=self.cfg, backend=jax.default_backend(), x64=jax.config.jax_enable_x64,
                    precision=jax.config.jax_default_matmul_precision, commit=Path("COMMIT").read_text().strip(),
                    job=os.getenv("SLURM_JOB_ID"), gpu=jax.devices()[0].device_kind, jax=jax.__version__,
                    dev=[], held=[], audit=self.audit, complete=False, smoke=smoke)
        assert info["backend"] == "gpu" and info["x64"] and info["precision"] == "highest"
        print("x64=True precision=highest", info["gpu"], name)
        if not smoke:
            assert info["job"] and os.environ["SLURM_JOB_NAME"].startswith("jr_"+name+"_")
        self.info = info
        if self.dual:
            info["corrected_audit"] = dict(self.audit, controls={})
        self.adapter = self.solver.Adapter(name, self.cfg, info, smoke)

    def inspect(self, key, spec, call, label, timed, previous):
        reps = PLAN["reps"] if timed else 1
        if timed:
            warm = jax.block_until_ready(call())
            del warm
            burn()
        times = []
        # Time an uninterrupted block, then score those very outputs. No score-only rerun.
        raw = []
        for _ in range(reps):
            start = time.perf_counter()
            res = jax.block_until_ready(call())
            elapsed = time.perf_counter() - start
            if timed:
                times.append(elapsed)
            raw.append(res)
        rec,y0 = self.assess(key,spec,label,previous,raw,times,False)
        if self.dual and label.startswith("held"):
            old = (self.previous_corrected,previous[1]) if previous is not None else None
            alt,_ = self.assess(key,spec,label,old,raw,times,True)
            assert all(rec[k]==alt[k] for k in ("witnesses","iterations","failures","times"))
            rec["corrected"] = alt
        return rec,y0

    def assess(self,key,spec,label,previous,raw,times,corrected):
        is_model = spec["kind"] != "full"
        rec = dict(times=times, errors=[], checks=[], iterations=[], failures=[], valid=True, witnesses=[])
        ref = self.adapter.corrected if corrected else self.ref
        audit = self.info["corrected_audit"] if corrected else self.audit
        y0 = None
        for rep, (field, state, it, failed) in enumerate(raw):
            assert field.dtype == j.float64 and field.shape == ref.shape, (field.shape, ref.shape)
            rec["iterations"].append(int(it))
            rec["failures"].append(int(failed))
            primary = np.asarray(score(field, ref, self.den))
            if is_model:
                path = OUT / f"{label}_{key}_{rep}.npz"
                if not corrected:
                    np.savez_compressed(path, **{k:np.asarray(v) for k,v in state.items()})
                rec["witnesses"].append([path.name, sha(path)])
            if not np.isfinite(primary).all():
                rec["valid"] = False
                rec["errors"].append(None)
                rec["checks"].append(None)
                continue
            rebuilt = field
            if is_model:
                with np.load(path) as saved:
                    rebuilt = self.adapter.replay(spec, dict(saved))
                audit["replays"] += 1
            second = np.asarray(independent(rebuilt, ref, self.base))
            gap = float(j.max(score(rebuilt, field, self.den))) if is_model else 0.
            drift = float(np.max(abs(second-primary)))
            if not is_model and self.name == "n3" and primary.max() > 1 and second.max() > 1:
                # A3: these calls already fail the unit-error ceiling. Verify rejection
                # independently and retain the raw diagnostics outside scored records.
                assert np.isfinite(second).all() and drift <= GATE * primary.max()
                rec.setdefault("rejected", []).append(dict(rep=rep,primary=primary,second=second))
                rec["valid"] = False
                rec["errors"].append(None)
                rec["checks"].append(None)
                continue
            assert np.isfinite([drift, gap]).all() and max(drift, gap) <= GATE, (key, gap, drift)
            audit["checks"] += 1
            audit["max"] = max(audit["max"], drift, gap)
            rec["errors"].append(primary)
            rec["checks"].append(dict(errors=second, field=gap))
            rec["valid"] &= bool(int(failed) == 0 and primary.max() <= 1.)
            if rep == 0:
                y0 = field
                if previous is not None and spec["kind"] in ("model", "full"):
                    # A real field under a different case's reference and a time permutation.
                    old, base = previous
                    swap = float(np.max(abs(np.asarray(independent(rebuilt, old, base))-primary)))
                    shift = float(np.max(abs(np.asarray(independent(j.roll(rebuilt, 1, 0), ref, self.base))-primary)))
                    audit["controls"][label+"_"+key] = [swap, shift]
                    audit["swapped"] = max(audit["swapped"], swap)
                    audit["shifted"] = max(audit["shifted"], shift)
            elif rec["errors"][0] is not None:
                assert np.max(abs(primary-rec["errors"][0])) <= GATE
        rec["e"] = float(np.median(np.max(rec["errors"], axis=1))) if all(x is not None for x in rec["errors"]) else None
        return rec, y0

    def run(self):
        cfg, name = self.cfg, self.name
        rng = np.random.default_rng(PLAN["seed"])
        for dev in [True, False]:
            part = "dev" if dev else "held"
            seed = cfg["devseed" if dev else "seed"]
            if not dev and self.smoke:
                seed = 975
            count = 2 if self.smoke else PLAN[part if dev else "cases"]
            params = self.adapter.draw(seed, count)
            previous = None
            for i in range(count):
                print(part, i, "reference", time.strftime("%T"), flush=True)
                self.ref, self.base, truth, param = self.adapter.case(params, i)
                self.den = j.linalg.norm(self.base.reshape(len(self.base),-1), axis=1)
                assert self.ref.shape[0] == cfg["frames"] and self.ref.dtype == j.float64
                assert bool(j.all(j.isfinite(self.ref))) and float(self.den.min()) > 0
                row = dict(case=i, params=param, truth=truth)
                if dev:
                    groups = [("base", specs(name,cfg,1,False)), ("twice",specs(name,cfg,2,False))]
                else:
                    groups = [("rows",self.info["menu"])]
                for group, menu in groups:
                    results = row[group] = {}
                    compare = {}
                    for key in rng.permutation(list(menu)):
                        spec = menu[key]
                        call = self.adapter.prepare(spec)
                        label = f"{part}{i}_{group}"
                        rec, y = self.inspect(key, spec, call, label, not dev and spec["kind"] != "sensitivity", previous)
                        results[key] = rec
                        if not dev and spec.get("width") == cfg["widths"][-1]:
                            compare[key] = y
                        del y
                    if not dev:
                        anchor = compare[f"R{cfg['widths'][-1]}"]
                        for key in ("double","finer"):
                            results[key]["gap"] = (float(j.max(score(compare[key], anchor, self.den)))
                                                   if anchor is not None and compare[key] is not None else None)
                    del compare
                self.info[part].append(row)
                previous = (self.ref, self.base) if i == 0 else None
                if self.dual and not dev and i==0:
                    self.previous_corrected = self.adapter.corrected
                print(part, i, "verified", self.audit["checks"], time.strftime("%T"), flush=True)
                write("result.json",self.info)
            if dev:
                decision = self.info["decision"] = choose(self.info["dev"])
                write("decision.json",dict(dev=self.info["dev"],decision=decision))
                print("development decision",decision,flush=True)
                self.info["menu"] = specs(name, cfg, decision["multiplier"])
                self.info["decision_sha256"] = sha(OUT/"decision.json")
                write("result.json",self.info)
        for model in (False, True):
            controls = [v for k,v in self.audit["controls"].items()
                        if k.startswith("held1_rows_") and k.startswith("held1_rows_R")==model]
            assert controls and max(min(v) for v in controls)>GATE, controls
            if self.dual:
                checks = self.info["corrected_audit"]
                controls = [v for k,v in checks["controls"].items()
                            if k.startswith("held1_rows_") and k.startswith("held1_rows_R")==model]
                assert controls and max(min(v) for v in controls)>GATE and checks["max"]<=GATE
        if self.dual:
            print("corrected verified",checks["checks"],checks["max"])
        self.info["complete"] = True
        write("result.json", self.info)
        print("verified",self.audit["checks"],self.audit["max"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    Panel(sys.argv[1], "--smoke" in sys.argv).run()
