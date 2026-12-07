"""Approved-development-only NS paired full-query pilot.

All scientific settings come from the released configuration. No job should be
submitted until that configuration and its compact P1 parity inputs are pinned.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
os.environ.setdefault("JAX_ENABLE_X64", "true")
import numpy as np
import jax
import jax.numpy as jnp
import bankio as BI
import diag_floor as D
import head_rom as H
import ns3d_fom as F
import shift_rom as SR
import ns_query as Q
from paired_measurement import Case, QueryResult, Subject, measure_one, run_suite, write_json
import corrected_subject as CS

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for piece in iter(lambda: stream.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def log(message):
    print(message, flush=True)


def burn():
    x = jnp.ones((1024, 1024), dtype=jnp.float64)*1e-3
    fun = jax.jit(lambda a: a @ a*1e-3+1e-3)
    until = time.perf_counter()+2
    while time.perf_counter() < until:
        x = fun(x)
        x.block_until_ready()


def load_head(path):
    data = np.load(path)
    return ({key: np.asarray(data[f"p_{key}"]) for key in
             ("W1", "b1", "W2", "b2", "W3", "b3", "Ws")}, np.asarray(data["Z"]))


def rebuild_pod(original, n, horizon):
    """The original frozen POD recipe, with sign and coefficient-probe parity."""
    train, _, _ = D.generate(F.parameters(original["train_seed"], original["train_cases"]),
                             n, original["dt_truth"], horizon)
    center = jax.jit(lambda f: SR.shift_field(f, -SR.grid_centroid(f)*n))
    for c in range(len(train)):
        for t in range(train.shape[1]):
            train[c, t] = np.asarray(center(jnp.asarray(train[c, t])))
    raw, eigenvalues, orth = D.pod_basis(train.reshape(-1, 3*n**3), 64, original["gram_block"])
    del train
    gc.collect()
    basis, _ = D.orthonormalize_prefix(raw, 64)
    del raw
    probe = np.load(HERE / "assets/pod_bank_probe.npz")
    fields, _, _ = D.generate(F.parameters(original["train_seed"], int(probe["cases"])),
                              n, original["dt_truth"], horizon)
    coefficients = np.stack([basis.T @ np.asarray(center(jnp.asarray(f))).ravel()
                             for case in fields for f in case])
    signs = np.sign(np.sum(coefficients*probe["coefficients"], axis=0))
    gap = float(np.linalg.norm(coefficients*signs-probe["coefficients"])
                / np.linalg.norm(probe["coefficients"]))
    if gap > 1e-8:
        raise RuntimeError(f"POD regenerated bank differs from frozen probe: {gap}")
    return np.ascontiguousarray(basis*signs), {
        "coefficient_probe_relative": gap, "rank": 64,
        "training_seed": original["train_seed"], "training_cases": original["train_cases"],
        "recipe": "original snapshot Gram, eigh, prefix QR and frozen probe sign correction",
        "new_training": False, "pod_orthogonality_before_qr": orth,
        "spectrum": eigenvalues.tolist()}


def save_assets(path, basis, operators, params, codes):
    path.mkdir(parents=True, exist_ok=False)
    files = {"basis": basis, "A": operators["A"], "T": operators["T"],
             "lam": operators["lam"], "Dd": operators["Dd"], "codes": codes}
    files.update({"p_"+name: value for name, value in params.items()})
    for name, value in files.items():
        np.save(path / f"{name}.npy", np.asarray(value))
    write_json(path / "MANIFEST.json", {p.name: sha(p) for p in sorted(path.glob("*.npy"))})


def activate_assets(path, rank, kind, rows):
    arrays = {p.stem: np.load(p, allow_pickle=False) for p in path.glob("*.npy")}
    if kind == "span_c":   # compressed blocks are stored already sliced; rows = compressed rank
        return jax.block_until_ready((jnp.asarray(arrays["basis"][:, :rank]), jnp.asarray(arrays["A"]), jnp.asarray(arrays["T"]),
                                      jnp.asarray(arrays["lam"]), jnp.asarray(arrays["Dd"]), {}, jnp.zeros((0, 0)), jnp.zeros((0, 0))))
    params = {name[2:]: jnp.asarray(value) for name, value in arrays.items() if name.startswith("p_")} if kind == "head" else {}
    codes = jnp.asarray(arrays["codes"]) if kind == "head" else jnp.zeros((0, 0))
    basis = jnp.asarray(np.ascontiguousarray(arrays["basis"][:, :rank]))
    A = jnp.asarray(np.ascontiguousarray(arrays["A"][:rows, :rank]))
    T = jnp.asarray(np.ascontiguousarray(arrays["T"][:rows, :rank, :rank]))
    lam = jnp.asarray(arrays["lam"][:rows])
    Dd = jnp.asarray(np.ascontiguousarray(arrays["Dd"][:, :rows, :rank]))
    candidates = H.head_apply(params, codes) if kind == "head" else jnp.zeros((0, 0))
    return jax.block_until_ready((basis, A, T, lam, Dd, params, codes, candidates))


def native_subject(name, family, kind, rank, cfg, asset_path, override=None):
    settings = dict(cfg["rom"])
    settings.update(override or {})
    steps = round(cfg["horizon"] / settings["dt"])
    compiled = Q.make_query(kind, n=cfg["n"], rank=rank, latent=8, dt=settings["dt"],
        steps=steps, output_every=steps//5, budget=settings["budget"],
        fit_starts=settings["fit_starts"], roundoff_repair=settings["roundoff_repair"])
    assets = activate_assets(asset_path, rank, kind, settings["rows"])
    if kind != "span_c" and (assets[1].shape != (settings["rows"], rank) or assets[2].shape != (settings["rows"], rank, rank)):
        raise RuntimeError("deployed operator row/rank slice differs from registered numerical configuration")

    def use(u0, viscosity, active):
        output, stats, initial, fit_info = compiled(jnp.asarray(u0), jnp.asarray(viscosity), *active,
            jnp.asarray(settings["gtol"]), jnp.asarray(settings["fit_gtol"]))
        fields, stats, initial, fit_info = map(np.asarray, (output, stats, initial, fit_info))
        valid = bool(np.all(stats[:, 0] == 1) and initial[0] == 1
                     and np.all(np.isfinite(stats)) and np.all(np.isfinite(initial)))
        diagnostics = {
            "step_reasons": stats[:, 0].astype(int).tolist(),
            "step_gradients": stats[:, 1].tolist(),
            "step_iterations": stats[:, 3].astype(int).tolist(),
            "step_roundoff_acceptances": stats[:, 5].astype(int).tolist(),
            "initial_fit_reason": int(initial[0]), "initial_fit_gradient": float(initial[1]),
            "initial_fit_iterations": int(initial[3]),
            "initial_fit_raw_winner": int(initial[6]), "initial_fit_selected": int(initial[7]),
            "initial_fit_tie_band": float(initial[8]),
            "initial_fit_raw_selected_coefficient_gap": float(initial[9]),
            "initial_fit_all_starts": fit_info.tolist(),
            "initial_fit_all_starts_columns": ["reason", "gradient", "cost", "iterations", "accepted", "roundoff_acceptances"],
        }
        return QueryResult(fields, valid, diagnostics)

    def query(u0, viscosity):
        return use(u0, viscosity, assets)

    def cold(u0, viscosity):
        # clear_caches is called by the outer cold block before the timer.
        # Asset disk loading, device activation, fitting, compilation and output
        # are all inside this directly timed callback.
        active = activate_assets(asset_path, rank, kind, settings["rows"])
        return use(u0, viscosity, active)

    return Subject(name, family, cfg["n"], query, {
        "kind": kind, "rank": rank, "latent": 8 if kind == "head" else None,
        "compressed_rows": int(assets[1].shape[0]) if kind == "span_c" else None,
        "actual_scalar_weak_rows": int(assets[1].shape[0]),
        "actual_online_unknowns_including_frame": (8 if kind == "head" else rank)+3,
        "solver": "compiled adaptive diagonally scaled LM; returned-state stationarity",
        "settings": settings, "assets_manifest_sha256": sha(asset_path / "MANIFEST.json"),
        "initialization": ("native from same original physical input field; four sequential compiled starts; recomputed each call"
                           if kind == "head" else "native direct bank projection of the same physical input; recomputed each call"),
    }, cold)


def classical_subject(candidate, cfg):
    mesh, steps, scheme = candidate["mesh"], candidate["steps"], candidate["scheme"]
    compiled = Q.make_classical(scoring_mesh=cfg["n"], solver_mesh=mesh,
                                horizon=cfg["horizon"], steps=steps, scheme=scheme)
    geometry = F.geometry(mesh)

    def query(u0, viscosity):
        fields = np.asarray(compiled(jnp.asarray(u0), jnp.asarray(viscosity), geometry))
        # Field-finiteness scoring is performed identically outside the stopwatch
        # by the harness for every family. This explicit method has no iterative
        # solve termination flag to inspect inside the query.
        return QueryResult(fields, True,
                            {"scheme": scheme, "steps": steps, "solver_mesh": mesh,
                             "nonlinear_iteration_policy": "explicit spectral nonlinearity"})

    def cold(u0, viscosity):
        geo = F.geometry(mesh)
        fields = np.asarray(compiled(jnp.asarray(u0), jnp.asarray(viscosity), geo))
        return QueryResult(fields, True,
                            {"scheme": scheme, "steps": steps, "solver_mesh": mesh})

    return Subject(f"fom_m{mesh}_{scheme}_s{steps}", "classical", mesh, query,
                   {"scheme": scheme, "steps": steps, "same_output_mesh": cfg["n"],
                    "input_and_output_transforms_timed": True}, cold)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg.get('schema') != 'COSTHO-v1':
        raise RuntimeError('COSTHO configuration required')
    heldout = cfg['cohort_scope'] == 'heldout'
    if heldout:
        assert cfg['eval_seed'] == 2026112301 and cfg['case_ids'] == list(range(32))
        assert cfg['initial_fit'] == 'corrected' and not cfg.get('smoke')
        assert cfg['require_development_freeze'] and cfg.get('frozen_comparators')
        assert cfg.get('development_freeze_sha256') and cfg['confirm_all_subjects']
        freeze_path = HERE/'COSTHO-DEVELOPMENT-FREEZE.json'
        assert sha(freeze_path) == cfg['development_freeze_sha256']
        assert json.loads(freeze_path.read_text())['comparators'] == cfg['frozen_comparators']
    else:
        assert cfg['eval_seed'] == 202609202 and cfg['case_ids'] in ([0], list(range(4)), list(range(16)))
    classical_keys = [(x["mesh"], x["scheme"], x["steps"]) for x in cfg["classical_candidates"]]
    if len(classical_keys) != len(set(classical_keys)) or any(
        m > cfg["n"] or m % 2 or s % 5 or scheme not in ("cnab2", "rk4") for m, scheme, s in classical_keys):
        raise RuntimeError("invalid/duplicate classical candidate or output schedule")
    if not cfg.get("smoke"):
        expected_heads = {(m, dt) for m in (292, 584, 1168) for dt in (.02, .01, .005)}
        actual_heads = {(x["rows"], x["dt"]) for x in cfg["pod_head_settings"]}
        if actual_heads != expected_heads or len(classical_keys) != 90:
            raise RuntimeError("registered refined candidate grid changed")
    if cfg["n"] != 64 or cfg["horizon"] != .2:
        raise RuntimeError("initial cost pilot is the original frozen NS64 problem")
    if jax.default_backend() != "gpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("GPU f64 backend required")
    if os.environ.get("JAX_DEFAULT_MATMUL_PRECISION") != "highest":
        raise RuntimeError("highest matmul precision required")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((HERE / "SOURCE_MANIFEST.json").read_text())
    for rel, entry in manifest["files"].items():
        if sha(HERE / rel) != entry["sha256"]:
            raise RuntimeError("frozen source or asset changed: "+rel)
    provenance = {"config": cfg, "config_sha256": sha(args.config), "source_manifest": manifest,
        "driver_sha256": sha(__file__),
        "corrected_sources": {str(p.relative_to(HERE.parent)):sha(p) for p in sorted((HERE.parent/"ns").rglob("*.py"))},
        "adapter_sha256":sha(HERE/"corrected_subject.py"), "query_sha256": sha(HERE / "ns_query.py"),
        "measurement_sha256": sha(HERE / "paired_measurement.py"),
        "source_commit": os.environ.get("SOURCE_COMMIT"), "job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total",
                                         "--format=csv,noheader"], text=True).strip(),
        "backend": jax.default_backend(), "x64": jax.config.jax_enable_x64,
        "precision": str(jax.config.jax_default_matmul_precision)}
    write_json(args.out / "provenance.json", provenance)
    setup = []
    start = time.perf_counter()
    original = json.loads((HERE / "configs/original_dev64.json").read_text())
    bank_file = HERE / "assets/bank_selected.npz"
    bank_data = np.load(bank_file)
    G, bank_info = BI.mesh_bank(BI.load_params(bank_file), bank_data["T"], cfg["n"],
                               chunk=32768, abort=.05)
    bank_info.pop("lowdin_factor")
    log("building learned-bank weak operators")
    operators, checks = SR.build_operators_fast(G, cfg["n"], cfg["rom"]["rows"], check_modes=8)
    params, codes = load_head(HERE / "assets/head_k8_n64.npz")
    learned_assets = args.out / "deployed_assets/learned"
    save_assets(learned_assets, G, operators, params, codes)
    if any(t.get("kind") == "span_c" for t in cfg.get("targets", [])):
        # Both the frozen initializer and cost harness contain compress.py.
        # Resolve this offline cost operator implementation by its actual path.
        import importlib.util
        compression_spec = importlib.util.spec_from_file_location('costho_compression', HERE/'compress.py')
        CP = importlib.util.module_from_spec(compression_spec)
        compression_spec.loader.exec_module(CP)
        tb = time.perf_counter()
        rule = cfg["energy_rule"]
        big, big_checks = SR.build_operators_fast(G, cfg["n"], cfg["M_max"], check_modes=8)
        cap = np.cumsum(big["A"] ** 2, axis=0)
        m_rule = int(4 * np.ceil((np.nonzero(np.all(cap >= rule, axis=1))[0][0] + 1) / 4))
        sv = np.asarray(bank_data["singular_values"]); sv = sv / sv[0]
        raw = (jnp.asarray(big["A"][:m_rule]), jnp.asarray(big["T"][:m_rule]), jnp.asarray(big["lam"][:m_rule]), jnp.asarray(big["Dd"][:, :m_rule]))
        off, kept = CP.truncated_basis(*raw, sv, cfg["trunc_tol"])
        compressed_assets = args.out / "deployed_assets/span_c"
        compressed_assets.mkdir(parents=True)
        for name, value in (("basis", G), ("A", off["A"]), ("T", off["sym"]), ("lam", off["lamA"]), ("Dd", off["Dd"])):
            np.save(compressed_assets / f"{name}.npy", np.asarray(value))
        write_json(compressed_assets / "MANIFEST.json", {p.name: sha(p) for p in sorted(compressed_assets.glob("*.npy"))})
        del big, raw
        setup.append({"phase": "energy-rule operators and offline compression (charged offline, like operator assembly)",
                      "wall_seconds": time.perf_counter() - tb, "M_rule": m_rule, "compressed_rows": kept, "operator_checks": big_checks})
    setup.append({"phase": "learned mesh bank and exact operators", "wall_seconds": time.perf_counter()-start,
                  "operator_checks": checks, "bank_info": bank_info, "timing_scope": "offline setup including compilation"})
    write_json(args.out / "offline_setup.json", setup)
    dt_truth = cfg["truth_dt"]
    steps_truth = round(cfg["horizon"] / dt_truth)
    truth_run = F.make_solver(dt_truth, steps_truth, steps_truth//5)
    fine_run = F.make_solver(dt_truth/2, 2*steps_truth, 2*steps_truth//5)
    geometry = F.geometry(cfg["n"])
    parameters = F.parameters(cfg["eval_seed"], max(cfg["case_ids"])+1)
    if heldout:
        reg = json.loads((HERE.parent/'ns/FRESH_COHORT_REGISTRATION.json').read_text())
        assert np.array_equal(parameters, np.asarray(reg['parameters']))
        overlaps = []
        for seed, count in [(202609201,512),(202609202,64),(2026111901,16),(2026120201,32),(2026120301,64)]:
            known = F.parameters(seed,count)
            exact = len(set(map(tuple,parameters)) & set(map(tuple,known)))
            rounded = len(set(map(tuple,np.round(parameters,12))) & set(map(tuple,np.round(known,12))))
            overlaps.append(dict(seed=seed,count=count,exact=exact,rounded12=rounded))
        write_json(args.out/'cohort_verification.json',dict(registration_sha256=sha(HERE.parent/'ns/FRESH_COHORT_REGISTRATION.json'),
                   parameters_equal=True,overlaps=overlaps))
        assert all(x['exact']==0 and x['rounded12']==0 for x in overlaps)
    cases, reference = [], []
    for index in cfg["case_ids"]:
        parameter = parameters[index]
        initial = F.initial(cfg["n"], parameter)
        truth = np.asarray(truth_run(jnp.asarray(initial), float(parameter[-1]), geometry))
        finer = np.asarray(fine_run(jnp.asarray(initial), float(parameter[-1]), geometry))
        delta = float(np.max(np.linalg.norm((truth-finer).reshape(6, -1), axis=1))/np.linalg.norm(initial))
        # The input field supplied to every query is exactly the reference t0 field.
        # Reprojection from analytic u0 must only change roundoff, recorded here.
        initial_projection_gap = float(np.linalg.norm(truth[0]-initial)/np.linalg.norm(initial))
        if initial_projection_gap > 1e-12 or delta > cfg["reference_absolute_gate"]:
            raise RuntimeError("truth time refinement or physical input parity failed")
        cases.append(Case(index, truth[0].copy(), float(parameter[-1]), truth))
        reference.append({"case": index, "parameter": parameter.tolist(), "truth_sha256": hashlib.sha256(truth.tobytes()).hexdigest(),
                          "dt_refinement_max": delta, "initial_projection_gap": initial_projection_gap})
    write_json(args.out / "references.json", reference)
    target_specs = cfg.get("targets", [
        {"name": "learned_head", "kind": "head", "rows": cfg["rom"]["rows"], "dt": cfg["rom"]["dt"]},
        {"name": "learned_span64", "kind": "span", "rows": cfg["rom"]["rows"], "dt": cfg["rom"]["dt"]}])
    subjects = [CS.native_subject(spec["name"], "target", spec["kind"], 64, cfg,
                               args.out / "deployed_assets/span_c" if spec["kind"] == "span_c" else learned_assets,
                               {"rows": spec["rows"], "dt": spec["dt"]}) for spec in target_specs]
    target_names = [spec["name"] for spec in target_specs]
    # Every implementation is evaluated before timing. The target field output
    # must match P1's admitted native head/span coefficients and centers.
    parity, warmups = [], []
    qualification = {}
    def qualify(new_subjects):
        for subject in new_subjects:
            log(f"compile and numerical check: {subject.name}")
            for case in cases:
                started = time.perf_counter()
                value = subject.query(case.initial, case.viscosity)
                warmups.append({"subject": subject.name, "case": case.case_id,
                                "first_invocation_seconds": time.perf_counter()-started,
                                "numerical_valid": value.numerical_valid,
                                "solver_diagnostics": value.diagnostics})
                checks = {}
                if subject.name in CS.AUDIT:
                    checks['initializer'] = CS.AUDIT[subject.name](case.initial,case.viscosity,value.fields,
                        args.out/'initializer_audits'/f'{subject.name}_case{case.case_id}')
                physical_error = float(np.max(np.linalg.norm((value.fields-case.truth)[1:].reshape(5,-1),axis=1))/np.linalg.norm(case.initial))
                refinement = next(x['dt_refinement_max'] for x in reference if x['case']==case.case_id)
                checks['reference'] = dict(difference=refinement,bound=min(cfg['reference_absolute_gate'],cfg['reference_fraction_of_target_error']*physical_error),
                                          passed=bool(np.isfinite(physical_error) and refinement<=min(cfg['reference_absolute_gate'],cfg['reference_fraction_of_target_error']*physical_error)))
                if subject.name in CS.REFINED:
                    fine = CS.REFINED[subject.name](case.initial,case.viscosity)
                    gap = float(np.max(np.linalg.norm((value.fields-fine.fields).reshape(6,-1),axis=1))/np.linalg.norm(case.initial))
                    bound = min(cfg['solver_refinement']['absolute_gate'],cfg['solver_refinement']['fraction_of_error']*physical_error)
                    checks['solver_refinement'] = dict(difference=gap,bound=bound,primary_valid=value.numerical_valid,
                        tighter_valid=fine.numerical_valid,tighter_diagnostics=fine.diagnostics,passed=bool(fine.numerical_valid and gap<=bound))
                checks['solver'] = bool(value.numerical_valid)
                checks['passed'] = checks['solver'] and checks['reference']['passed'] and checks.get('initializer',{'passed':True})['passed'] and checks.get('solver_refinement',{'passed':True})['passed']
                qualification.setdefault(subject.name,{})[str(case.case_id)] = checks
                write_json(args.out/'numerical_qualification.json',qualification)
                if subject.name in target_names and subject.name not in cfg["approved_reference_states"]:
                    physical_error = float(np.max(np.linalg.norm((value.fields-case.truth)[1:].reshape(5, -1), axis=1))/np.linalg.norm(case.initial))
                    refinement = next(x["dt_refinement_max"] for x in reference if x["case"] == case.case_id)
                    reference_bound = min(cfg["reference_absolute_gate"], cfg["reference_fraction_of_target_error"]*physical_error)
                    passed = bool(value.numerical_valid and refinement <= reference_bound)
                    parity.append({"subject": subject.name, "case": case.case_id, "passed": passed,
                                   "parity_reference": "none (new arm, 2026-12-03); gated on solver validity and reference refinement",
                                   "physical_evolved_max_error": physical_error, "reference_refinement_difference": refinement,
                                   "reference_refinement_bound": reference_bound, "solver_diagnostics": value.diagnostics})
                    if not passed:
                        write_json(args.out / "implementation_parity.json", parity)
                        log("UNQUALIFIED target: " + subject.name + " case " + str(case.case_id))
                elif subject.name in target_names:
                    entry = cfg["approved_reference_states"][subject.name][str(case.case_id)]
                    state_path = HERE / entry["file"]
                    if sha(state_path) != entry["sha256"]:
                        raise RuntimeError("admitted P1 state checksum changed")
                    state = np.load(state_path)
                    stride = (len(state["coefficients"])-1)//5
                    expected = np.stack([np.asarray(SR.shift_field((jnp.asarray(G) @ jnp.asarray(a)).reshape(3, cfg["n"], cfg["n"], cfg["n"]), jnp.asarray(c)*cfg["n"]))
                        for a, c in zip(state["coefficients"][::stride], state["centers"][::stride])])
                    error = float(np.max(np.linalg.norm((value.fields-expected).reshape(6, -1), axis=1))/np.linalg.norm(case.initial))
                    physical_error = float(np.max(np.linalg.norm((value.fields-case.truth)[1:].reshape(5, -1), axis=1))/np.linalg.norm(case.initial))
                    refinement = next(x["dt_refinement_max"] for x in reference if x["case"] == case.case_id)
                    reference_bound = min(cfg["reference_absolute_gate"], cfg["reference_fraction_of_target_error"]*physical_error)
                    passed = bool(value.numerical_valid and error <= cfg["implementation_parity_gate"]
                                  and refinement <= reference_bound)
                    parity.append({"subject": subject.name, "case": case.case_id,
                                   "max_relative_field_difference": error, "passed": passed,
                                   "physical_evolved_max_error": physical_error,
                                   "reference_refinement_difference": refinement,
                                   "reference_refinement_bound": reference_bound,
                                   "pinned_reference": entry, "solver_diagnostics": value.diagnostics})
                    if not passed:
                        write_json(args.out / "implementation_parity.json", parity)
                        write_json(args.out / "first_invocations.json", warmups)
                        log("UNQUALIFIED parity: " + subject.name + " case " + str(case.case_id))
            write_json(args.out / "first_invocations.json", warmups)
            write_json(args.out / "implementation_parity.json", parity)

    # Fail cheaply on all target cases before regenerating the POD bank.
    qualify(subjects)
    start = time.perf_counter()
    log("regenerating original POD bank from training seed")
    pod_G, pod_info = rebuild_pod(original, cfg["n"], cfg["horizon"])
    pod_rows = max([cfg["rom"]["rows"]] + [v["rows"] for v in cfg.get("pod_head_settings", [])])
    pod_ops, pod_checks = SR.build_operators_fast(pod_G, cfg["n"], pod_rows, check_modes=8)
    pod_params, pod_codes = load_head(HERE / "assets/pod_head_k8_n64.npz")
    pod_assets = args.out / "deployed_assets/pod"
    save_assets(pod_assets, pod_G, pod_ops, pod_params, pod_codes)
    setup.append({"phase": "frozen POD recipe regeneration and exact operators", "wall_seconds": time.perf_counter()-start,
                  "pod_info": pod_info, "operator_checks": pod_checks, "timing_scope": "offline setup including compilation"})
    write_json(args.out / "offline_setup.json", setup)
    comparators = []
    for setting in cfg.get("pod_head_settings", [{"rows": cfg["rom"]["rows"], "dt": cfg["rom"]["dt"]}]):
        name = f"pod_head_m{setting['rows']}_dt{setting['dt']:g}"
        comparators.append(CS.native_subject(name, "pod", "head", 64, cfg, pod_assets, setting))
    for rank in cfg["pod_span_ranks"]:
        comparators.append(CS.native_subject(f"pod_span{rank}", "pod", "span", rank, cfg, pod_assets))
    comparators.extend(classical_subject(candidate, cfg) for candidate in cfg["classical_candidates"])

    qualify(comparators)
    subjects.extend(comparators)
    write_json(args.out / "implementation_parity.json", parity)
    write_json(args.out / "first_invocations.json", warmups)
    # Qualification gates are case-specific; the underlying primary query still runs every time.
    ungated_subjects = subjects
    def gated(subject):
        def query(initial, viscosity):
            value = subject.query(initial, viscosity)
            ci = next(c.case_id for c in cases if c.initial is initial)
            q = qualification[subject.name][str(ci)]
            return QueryResult(value.fields, bool(value.numerical_valid and q['passed']),
                               {**value.diagnostics, 'pre_timing_numerical_qualification':q['passed']})
        return Subject(subject.name, subject.family, subject.mesh, query, subject.metadata, subject.cold_query)
    subjects = [gated(s) for s in subjects]
    result = run_suite(subjects, cases, target_names=target_names,
        scoring_mesh=cfg["n"], out=args.out / "paired", burn=burn,
        selection_repetitions=cfg["selection_repetitions"],
        confirmation_repetitions=cfg["confirmation_repetitions"],
        seed=cfg["timing_order_seed"], drift_gate_ratio=cfg["drift_gate_ratio"], metadata=provenance)
    selected = set(target_names)
    frozen = json.loads((args.out / "paired/frozen_comparators.json").read_text())["comparators"]
    for groups in frozen.values():
        selected.update(x["selected"] for x in groups.values() if x["selected"] is not None)
    cold = []
    for subject in subjects:
        if subject.name not in selected:
            continue
        jax.clear_caches()
        burn()
        row = measure_one(subject, cases[0], cold=True)
        row["scope"] = "direct model activation, compilation and first instrumented query in an existing JAX/CUDA process; excludes runtime/context startup; OS page cache not flushed"
        cold.append(row)
        write_json(args.out / "cold_deployment.json", cold)
    result["cold_deployment"] = {"records_file": "../cold_deployment.json",
        "scope": "asset activation, compilation and first instrumented query only; existing runtime/context and OS page cache"}
    result["instrumentation_scope"] = "query timer includes returned solver diagnostics conversion; all families return same host physical fields"
    write_json(args.out / "paired/result.json", result)
    write_json(args.out/"completion.json", {"completed":True,"scope":"COSTHO; collector audit still required"})
    log("COSTHO complete; all raw failures retained")


if __name__ == "__main__":
    main()
