# HOAT: held-out matched-solver speed at dense output times

Registered 2026-12-06 before any HOAT held-out evaluation. Descriptive replication and dense-time extension of Table `tab:g1`; no scientific pass/fail threshold. Worktree `exp/2026-12-06-hard-heldout-alltimes`; namespace `/cluster/tufts/paralab/tawal01/hard-hoat-20261206`. Only this lane is writable; no main log or paper edits.

## Question and quoted quantities

For every frozen head at widths 64, 96, 128 and 192, accurate and fast, every model seed 0, 1, 2 and evaluation mesh 64, 96, 128, measure matched-classical-solver speedup at (i) the five evolved output times and (ii) every 0.01 where attainable. Ten-step arms instead use every 0.02, distinctly labelled; never interpolate a reduced trajectory. Report worst-case and median matching separately. Quote the min/max worst-case-matched speedups over **the six table rows**, all three seeds and meshes, at the output times; at every 0.01 quote the subset that supports this grid, and quote the every-0.02 subset separately. Also give ranges over all eight requested accurate/fast settings: width-64-fast and width-96-fast were frozen but not printed in the table. Do not call a mixed-time range an every-0.01 range.

## Provenance and cohorts

The original `fresh_s0b`, `fresh_s1b`, `fresh_s2` configurations/logs identify family B, fresh cohort seed **2026111151**, 128 cases in order `genF_0` (0--63) then `genF_1` (64--127), reference 192 cubed with CNAB2 step 0.00025 and storage mesh 128. This is the published cohort, not a newly drawn sample. Exact regenerated parameter equality is required. No new cohort seed is introduced; smoke uses the first development case from seed 2026111112. The sealed `genB_test` cohort is never read.

Training seeds are 2026111111, 2026111131, 2026111141. Read-only inputs are the published rank namespace named in the brief. Copies of its published comparison and ladder JSONs live in `hard/hoat-inputs/`. Preserve source file hashes in each run. Frozen settings are the existing `hard/ns3d-hard/frozen_rank/frozen_{64,96,128}.json`; no fitting or model selection occurs here. Widths 96/128 use bank128 and width 192 bank192, with the matching heads named in the brief. Replicates 1/2 width 64 use their bank128 prefixes. Seed-0 width 64 uses the original parent bankB and head_k8 files, **not** a bank128 prefix; read-only access to these additional exact directories has been requested and is required before running that arm.

## References and errors

Generate the cohort once at 192 cubed, 800 steps, output every 40 steps (21 frames), truncate to storage mesh 128 and store one float64 file per case in a shared input directory inside the namespace. A manifest records SHA256, byte counts and reproduction gaps. Every stored output-time frame must reproduce the existing six-frame reference with maximum frame discrepancy divided by the initial reference norm below $10^{-8}$. Dense references remain cluster-only and are deleted after all consumers finish. All inputs and outputs are f64; matmul precision highest; GPU preflight mandatory.

For each case, error is the relative field $L^2$ error divided by the initial reference norm. Reduced errors reuse `pipeline.rel_err`. Classical errors reuse `hard_alltimes.py` / `pipeline.fom_ladder`'s spectral formula, including missing high-frequency energy, against the reference truncated to the evaluation mesh. Initial time is saved but excluded from matching. Aggregate the maximum over scored evolved times per case, then take either the maximum or median over cases. Persist per-case, per-time errors, nonfinite case counts, and counts exceeding relative error one. As in the published stable filter, a classical configuration with any nonfinite case or worst error above one is excluded from both worst and median matching.

## Classical ladder and temporal restrictions

Reproduce the 450-entry published ladder exactly at output times:

- Meshes 32, 40, 48, 56, 64, 72, 80, 88, 96, 100, 104, 108, 112, 120, 128.
- CNAB2 steps 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 200, 240, 320.
- RK4 steps 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120.

For every-0.01 scoring retain exactly the step counts divisible by 20 (255 configurations); for every-0.02 scoring retain those divisible by 10 (375 configurations). No changed time steps or interpolated solver states. All output-time comparisons keep the entire original ladder. The accuracy pass saves at the densest of these grids supported by each configuration, and takes exact subsets for other scores. This changes saving frequency but neither integrator nor steps; output errors are compared with the published per-case errors (absolute error-value gap $10^{-7}$ for numerical reproduction, with every gap reported). Timing calls return exactly the grid being scored: 6, 11 or 21 frames including initial time. Thus the output-time control preserves the original six-frame cost contract. Dense timing costs include returning the additional frames for both methods; fields remain on the solver's own mesh as in the published solve-only metric.

## Timing and matching

Timing uses **seed-0 models for all accuracy seeds**, as explicitly requested; target errors still come from each independently trained model. This differs from the published speedup ranges, which used timings of seeds 0 and 2, and must be stated beside the control comparison. Original seed-1 timings failed their stability gate at two meshes; their errors remain part of the control.

Published timing cases: 0, 16, 32, 48, 64, 80, 96, 112. Nine repetitions, two burn-in calls per callable, random interleaving with seed 1000+case, medians pooled over the 72 calls, plus per-case medians and full repetition arrays. Call the unmodified published `pipeline.time_block2` directly, retaining final-round trajectories until after the ending sentinels and then checking their errors. This avoids inserting error-evaluation work between timed calls. The planned retained-output byte count is recorded in each timing configuration; use H200 when that count requires it. Burn in the GPU before every timing block. No reported ratio divides times from separate jobs. The published block also contained span controls and end-to-end transfer calls; HOAT includes only the requested heads and solve-only classical calls, a documented difference in block composition. For each evaluation mesh and score grid, time the seed-0 heads and the union of matched candidates for **all three** error seeds jointly in the same job.

As in the published comparison, preliminary ladder timings only select candidates. For each seed/arm/statistic, shortlist the four fastest eligible any-mesh configurations and two fastest eligible same-mesh configurations. Add the original development-selected comparator and the original published comparator when eligible and supported by that grid; the final comparator is the fastest eligible member by the current in-block median. Record the complete shortlist. Output-time preliminary ranking uses the published first-shard timing (all meshes in one job); dense grids use measured preliminary times with their denser outputs. Cross-job preliminary values never enter a reported speedup. All choices are algorithmic and frozen before held-out evaluation; no expansion after looking at the speedups.

Timing stability uses the published sentinels (r64_head, r128_head if present; otherwise the first head, plus cheapest/dearest solver), before/block/end. End/before must be in [1/1.10, 1.10], block/before in [1/1.10, 1.25]. Up to three in-job attempts; retain **all** arrays and failed attempts. Quote qualified ranges only when these gates and timed-output agreement pass; display gate-failed measurements separately. Timed outputs must agree with the accuracy pass within $10^{-9}$ (heads) and $10^{-7}$ (solver errors). Controls are numerical integrity checks, not a pass/fail bar for scientific speedup.

## Execution, budget and reporting

One driver with modes smoke, references, ladder, rom, timing. A development smoke exercises reference regeneration, both solvers, two head bank sizes and interleaved timing before real runs. Split ladder accuracy by solver mesh, reduced accuracy by seed/evaluation mesh, and final timing by evaluation mesh/scoring grid. Dense reference generation is shared once, not repeated by consumers. Submit only with this lane's committed-code wrapper; pull with remote-vs-local checksum verification before remote deletion. Maximum allocated GPU time is 40 hours, tracked from `sacct` including failures and smokes; reserve time before every submission. Stay below 50 GB local disk, never pull dense references or model arrays. Every job records source commit, GPU name/UUID, scheduler id and configuration.

`report/HOAT.py` generates `report/HOAT.md` and `report/HOAT-aggregates.json` directly from raw JSONs. Report all per-seed/per-mesh rows, median-matched results, both temporal grids, published-control differences, failures, limitations, accounting and a glossary. No result is hand-entered. A technical rerun is allowed only with documented cause; any design change after observed outcomes requires a committed amendment before affected runs.

## Pre-evaluation implementation notes

Before any HOAT held-out run: the first development smoke exposed JAX rejection of Python-list indexing; frame indices were changed to integer NumPy arrays. The timing implementation was refined to call the published interleaving function directly, with validation after the block and ending sentinels. A separate development timing smoke exercises that path before real timing jobs. No model, cohort, ladder, matching rule, repetition count or threshold changed.
