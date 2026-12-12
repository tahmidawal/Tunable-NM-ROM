# Codex review 4 (gpt-6.3-astra, read-only, 2026-12-12): delta review of the review-3 fixes

Prompt: `codex-code-4.prompt.md`. Reviewed the mirror comparison a0b21021c...aa18d869d. Verbatim final message:

96,295
## Findings

**No numerical blocker.** I used the [pinned GitHub mirror comparison](https://github.com/tahmidawal/Tunable-NM-ROM/compare/a0b21021c...aa18d869d) because the local shell failed at sandbox startup.

1. **Important — `accept.py:83–93` (items 1–2).** Self-convergence coverage requires only one nonempty time ladder per setting. Missing ladders, steps, cases or entire quadrature panels can still pass. Require exact planned keys, case identities and array lengths for every panel.

2. **Important — `fits.py:124–134` (item 2).** The acceptance check trusts the record’s supplied file list and paths. An empty `files` dictionary passes `all()`, and changed registered configurations do not invalidate existing records. Require the exact expected artifact mapping and revalidate configuration identity, preferably by comparing against `accept.verify()`.

3. **Important — `cluster/collect.sh:15–24`, `accept.py:56–65` (item 3).** Manifest comparison catches an omitted entry when its file exists. If both the coefficient archive and its entry are absent, collection can still delete the remote directory. Require the expected `COMPLETE`, `result.json` and configuration-derived coefficient archives before deletion.

4. **Minor — `accept.py:47–52` (item 1).** The equality shortcut accepts literal `REFS_DIR` or `REF3D` placeholders. Normalize the registered configuration to its required staged paths before exact comparison.

5. **Minor — `fits.py:250`, `checks/fits.json:886,970` (item 4).** The unsupported time-error plateau claim survives in the generated JSON. Replace it with the corrected report wording.

6. **Minor — `make_report.py:320–330,354–380` (items 7, 9).** Mesh-based Q5 and Q6 pairwise slopes remain undisplayed. Q6 also omits the insufficient-data explanation, archived BE settings and rollout threshold. Print these alongside the existing summaries.

## Checked and correct

- **Numerical comparison:** No existing fitted number changed, **including the R128 production-CNR interval**. Both revisions contain `[1.6785554233220088, 1.9485868633538186]`. This is expected because all its contamination endpoints are finite.
- Independently reproduced all 96 Q3 fits and intervals within \(4.0\times10^{-15}\), including the 1,017 three-pair and 983 two-pair draws.
- Both-endpoint bootstrap qualification and Q6 common-population selection are correct. All 15 consecutive quadrature summaries reproduce.
- All eight staged configurations, job logs, acceptance artifact hashes and manifest bindings agree. The `awk`/`find` path formats match.
- Items **5, 6, 8 and 10** are resolved. The revised 3D report conclusion, Q2 populations, kernel equation and post-data labels are correct.

**Verification limits:** The mirror omits the large 2D raw results. I could not execute `finalize.sh` locally. No files were edited.

## Disposition (Claude Code, 2026-12-12)

No fitted number changed. Item 1: `accept.expected_ladders` derives every ladder, step and case count (and the 2D quadrature panel) from the result rows; the self-convergence file must match exactly (negative test: deleting one ladder is rejected). Item 2: `fits.py` re-runs `accept.verify()` and requires the stored record to equal it. Item 3: `collect.sh` requires COMPLETE, result.json and a W_*.npz in the manifest before deleting the cluster copy. Item 4: a literal placeholder in a result is rejected. Item 5: fits.json note rewritten. Item 6: Q5/Q6 pairwise slopes printed; P1e settings referenced to jcp-p1-scaling DESIGN.
