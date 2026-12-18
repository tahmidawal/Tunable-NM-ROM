# Double shear width follow-up

Read [the brief](BRIEF.md) and [the registration](DESIGN.md). The code here derives from `../conv-ns2d/v3` in the merged base. In particular the timing runner changes only the flag for full testing. The v3 menu, matching search and independent check are preserved. The two sets of ratios come from separate complete allocations.

## Sequence

From this lane, `bash local.sh smoke_model.py` runs tiny synthetic tests including a direct product check, Jacobian check and independent decoding. Capture a passing run in `checks/smoke.log`. Use `bash local.sh test_analysis.py` for synthetic selection and bootstrap checks. The wrapper waits for a shared slot and holds a separate lane lock.

Commit and mirror before production. Submit `bash cluster/submit.sh original` and `bash cluster/submit.sh refit` for development. The second argument optionally sets GPU type. Each attempt must have a fresh name. To retry use a suffix such as `x2`. After each terminal state run `bash cluster/collect.sh ATTEMPT`. Failed attempts need review and separate cleanup after hash checks. An accepted attempt has a complete output manifest and matching Slurm accounting. Files exceeding the commit limit stay local and are recorded in each attempt's SHA256 manifest.

Use `bash local.sh analyze.py select originalx2 refitx2` with the accepted development repeat names. This re-verifies the two original jobs and checks all unchanged scores, the corrected time interval and selection under A1. Inspect the recorded checks, then use `bash local.sh freeze.py` to materialize the deterministic selection. Archive the two attempts and commit and mirror the decision, bank, study configuration and selected hashes. The development source commits retain the v3 checkpoint.

Only then submit `floor` and `match` independently. Check the floor via `bash local.sh analyze.py floor floor` with the last argument set to the actual attempt name. If required by the design, run the next doubling for that solver, for example `LSPG5120`. Archive the namespace reservation ledger as `checks/allocated-width`. Run `bash local.sh combine.py floor match` including any further accepted refinement attempts. This repeats verification, fits and cross-checks each matching search. Run `bash local.sh make_report.py` and `bash local.sh make_report.py --check` for the report and lab entry. The check needs only the local fitted JSON. Full refitting also needs the large coefficient and reference archives.
