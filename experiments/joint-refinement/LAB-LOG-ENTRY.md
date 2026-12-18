## 2026-12-18

### Joint refinement — pre-production pause

Branch `exp/2026-12-18-joint-refinement`, lane `experiments/joint-refinement/`. Registration at `0371d38f8d` covers both Burgers dimensions, both NS 2D families, hard NS 3D and both Vlasov families. All seven dependency snapshots were copied and checked against their source files. The Tufts NS 3D banks, operators and head files for the requested output mesh matched the v2 SHA256 manifest. The driver, cluster scripts, paired fits and acceptance checks are committed but untested.

The local guard counted four persistent Codex prompts with no active memory-limited run scope. The waiting NS 2D smoke was stopped before Python launched. See [QUESTION.md](QUESTION.md) and [the recorded guard check](checks/local-guard.txt). No jobs submitted, zero GPU-hours consumed, no production results or retractions. All sealed cohorts are unopened. Pending work includes local smoke and fit tests, production, verified collection, fitting, figures and the generated report. The coordinator should replace this provisional entry when the study finishes.
