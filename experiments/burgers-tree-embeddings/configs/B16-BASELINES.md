# B16: original-code baselines run from tahmidawal/patch-tree-baselines

Registered 2026-12-02. User decisions of 2026-12-02:
- Cluster jobs may run baseline code that lives in the private repository `tahmidawal/patch-tree-baselines`: `cluster/run.py --baselines <commit>`
  archives that repository at a pushed commit next to the lane snapshot, hashes it into `SOURCE.sha256`, records the commit in the ledger and
  exports it as `BASELINES_COMMIT`. No baseline code is copied into the lane.
- CROM (no licence) is run privately; the user will contact the authors before anything is published.
- Budget: 50 GPU-hours for now (ceiling 330479 allocated GPU-seconds); up to 4 owned jobs at once.
- Training data for reduced models: the study's training cohort definitions (seeded random initial fields), never development or sealed test cases.

Order: DendroJAX 3D sweep, NM-ROM (authors' code), hyper-reduced POD, CROM, Neural Galerkin. Third-party code is fetched on the login node at the
pinned commits into a shared directory; per-baseline Python environments live under `/cluster/tufts/paralab/tawal01/ptb-shared/envs`.
