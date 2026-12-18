# Paper-scale NS2D replication

Read [the registered plan](../DESIGN-v2.md) and [the generated report](../REPORT.md). The configuration is [study.json](study.json). The pilot remains in the parent directory.

## Reproduce the analysis

Run these inside the lane's v2 directory. Each invocation uses the local cgroup wrapper. These commands do not submit GPU jobs.

```bash
bash local.sh make_report.py --check
bash local.sh test_fits.py
sha256sum -c LARGE_FILES.sha256
bash finalize.sh
```

The first command needs the code, fitted JSON and published outputs. The last two commands also need the original worktree with large binary archives and the experiment's original Git objects. The code-only mirror holds their checksums, all coefficient histories, training checkpoint, timing repetitions, errors, control outcomes, jobs and input versions. The original worktree retains the large reference and classical fields for reanalysis.

## Production data flow

```mermaid
flowchart LR
    S[Seeded vortex family] --> A[Reference and FD ladders]
    S --> B[Train analytic curls]
    B --> C[Frozen neural bank]
    C --> D[Mesh, step and quadrature studies]
    C --> E[Grid and step timings]
    C --> F[Accuracy matching]
    A & D & E & F --> G[Independent trajectory checks]
    G --> H[Verified manifests]
    H --> I[Paired resampling and report]
    classDef fitted fill:#e1f3ee,stroke:#007f78
    classDef verify fill:#fff2df,stroke:#b85614
    class B,C fitted
    class G,H verify
```

- The submission script stages tracked source bytes into new directories. Its allowed task names are vclassical, vtrain, vspan, vscale and vmatch, plus vflora through vflord for amendment V2-A1, with optional numeric retry suffixes. Every attempt has its own commit and input hashes. The span, scale, matching and finer-step jobs also stage the checked vtrain checkpoint as frozen.npz.
- The cluster job runs the GPU preflight, production driver and independent audit. The match job returns every dense frame. The scale job stores the low modes and out-of-band energy of full spectral outputs. This lets the audit use Parseval's identity to reproduce large-grid norms. The model histories contain physical frame shifts as well as coefficients.
- The collector checks terminal state, source and output manifests, transfer integrity and negative controls. It deletes only the checked job directory. The finish script serializes local verification.
- The analysis recomputes source, transfer and gate checks. The case bootstrap repeats both endpoint qualification for time order and candidate selection for accuracy matching. The scale fits use the registered high-throughput range. Figures, tables and the lab entry come from checks/fits.json.
