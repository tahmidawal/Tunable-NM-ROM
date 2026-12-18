# Thin double shear study

Read [the registration](../DESIGN-v3.md) for the qualification rule and frozen choices and [the generated report](../REPORT.md) for results. The accepted smooth-family material remains under [v2](../v2/README.md), with its reports archived as [REPORT-v2.md](../REPORT-v2.md) and [LAB-LOG-ENTRY-v2.md](../LAB-LOG-ENTRY-v2.md).

## Check the published files

In this directory run each command separately using the shared GB10 wrapper.

```bash
bash local.sh make_report.py --check
bash local.sh check_prior.py
bash local.sh test_fits.py
bash local.sh check_matches.py
```

The first check compares the current plot, report and lab entry byte for byte with fresh in-memory renders of checks/fits.json. The next one verifies the archived smooth-family files directly against the unchanged v2 generator. The last two check bootstrap logic against a scalar implementation and repeat the matching search from individual timed calls. For v1 run the parent directory's local.sh and make_report.py there. Do not run the older v2 writer against the current report paths.

To refit, use the original experiment worktree with its complete Git history and original large local files. The code-only mirror carries the data hashes, per-frame scores, coefficient histories, timing repetitions, fitted summaries and frozen checkpoint. It cannot reconstruct the original job directories without the large files. These commands check the binaries, revalidate provenance, recompute the fits and rebuild the outputs.

```bash
sha256sum -c LARGE_FILES.sha256
bash finalize.sh
```

## Provenance

```mermaid
flowchart LR
    P[Classical pilot] --> C[Same-input control]
    C --> D[Qualify flow and freeze menu]
    D --> T[Dense training]
    T --> H[Freeze checkpoint hash]
    H --> E[Open held-out cases]
    E --> A[Classical study]
    E --> B[Span study]
    E --> Q[Large-grid timing]
    E --> M[Matched timing]
    M --> S[S1 contiguous Fourier copy]
    B --> L[S1 finer LSPG steps]
    A & B & Q & M --> G[Independent checks]
    S & L --> G
    G --> R[Paired fits and report]
    classDef fixed fill:#ddf1ed,stroke:#056d60
    classDef verify fill:#ffedda,stroke:#bd591e
    class D,H fixed
    class C,G verify
```

Each submit stages a manifest from a specific commit in an exclusive directory under the shared namespace. The queue is locked at submission and limits are charged using requested reservations in allocated-v3. Actual GPU time in the report uses terminal scheduler accounting. Pending requests can be shortened below the reservation for backfill. The collector checks provenance, transfer hashes and terminal state, then removes the verified job directory. Its local checks are serialized.

The classical solver stores normalized Fourier vorticity coefficients on a half-plane of the streamwise strip. Its independent audit constructs two velocity components and accounts for missing modes. The neural audit reconstructs potential features and curls from the saved parameters. For each trajectory the independent error formula sums represented mode errors and the energy of the orthogonal complement. Timed physical queries have separate Parseval checks and negative controls. In the matching ladder each record includes the time and every frame score from one invocation. The bootstrap resamples entire case histories, preserving pairing across solver choices, widths, tolerances and output times.

The first matching attempt reached the scheduler time limit partway through the menu. Its incomplete field stream is hashed only for provenance. The timeout archive script checks the terminal status, job identity and hashes before cleanup. S1 repeats the complete menu using contiguous copies in Fourier space. It supplies all matched comparisons. The extra floor job uses exactly the same reference archive as the span job. The fitter checks that hash, the frozen bank hash, the paired cohorts, each reservation in checks/allocated-v3 and actual usage.
