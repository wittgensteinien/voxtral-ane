# Research archives

Reports in this directory are **immutable historical snapshots**. They document the experiments that led to the current pal4 configuration; they do not necessarily describe paths or code state after the release refactoring. Original French reports were translated to English while preserving all original measurements verbatim.

- Old `scripts/...` paths, `/tmp/...` paths, and version numbers describe the context of each experiment.
- Archived measurements are not rewritten or presented as measurements of the final code.
- For installation and usage, follow the root `README.md` and `docs/current/`.
- Any new release metric must come from a traced run on the final cleaned code, then be added to current documentation with its date, environment, and commit.

Retained archive documents directly referenced by the release documentation:

- [PALETTIZATION-2026-12-24.md](PALETTIZATION-2026-12-24.md): 4-bit palettization and residency findings.
- [PERF-FINDINGS.md](PERF-FINDINGS.md): early FP16 bottleneck analysis.
- [VALIDATION-REAL-2026-12-24.md](VALIDATION-REAL-2026-12-24.md): historical 40-clip FLEURS evaluation.
- [benchmarks/pal4/transcribe-spec32-final.md](benchmarks/pal4/transcribe-spec32-final.md): historical smoke-test reference log.

Earlier session recaps and raw benchmark logs were pruned in v0.1.2 and remain accessible in the `v0.1.0` and `v0.1.1` Git tags.
