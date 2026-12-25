# Research archives

Reports in this directory are **immutable historical snapshots**. They document the experiments that led to the current pal4 configuration; they do not necessarily describe paths or code state after the release refactoring. Some reports are in French and are preserved in their original language.

- Old `scripts/...` paths, `/tmp/...` paths, and version numbers describe the context of each experiment.
- Archived measurements are not rewritten or presented as measurements of the final code.
- For installation and usage, follow the root `README.md` and `docs/current/`.
- Any new release metric must come from a traced run on the final cleaned code, then be added to current documentation with its date, environment, and commit.

Archived topics include palettization, performance findings, real-audio validation, session recap, degeneracy/fallback, the hot worker, and long-audio VAD. Older `benchmarks/` results are preserved as 15 Markdown reports under `docs/archive/benchmarks/`. Six logs were converted with verified content; 16 non-Markdown raw artifacts are retained outside the repository in the session backup.
