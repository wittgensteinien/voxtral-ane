# Operations and hygiene

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `USE_OS_COREAI` | set to `1` | Use the system Core AI runtime |
| `VOXTRAL_PYTHON` | `python3` in shell scripts | Interpreter from the validated venv |
| `VOXTRAL_WORK_DIR` | `tempfile.gettempdir()` | Root for temporary artifacts; `/tmp` reproduces the historical local layout |
| `VOXTRAL_VALIDATION_DIR` | `work_dir()/voxtral-validation` | Validation corpora and results |
| `VOXTRAL_EXPORTS_DIR` | `work_dir()/voxtral-exports` | Temporary ANE exports |
| `VOXTRAL_GENERALIZATION_DIR` | `~/.local/share/voxtral-generalization-40` | 40-clip FLEURS corpus |
| `VOXTRAL_ATTRIBUTION_DIR` | `~/.local/share/voxtral-generalization` | Encoder/decoder attribution corpus |
| `VOXTRAL_WORKER_SOCKET` | `work_dir()/voxtral-ane-worker.sock` | Unix socket for the worker |
| `VOXTRAL_COREAI_CACHE_ROOT` | `~/Library/Caches/coreai-cache` | Cache root discovered by SHA256 for prewarming |
| `VOXTRAL_COREAI_CACHE_DIR` | unset | Force an exact `python` cache directory |
| `VOXTRAL_CACHE_QUARANTINE_DIR` | `~/.local/share/ane-cache-quarantine` | Quarantine for corrupted cache entries |
| `VOXTRAL_MPSGRAPH_ROOT` | `/var/folders` | Scan root for the MPSGraph cleaner |

Relative paths supplied through these variables are resolved from the project root, not the caller's current directory. Set `VOXTRAL_PYTHON` as shown in the root README quickstart; the commands below use that interpreter.

## Tests and compilation checks

```bash
export VOXTRAL_WORK_DIR=/tmp  # reuse archived local corpora when present
"$VOXTRAL_PYTHON" -B -m unittest discover -s tests -t . -v
"$VOXTRAL_PYTHON" -B -m py_compile runtime/*.py eval/*.py export/*.py tools/*.py tests/*.py
```

HF tests use a fake `snapshot_download`: no network. Cleaner and prewarm unit tests must use fictitious directories and root overrides; never run them against the real cache.

## Hot worker

```bash
"$VOXTRAL_PYTHON" runtime/ane_worker.py \
  --encoder "$SNAPSHOT/encoder1600/encoder.aimodel" \
  --chunks "$SNAPSHOT/pal4/chunk0/decoder.aimodel" \
           "$SNAPSHOT/pal4/chunk1/decoder.aimodel" \
  --lm-head "$SNAPSHOT/lmhead/lmhead.aimodel"

"$VOXTRAL_PYTHON" runtime/ane_worker_client.py health
"$VOXTRAL_PYTHON" runtime/ane_worker_client.py stats
"$VOXTRAL_PYTHON" runtime/ane_worker_client.py shutdown
```

`$SNAPSHOT` must refer to a verified HF snapshot as shown in the root README. The worker serializes requests and recreates states/wrappers for every attempt. Do not start a second worker or ANE benchmark while it is in use.

## MPSGraph cleanup

```bash
bash tools/clean_ane_temps.sh
```

Without options, only `mpsgraph-<pid>-...` directories whose PID is dead are removed; unexpected names and live processes are preserved. `--all` removes all temporary directories and must be used only when no ANE process is running.

## Prewarming and corrupted cache

```bash
zsh tools/ane_prewarm.sh
```

The script probes assets, discovers the cache entry by SHA256 without a hard-coded macOS build, quarantines it if loading fails, and probes again to recompile. It is not a generic cleaner.

## Hugging Face manifest

```bash
"$VOXTRAL_PYTHON" tools/build_hf_manifest.py \
  --root /path/to/staging \
  --output /path/to/staging/manifest.json \
  --source-repo mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --source-revision 8160ae27f7475eb76809dc4ac296817a05fc60e8 \
  --tag v0.1.0 \
  --benchmark-summary benchmarks/release/gpu-vs-ane-v5/summary.json \
  --runtime coreai-core==1.0.0b3 \
  --runtime coreai-torch==0.4.3 \
  --runtime torch==2.9.0 \
  encoder1600/encoder.aimodel encoder3000/encoder.aimodel \
  pal4/chunk0/decoder.aimodel pal4/chunk1/decoder.aimodel \
  lmhead/lmhead.aimodel tekken.json config.json processor_config.json generation_config.json
```

Add any required `--runtime` or `--source-file-sha256` options. `--benchmark-summary` copies the schema, source tree, summary SHA256, and actual validation statuses into `manifest.benchmark`. The staging root must contain only bundles intended for distribution. The script verifies the snapshot before writing the manifest and prints the SHA256 to use as the download pin.

## ANE non-regression smoke test

Use the short README command with `--output-dir /path/to/smoke`. Compare text, `generated_ids.json`, pass count, and timing scopes with the historical reference: text `Bonjour, ceci est un test de transcription audio sur le neural angine.`, 69 tokens, and 31 passes. Do not infer real ANE non-regression from fake-runner unit tests alone.
