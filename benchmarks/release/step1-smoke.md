# Step 1 ANE smoke test — refactored code

Run date: 2026-12-25. Machine: MacBook Pro M1 Pro 32 GB, macOS 27.2.1, Python 3.11.14 in the validated Core AI virtual environment. Single ANE process, no concurrent benchmarks.

## Command

From the project root, with the following relative asset paths:

```bash
VOXTRAL_WORK_DIR=/tmp USE_OS_COREAI=1 PYTHONUNBUFFERED=1 \
  .venv/bin/python -B runtime/transcribe_ane.py \
  --wav assets/ane/test_fr.wav \
  --encoder assets/ane/encoder1600/encoder.aimodel \
  --chunks assets/ane/pal4/chunk0/decoder.aimodel \
           assets/ane/pal4/chunk1/decoder.aimodel \
  --lm-head assets/ane/lmhead/lmhead.aimodel \
  --t-mel 1600 --spec-draft 32 --fallback auto \
  --output-dir <temporary-directory-outside-repo>
```

The actual Python interpreter came from the virtual environment validated by `requirements-lock.txt`. Raw artifacts and shell logs are kept outside the repository; the shell log is not published because Python warnings can contain local paths.

## Comparison against the historical reference

Reference: `docs/archive/benchmarks/pal4/transcribe-spec32-final.md` (Markdown conversion of the original log, verified content).

| Check | Reference | Refactored code | Verdict |
|---|---|---|---|
| Text | `Bonjour, ceci est un test de transcription audio sur le neural angine.` | identical | **OK** |
| Generated IDs | 69 | 69, strictly identical in the same order | **OK** |
| SHA256 of compact canonical JSON IDs | `331a78649a9edfe213a214c4fd07530f0e76611305fa6e3a44aa27012535b142` | identical | **OK** |
| Passes | 31 | 31 | **OK** |
| Fallback | — | `not_triggered`, attempt `initial` | **OK** |

ID comparison was performed programmatically by list equality, not visual inspection.

## Timings measured on this smoke run

These values trace the run; they do not replace the n=3 median release benchmark.

| Scope | Value |
|---|---:|
| Shell `real` wall time, imports included | 10.05 s |
| Cold `total_seconds`, excluding initial imports | 6.712375 s |
| `hot_total_seconds`, all attempts | 3.441121 s |
| Selected initial attempt | 3.438428 s |
| Asset load | 2.544668 s |
| Processor | 0.091671 s |
| Encoder | 0.531227 s |
| Prefill | 0.911842 s |
| Decode | 1.883747 s |
| Indicative decode throughput | 36.629131 tok/s |

## Run fingerprints

- Sources: 133 canonical/wrapper Python files + `pyproject.toml` + `requirements-lock.txt`; ordered SHA256 `3f254a7a504551c1a87d0557663603cb49e34913ac5cc27eac789fee39d98e90`.
- `runtime_sha256`: `102f91d2abafcb05a3ecf054f25aadd8a0b8ba130eb0081ab9cdbdfbd09b1b47`.
- Local `assets_sha256`: `cf531e0d84dffaa37072af4167ec919dae8945b33aa7e1b9d88aad71f42ee907`. This fingerprint includes local paths; the HF manifest provides portable file-by-file identity.

Raw artifact digests:

| Artifact | SHA256 |
|---|---|
| `generated_ids.json` | `ecea7d26bd96d68e49123310b7edd003742a56450043ead2c8d5394de4045301` |
| `timing.json` | `2758e4ed35185abbbcbdb92b17da2eb32e94e293e2ff89c3b1749dd0edf119ca` |
| `detection.json` | `bd580ddd2dea9704a43ab4e028a47620bd5e5126b77deaebc699731d1095afe3` |
| `text.txt` | `8e8e6788e3e54f67c019f2065de8925ef6b5f9358afdc55ba7da5c5b159122e0` |

## Hygiene and conclusion

The run left a 768 MiB MPSGraph temporary directory, removed by `tools/clean_ane_temps.sh`; no MPSGraph directory or ANE process remained afterward. Produced JSONs contained no real name or personal path when scanned.

**Non-regression validated on `test_fr.wav` for the refactored code.** This does not replace a new FLEURS campaign or the Step 2 GPU/ANE benchmark.
