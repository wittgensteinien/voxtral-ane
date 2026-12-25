# Clean-room validation — v0.1.0

Date: 2026-12-25.

## Scope

This was a **functional clean-room validation**, not a performance benchmark. No new speed, energy, RTF, or quality metrics are claimed here. The release performance figures remain those of the separately traced v5 release campaign.

- Tested Git commit: `58ea5c2b36b63121a527310319675ea86d333b02`.
- Runtime source-tree SHA256: `878e6f0951e3ae503ae3b922cb1382f359bbd5db91efb38b9613fc43f8204a77` (143 files). Documentation files are outside this hash.
- Machine: the same MacBook Pro M1 Pro, 32 GB, macOS 27.2.1 used for the release benchmarks.
- A fresh clone and a fresh Python 3.11.14 virtual environment were used.
- The two small local test corpora were copied into the clean-room. Audio files are not published in the code repository.

## Installation

The documented installation path completed successfully:

1. `uv venv --python 3.11`;
2. installation of the exact `requirements-lock.txt` set;
3. editable installation of the project with `--no-deps`;
4. import smoke tests for Core AI, PyTorch, Transformers, and the project runtime.

The installed versions matched the validated environment, including `coreai-core==1.0.0b3`, `coreai-torch==0.4.3`, `coreai-opt==0.5.0`, `torch==2.9.0`, and `transformers==5.12.1`.

## Verified Hugging Face download

The model was downloaded from `wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4` at revision `main` into a fresh cache and local directory.

- Manifest SHA256: `30e382f1b60981a1b0b1ce80da78c046418c6cf4fcb22c0bcf170c652a702763`.
- **19/19 manifested files** passed size and SHA256 verification.
- **5/5 `.aimodel` bundles** were complete:
  - `encoder1600/encoder.aimodel`;
  - `encoder3000/encoder.aimodel`;
  - `lmhead/lmhead.aimodel`;
  - `pal4/chunk0/decoder.aimodel`;
  - `pal4/chunk1/decoder.aimodel`.

This run also exercised the Hugging Face bookkeeping case covered by the loader regression test: `.cache/huggingface` metadata is excluded from model-bundle content checks without relaxing checks inside real bundles.

## Functional transcription

| Clip | Workflow | Functional result |
|---|---|---|
| `fr_10` | `encoder1600`, spec32 | Non-empty text, 144 generated tokens, fallback `not_triggered` |
| `en_long_58` | VAD + `encoder1600`, spec32 | 8 segments, 147 merged words, reliable fusion, 0 transcription warnings |

Text SHA256 values:

- `fr_10`: `f144969d0ad5b7bd14d3722b4e23aa1b02f18e497d9aab9d17c0e1a0913284e1`;
- `en_long_58`: `991d9b2ffb8ae0d92ad11eef89336c79c858c383f8c0e061f9d2a23cbba12b8d`.

No wall-time, RTF, tokens/s, or new WER result from this functional pass is used as a release claim.

## Cold specialization check

The native Core AI cache did not expose a supported redirection setting. To test compilation rather than assume it, the existing cache entries for the following four assets were moved reversibly into a quarantine directory; none was deleted:

- `lmhead/lmhead.aimodel` / `lm_head`;
- `pal4/chunk0/decoder.aimodel` / `extend_512_8`;
- `pal4/chunk1/decoder.aimodel` / `extend_512_8`;
- `encoder1600/encoder.aimodel` / `encode`.

All four load/function probes then passed after the cache miss. New cache entries were present, and the quarantined originals remained preserved. A fresh `fr_10` transcription on the recompiled assets passed with fallback `not_triggered`; its text SHA256 was **identical** to the preserved warm-cache run.

`encoder3000` was downloaded and SHA256-verified, but was **not** cold-recompiled in this pass. No cold-compilation claim is made for that encoder.

## Tests

The complete suite was run again after the cold-specialization check:

```text
Ran 191 tests
OK
```

Result: **191/191 passing, 0 skipped**. Local evidence manifests preserve SHA256 hashes for the installation, download, transcription, cold-cache, and test logs.

## Limits

- This is same-machine validation, not independent validation on another Mac or macOS version.
- Cold specialization was explicitly checked for `encoder1600`, both decoder chunks, and `lm_head`; it was not checked for `encoder3000`.
- Functional success does not establish general transcription-quality equivalence or production readiness.
