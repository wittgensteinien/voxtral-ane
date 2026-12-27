#!/usr/bin/env python3
"""Validation of 'long_concatenated' clips via real segmentation.

For each long_concatenated clip in the source manifest:
  1. Slices the WAV into segments of --segment-seconds (default 12 s) with
     --overlap-seconds (default 2 s) overlap — i.e., a 10 s stride, NOT 10 s
     segments — under <segments-dir>/<clip>/segXXX.wav, with start/end metadata
     (seconds and samples) in <segments-dir>/<clip>/segments.json. Slices via
     raw PCM16 byte copy (no re-encoding, stdlib wave module).
  2. Writes a derived manifest <segments-dir>/manifest.json whose clips
     "<clip>/segXXX" (kind "segment", wav relative to derived manifest) are
     transcribed by eval/ane_batch_validate.py, invoked with --kind all,
     --encoder assets/ane/encoder3000/encoder.aimodel, and --t-mel 3000 by default.
  3. Runs --configs sequentially (default pal4) via ane_batch_validate.py.
     --skip-existing enables resume: already transcribed segments (skipped by
     ane_batch_validate.py) and clips whose text.txt/timing.json/segments.json
     already exist (skipped by this script).
  4. Merges segment texts by removing approximate overlap at each seam — never
     a silent naive concatenation:
       - compares accumulated text suffix / new segment prefix on normalized
         words (lowercase, typographic apostrophe mapped to ', edge punctuation
         stripped, accents preserved);
       - for k from 30 down to 1 words, SequenceMatcher similarity
         2*M/(len(a)+len(b)) between the last k accumulated words and the first
         k words of the segment; keeps the best k (ties broken in favor of
         larger k);
       - seam is reliable if k >= 3 words AND score >= 0.55 (--fusion-threshold);
         original words (case, punctuation) from the accumulated text are kept
         in the overlap region, and only the non-overlapping suffix of the new
         segment is appended;
       - otherwise: direct concatenation + explicit warning (segments.json and
         stderr), so words are never silently dropped.
  5. Writes into <output-dir>/<config>/<clip>/:
       - text.txt      merged transcript (compatible with compute_validation_metrics.py);
       - timing.json   aggregate: sum of segment times, total wall time, segment count;
       - segments.json slicing plan (start/end per segment) + fusion scores.

Raw segment outputs (text.txt, timing.json, run.log) produced via
ane_batch_validate.py: <segments-dir>/ane/<config>/<clip>/segXXX/.

Usage (from project root):
    env/bin/python eval/long_chunk_validate.py --prepare-only
    env/bin/python eval/long_chunk_validate.py --configs pal4 --skip-existing
    python3 eval/long_chunk_validate.py --self-test   # synthetic fusion tests
"""
import argparse
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ane_batch_validate import CONFIGS, DEFAULT_PREFILL  # noqa: E402
from tools.paths import validation_dir  # noqa: E402

# Documented fusion rule (see docstring): a seam is reliable if the best
# overlap spans at least MIN_OVERLAP_WORDS words AND reaches similarity
# threshold FUSION_THRESHOLD; the search is bounded to MAX_OVERLAP_WORDS words.
# Constants and fusion functions live in runtime.fusion (canonical source) and
# are re-exported here for compatibility with historical callers.
from runtime.fusion import (  # noqa: E402
    FUSION_THRESHOLD,
    MAX_OVERLAP_WORDS,
    MIN_OVERLAP_WORDS,
    find_overlap,
    normalize_word,  # noqa: F401  (re-exported for compatibility)
    tokenize,
    word_similarity,  # noqa: F401  (re-exported for compatibility)
)


# ---------------------------------------------------------------------------
# Segment text merging
# ---------------------------------------------------------------------------

def merge_segment_texts(texts, threshold=FUSION_THRESHOLD,
                        min_words=MIN_OVERLAP_WORDS, max_words=MAX_OVERLAP_WORDS):
    """Merges segment texts in order by stripping approximate overlap at each seam.

    Original words (case, punctuation) from the accumulated text are preserved
    in the overlap region; only the non-overlapping suffix of the new segment
    is appended. A seam without reliable overlap (k < min_words or
    score < threshold) falls back to direct concatenation and is ALWAYS
    reported in warnings.

    Returns (merged_text, seams, warnings); seams[i] describes the seam with
    segment index i+1 (0-based index in texts).
    """
    merged_tokens, merged_norms = [], []
    seams, warnings = [], []
    for i, text in enumerate(texts):
        tokens, norms = tokenize(text)
        if i == 0:
            merged_tokens, merged_norms = list(tokens), list(norms)
            continue
        acc_idx = [j for j, n in enumerate(merged_norms) if n]
        seg_idx = [j for j, n in enumerate(norms) if n]
        acc_words = [merged_norms[j] for j in acc_idx]
        seg_words = [norms[j] for j in seg_idx]
        k, score = find_overlap(acc_words, seg_words, max_words)
        reliable = k >= min_words and score >= threshold
        if reliable:
            cut = seg_idx[k - 1] + 1  # first token after the k overlapping words
        else:
            cut = 0
            warnings.append(
                f"segment {i}: unreliable overlap (k={k} words, "
                f"score={score:.3f}, threshold={threshold}, min={min_words} words); "
                f"direct concatenation")
        seams.append({"segment": i, "overlap_words": k,
                      "score": round(score, 4), "reliable": reliable})
        merged_tokens.extend(tokens[cut:])
        merged_norms.extend(norms[cut:])
    return " ".join(merged_tokens), seams, warnings


# ---------------------------------------------------------------------------
# Audio slicing
# ---------------------------------------------------------------------------

def segmentation_plan(duration_seconds, segment_seconds, overlap_seconds):
    """Slicing plan: segments of segment_seconds with stride
    segment_seconds - overlap_seconds covering [0, duration]; the last segment
    ends exactly at duration and no segment is redundant.
    Returns a list of (start_seconds, end_seconds)."""
    stride = segment_seconds - overlap_seconds
    if segment_seconds <= 0 or stride <= 0:
        raise ValueError("must satisfy 0 < overlap-seconds < segment-seconds")
    if duration_seconds <= 0:
        raise ValueError("zero audio duration")
    starts, s = [], 0.0
    while True:
        starts.append(round(s, 6))
        if s + segment_seconds >= duration_seconds:
            break
        s += stride
    return [(st, round(min(st + segment_seconds, duration_seconds), 6))
            for st in starts]


def cut_wav_segments(wav_path, out_dir, segment_seconds, overlap_seconds, expected_sr):
    """Slices a mono PCM16 WAV into segments by exact byte copy (without
    re-encoding). Returns (segment_metadata, sample_rate, duration)."""
    if not wav_path.exists():
        raise ValueError(f"WAV not found: {wav_path}")
    try:
        with wave.open(str(wav_path), "rb") as w:
            nch, sw = w.getnchannels(), w.getsampwidth()
            sr, nframes = w.getframerate(), w.getnframes()
            raw = w.readframes(nframes)
    except wave.Error as e:
        raise ValueError(f"{wav_path}: unreadable WAV ({e})") from e
    if nch != 1 or sw != 2:
        raise ValueError(f"{wav_path}: mono 16-bit PCM WAV required "
                         f"(got {nch} channel(s), {sw * 8} bits)")
    if sr != expected_sr:
        raise ValueError(f"{wav_path}: unexpected sample rate {sr} Hz "
                         f"(expected {expected_sr} Hz)")
    duration = nframes / sr
    plan = segmentation_plan(duration, segment_seconds, overlap_seconds)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = []
    for i, (start, end) in enumerate(plan):
        s0 = int(round(start * sr))
        s1 = min(int(round(end * sr)), nframes)
        fname = f"seg{i:03d}.wav"
        with wave.open(str(out_dir / fname), "wb") as o:
            o.setnchannels(1)
            o.setsampwidth(2)
            o.setframerate(sr)
            o.writeframes(raw[s0 * 2:s1 * 2])
        metas.append({
            "index": i,
            "file": fname,
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": round((s1 - s0) / sr, 6),
            "start_sample": s0,
            "end_sample": s1,
        })
    return metas, sr, duration


# ---------------------------------------------------------------------------
# Preparation: WAV segments + derived manifest for ane_batch_validate.py
# ---------------------------------------------------------------------------

def prepare_segments(args, manifest, selected, segments_dir):
    """Slices selected clips and writes the derived manifest.
    Returns (plans, derived_manifest_path); plans[clip] = segment metadata."""
    sample_rate = manifest.get("sample_rate", 16000)
    stride = round(args.segment_seconds - args.overlap_seconds, 6)
    plans, derived_clips = {}, {}
    for name, clip in selected:
        wav_path = args.manifest.parent / clip["wav"]
        metas, sr, duration = cut_wav_segments(
            wav_path, segments_dir / name,
            args.segment_seconds, args.overlap_seconds, sample_rate)
        plans[name] = metas
        decoupage = {
            "clip": name,
            "source_wav": str(wav_path),
            "sample_rate": sr,
            "duration_seconds": round(duration, 6),
            "segment_seconds": args.segment_seconds,
            "overlap_seconds": args.overlap_seconds,
            "stride_seconds": stride,
            "segments": metas,
        }
        (segments_dir / name / "segments.json").write_text(
            json.dumps(decoupage, ensure_ascii=False, indent=2), encoding="utf-8")
        for m in metas:
            seg_name = f"{name}/seg{m['index']:03d}"
            derived_clips[seg_name] = {
                "name": seg_name,
                "kind": "segment",
                "parent": name,
                "segment_index": m["index"],
                "start_seconds": m["start_seconds"],
                "end_seconds": m["end_seconds"],
                "duration_seconds": m["duration_seconds"],
                "wav": f"{name}/{m['file']}",
                "source_wav": clip["wav"],
                "license": clip.get("license", manifest.get("license")),
            }
        print(f"  {name}: {duration:.2f} s -> {len(metas)} segments "
              f"({args.segment_seconds:g} s, overlap {args.overlap_seconds:g} s, "
              f"stride {stride:g} s) in {segments_dir / name}", flush=True)
    derived = {
        "sample_rate": sample_rate,
        "source_manifest": str(args.manifest),
        "method": (f"slicing long_concatenated clips into {args.segment_seconds:g} s "
                   f"segments with {args.overlap_seconds:g} s overlap "
                   f"(stride {stride:g} s)"),
        "segment_seconds": args.segment_seconds,
        "overlap_seconds": args.overlap_seconds,
        "stride_seconds": stride,
        "clips": derived_clips,
    }
    segments_dir.mkdir(parents=True, exist_ok=True)
    derived_path = segments_dir / "manifest.json"
    derived_path.write_text(json.dumps(derived, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return plans, derived_path


# ---------------------------------------------------------------------------
# ANE transcription via ane_batch_validate.py + reading raw outputs
# ---------------------------------------------------------------------------

def run_ane_batch(args, derived_path, segments_dir, config, clip_name,
                  n_segments, prefill_qlen):
    """Runs eval/ane_batch_validate.py on the segments of one clip for a config.
    Raw outputs: <segments-dir>/ane/<config>/<clip>/segXXX/."""
    seg_names = [f"{clip_name}/seg{i:03d}" for i in range(n_segments)]
    cmd = [
        sys.executable, "eval/ane_batch_validate.py",
        "--manifest", str(derived_path),
        "--output-dir", str(segments_dir / "ane"),
        "--encoder", str(args.encoder),
        "--t-mel", str(args.t_mel),
        "--configs", config,
        "--kind", "all",
        "--spec-draft", str(args.spec_draft),
        "--prefill-qlen", str(prefill_qlen),
        "--names", *seg_names,
    ]
    if args.skip_existing:
        cmd.append("--skip-existing")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print(f"RUN {config}/{clip_name}: {n_segments} segment(s) via "
          f"ane_batch_validate.py (encoder={args.encoder}, t_mel={args.t_mel}, "
          f"spec_draft={args.spec_draft}, prefill_qlen={prefill_qlen})", flush=True)
    completed = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
    return completed.returncode


def read_segment_outputs(segments_dir, config, clip_name, metas):
    """Reads raw text.txt/timing.json for segments.
    Returns (texts, timings, errors); texts/timings align with metas when
    errors is empty."""
    texts, timings, errors = [], [], []
    for m in metas:
        raw = segments_dir / "ane" / config / clip_name / f"seg{m['index']:03d}"
        text_path, timing_path = raw / "text.txt", raw / "timing.json"
        if not text_path.exists() or not timing_path.exists():
            errors.append(f"seg{m['index']:03d}: missing text.txt/timing.json "
                          f"in {raw} (see run.log)")
            continue
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        if timing.get("timed_out") or timing.get("returncode") not in (0, None):
            errors.append(f"seg{m['index']:03d}: failed run "
                          f"(returncode={timing.get('returncode')}, "
                          f"timed_out={timing.get('timed_out')}); "
                          f"see {raw / 'run.log'}")
            continue
        texts.append(text_path.read_text(encoding="utf-8"))
        timings.append(timing)
    return texts, timings, errors


# ---------------------------------------------------------------------------
# Synthetic self-tests of the fusion function (no audio, no model)
# ---------------------------------------------------------------------------

def run_self_test():
    print("Segment fusion self-test (synthetic, no audio or model):")
    failures = []

    def check(name, ok, detail=""):
        line = f"  [{'OK' if ok else 'FAIL'}] {name}"
        if not ok and detail:
            line += f" -- {detail}"
        print(line)
        if not ok:
            failures.append(name)

    # 1. exact overlap
    s1 = "one two three four five six seven"
    s2 = "five six seven eight nine ten"
    merged, seams, warnings = merge_segment_texts([s1, s2])
    check("exact overlap: merged text",
          merged == "one two three four five six seven eight nine ten", merged)
    check("exact overlap: k=3, score=1.0, reliable",
          seams[0]["overlap_words"] == 3 and seams[0]["score"] == 1.0
          and seams[0]["reliable"], str(seams[0]))
    check("exact overlap: no warnings", not warnings, str(warnings))

    # 2. approximate overlap (one substitution inside overlap region)
    s1 = "alpha bravo charlie delta echo foxtrot golf hotel"
    s2 = "echo foxtrot xray hotel india juliet kilo lima"
    merged, seams, warnings = merge_segment_texts([s1, s2])
    check("approximate overlap: merged text",
          merged == "alpha bravo charlie delta echo foxtrot golf hotel "
                    "india juliet kilo lima", merged)
    check("approximate overlap: k=4, score=0.75, reliable",
          seams[0]["overlap_words"] == 4 and abs(seams[0]["score"] - 0.75) < 1e-9
          and seams[0]["reliable"], str(seams[0]))
    check("approximate overlap: substituted word discarded, original words preserved",
          "xray" not in merged.split() and merged.split().count("golf") == 1, merged)

    # 3. case/punctuation/accent normalization; original words preserved in output
    s1 = "Voici le Nouveau Système."
    s2 = "le nouveau système est prêt"
    merged, seams, warnings = merge_segment_texts([s1, s2])
    check("case/punctuation/accents: merged text",
          merged == "Voici le Nouveau Système. est prêt", merged)
    check("case/punctuation/accents: k=3, score=1.0, reliable",
          seams[0]["overlap_words"] == 3 and seams[0]["score"] == 1.0
          and seams[0]["reliable"], str(seams[0]))

    # 4. chain of three segments
    s1 = "the sun rises over the green hills"
    s2 = "the green hills are calm in spring"
    s3 = "calm in spring the flowers bloom"
    merged, seams, warnings = merge_segment_texts([s1, s2, s3])
    check("3-segment chain: merged text",
          merged == "the sun rises over the green hills are calm in spring "
                    "the flowers bloom", merged)
    check("3-segment chain: 2 reliable seams",
          len(seams) == 2 and all(s["reliable"] for s in seams), str(seams))

    # 5. no reliable overlap -> flagged direct concatenation
    merged, seams, warnings = merge_segment_texts(["alpha bravo charlie delta",
                                                   "one two three four"])
    check("no overlap: direct concatenation",
          merged == "alpha bravo charlie delta one two three four", merged)
    check("no overlap: unreliable seam + warning",
          not seams[0]["reliable"] and len(warnings) == 1, str((seams, warnings)))

    # 6. empty segment
    merged, seams, warnings = merge_segment_texts(["alpha bravo", "", "charlie delta"])
    check("empty segment: no crash, seams flagged",
          merged == "alpha bravo charlie delta" and len(seams) == 2
          and all(not s["reliable"] for s in seams) and len(warnings) == 2,
          str((merged, seams, warnings)))

    # 7. similarity threshold respected (same input as test 2, threshold 0.9)
    s1 = "alpha bravo charlie delta echo foxtrot golf hotel"
    s2 = "echo foxtrot xray hotel india juliet kilo lima"
    merged, seams, warnings = merge_segment_texts([s1, s2], threshold=0.9)
    check("threshold: score 0.75 < 0.9 -> unreliable seam, flagged concatenation",
          not seams[0]["reliable"] and len(warnings) == 1 and merged == s1 + " " + s2,
          str((seams[0], merged)))

    if failures:
        print(f"Self-test: {len(failures)} failure(s): {failures}")
        return 1
    print("Self-test: all tests passed.")
    return 0


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Validation of long_concatenated clips via real segmentation "
                    "(default 12 s / 2 s overlap), ANE transcription via "
                    "ane_batch_validate.py, and segment text merging.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--manifest", type=Path,
                    default=validation_dir() / "manifest.json",
                    help="source validation manifest")
    ap.add_argument("--output-dir", type=Path,
                    default=validation_dir() / "ane",
                    help="root of merged results <output-dir>/<config>/<clip>/ "
                         "(same default as ane_batch_validate.py)")
    ap.add_argument("--segments-dir", type=Path, default=None,
                    help="WAV segments + derived manifest "
                         "(default: <manifest.parent>/segments)")
    ap.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=["pal4"],
                    help="ANE configs executed sequentially")
    ap.add_argument("--names", nargs="*", default=None,
                    help="only process these long_concatenated clips")
    ap.add_argument("--segment-seconds", type=float, default=12.0,
                    help="segment duration")
    ap.add_argument("--overlap-seconds", type=float, default=2.0,
                    help="overlap between consecutive segments")
    ap.add_argument("--encoder", type=Path,
                    default=Path("assets/ane/encoder3000/encoder.aimodel"),
                    help="ANE encoder asset passed to ane_batch_validate.py")
    ap.add_argument("--t-mel", type=int, default=3000,
                    help="encoder mel frames (--t-mel for ane_batch_validate.py)")
    ap.add_argument("--spec-draft", type=int, default=32,
                    help="speculative draft token (-1 = disabled)")
    ap.add_argument("--prefill-qlen", type=int, choices=(8, 16, 64), default=None,
                    help="prefill qlen (default: per-config value from ane_batch_validate.py)")
    ap.add_argument("--fusion-threshold", type=float, default=FUSION_THRESHOLD,
                    help="similarity threshold for a reliable overlap "
                         f"(min {MIN_OVERLAP_WORDS} words, max {MAX_OVERLAP_WORDS} words)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="resume: skip already transcribed segments and clips "
                         "whose merged output is already present")
    ap.add_argument("--prepare-only", action="store_true",
                    help="generate segments + derived manifest without running ANE")
    ap.add_argument("--self-test", action="store_true",
                    help="synthetic tests of the fusion function (no audio or model)")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not (0 < args.overlap_seconds < args.segment_seconds):
        ap.error("must satisfy 0 < --overlap-seconds < --segment-seconds")
    if not (0.0 <= args.fusion_threshold <= 1.0):
        ap.error("--fusion-threshold must be in [0, 1]")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    segments_dir = args.segments_dir or (args.manifest.parent / "segments")
    selected = [(name, clip) for name, clip in manifest["clips"].items()
                if clip.get("kind") == "long_concatenated"
                and (args.names is None or name in args.names)]
    if not selected:
        raise ValueError("no long_concatenated clip selected in manifest")

    print(f"Preparing segments in {segments_dir} ...", flush=True)
    plans, derived_path = prepare_segments(args, manifest, selected, segments_dir)
    total_seg = sum(len(m) for m in plans.values())
    print(f"Derived manifest: {derived_path} ({total_seg} segments)", flush=True)
    if args.prepare_only:
        return 0

    errors = []
    for config in args.configs:
        prefill_qlen = args.prefill_qlen or DEFAULT_PREFILL[config]
        for name, clip in selected:
            out_clip = args.output_dir / config / name
            done = [out_clip / f for f in ("text.txt", "timing.json", "segments.json")]
            if args.skip_existing and all(p.exists() for p in done):
                print(f"SKIP {config}/{name} (merged output already present in {out_clip})",
                      flush=True)
                continue
            t0 = time.perf_counter()
            rc = run_ane_batch(args, derived_path, segments_dir, config, name,
                               len(plans[name]), prefill_qlen)
            if rc != 0:
                errors.append(f"{config}/{name}: ane_batch_validate.py failed (rc={rc})")
                print(f"ERROR {config}/{name}: ane_batch_validate.py rc={rc}", flush=True)
                continue
            texts, timings, seg_errors = read_segment_outputs(
                segments_dir, config, name, plans[name])
            if seg_errors:
                errors.extend(f"{config}/{name}: {e}" for e in seg_errors)
                for e in seg_errors:
                    print(f"ERROR {config}/{name} {e}", flush=True)
                continue
            t_f0 = time.perf_counter()
            merged_text, seams, warnings = merge_segment_texts(
                texts, threshold=args.fusion_threshold)
            fusion_s = time.perf_counter() - t_f0
            for w in warnings:
                print(f"WARN {config}/{name}: {w}", flush=True)
            wall_total = time.perf_counter() - t0

            out_clip.mkdir(parents=True, exist_ok=True)
            (out_clip / "text.txt").write_text(merged_text, encoding="utf-8")
            n = len(plans[name])
            timing_agg = {
                "config": config,
                "clip": name,
                "kind": "long_concatenated",
                "segmented": True,
                "n_segments": n,
                "audio_seconds": plans[name][-1]["end_seconds"],
                "segment_seconds": args.segment_seconds,
                "overlap_seconds": args.overlap_seconds,
                "stride_seconds": round(args.segment_seconds - args.overlap_seconds, 6),
                "encoder": str(args.encoder),
                "t_mel": args.t_mel,
                "spec_draft": args.spec_draft,
                "prefill_qlen": prefill_qlen,
                "sum_segment_total_seconds": round(
                    sum(t.get("total_seconds", 0.0) for t in timings), 3),
                "sum_segment_wall_seconds": round(
                    sum(t.get("wall_seconds", 0.0) for t in timings), 3),
                "total_seconds": round(sum(t.get("total_seconds", 0.0) for t in timings), 3),
                "wall_seconds": round(wall_total, 3),
                "wall_total_seconds": round(wall_total, 3),
                "prefill_seconds": round(sum(t.get("prefill_seconds", 0.0) for t in timings), 3),
                "decode_seconds": round(sum(t.get("decode_seconds", 0.0) for t in timings), 3),
                "encoder_seconds": round(sum(t.get("encoder_seconds", 0.0) for t in timings), 3),
                "asset_load_seconds": round(sum(t.get("asset_load_seconds", 0.0) for t in timings), 3),
                "generated_tokens": sum(t.get("generated_tokens", 0) for t in timings),
                "passes": sum(t.get("passes", 0) for t in timings),
                "decode_tokens_per_second": (
                    sum(t.get("generated_tokens", 0) for t in timings)
                    / sum(t.get("decode_seconds", 0.0) for t in timings)
                    if sum(t.get("decode_seconds", 0.0) for t in timings) > 0 else None
                ),
                "returncode": 0,
                "timed_out": False,
                "fusion_seconds": round(fusion_s, 4),
                "merged_words": len(merged_text.split()),
                # A merge with warnings is a direct concatenation: text may
                # duplicate or drop words at seams. Record this in timing so
                # metrics are not interpreted as a measurement of model quality.
                "fusion_reliable": not warnings,
                "fusion_warnings": warnings,
                "fusion_seams": seams,
            }
            (out_clip / "timing.json").write_text(
                json.dumps(timing_agg, ensure_ascii=False, indent=2), encoding="utf-8")
            segments_doc = {
                "clip": name,
                "config": config,
                "source_wav": clip["wav"],
                "segment_seconds": args.segment_seconds,
                "overlap_seconds": args.overlap_seconds,
                "stride_seconds": round(args.segment_seconds - args.overlap_seconds, 6),
                "segments": [
                    {**m,
                     "name": f"{name}/seg{m['index']:03d}",
                     "text_words": len(texts[i].split()),
                     "total_seconds": timings[i].get("total_seconds"),
                     "wall_seconds": timings[i].get("wall_seconds"),
                     "returncode": timings[i].get("returncode")}
                    for i, m in enumerate(plans[name])
                ],
                "fusion": {
                    "method": "best overlap suffix(accumulated text)/"
                              "prefix(segment) on normalized words, SequenceMatcher "
                              "similarity, k from 30 down to 1 words",
                    "threshold": args.fusion_threshold,
                    "min_overlap_words": MIN_OVERLAP_WORDS,
                    "max_overlap_words": MAX_OVERLAP_WORDS,
                    "seams": seams,
                    "warnings": warnings,
                },
                "merged_words": len(merged_text.split()),
            }
            (out_clip / "segments.json").write_text(
                json.dumps(segments_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            state = "OK" if not warnings else "UNRELIABLE FUSION"
            print(f"{state} {config}/{name}: {n} segments merged in {wall_total:.1f} s "
                  f"-> {out_clip / 'text.txt'}", flush=True)
            if warnings:
                print(f"  /!\\ {len(warnings)} unreliable seam(s): the WER of this clip "
                      "measures the merge, not the model. Prefer direct mode or adjust "
                      "slicing.", flush=True)
            print(f"  text: {merged_text[:160]}", flush=True)

    if errors:
        print(f"\n{len(errors)} error(s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
