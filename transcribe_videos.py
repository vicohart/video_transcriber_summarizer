import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from tqdm import tqdm

# OpenAI SDK v1.x
from openai import OpenAI


# ---------- Helpers ----------

def run_csv_summarizer(srt_path: Path, language_code: str, model: str = "gpt-4o") -> None:
    """
    Invoke summarize_transcripts.py as a subprocess on a single SRT.
    Writes <name>.csv next to the SRT (semicolon-delimited).
    """
    try:
        summarize_script = Path(__file__).with_name("summarize_transcripts.py")
        subprocess.run(
            [sys.executable, str(summarize_script), str(srt_path), "--lang", language_code, "--model", model],
            check=True
        )
        print(f"✅ CSV summary saved: {srt_path.with_suffix('.csv')}")
    except subprocess.CalledProcessError as e:
        print(f"⚠️ CSV summarizer failed for {srt_path.name}: {e}")


def run_ffmpeg(cmd: List[str]) -> None:
    """Run ffmpeg/ffprobe and raise on failure."""
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        msg = e.stderr.strip() or e.stdout.strip()
        raise RuntimeError(f"FFmpeg error: {msg}") from e

def ensure_ffmpeg_available() -> None:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        subprocess.run(["ffprobe", "-version"], capture_output=True, check=True)
    except Exception:
        raise RuntimeError(
            "ffmpeg/ffprobe not found. On Windows, install with:\n"
            "  winget install Gyan.FFmpeg\n"
            "Then restart your terminal."
        )

def ffprobe_duration_seconds(audio_path: Path) -> float:
    """Return duration in seconds using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)
    ]
    try:
        out = subprocess.check_output(cmd, text=True).strip()
        return float(out)
    except Exception:
        return 0.0

def list_videos(root: Path, recursive: bool) -> List[Path]:
    pat = "**/*.mp4" if recursive else "*.mp4"
    return sorted(p for p in root.glob(pat) if p.is_file())

def sanitize_basename(p: Path) -> str:
    # Keep original stem; Windows-safe already from file system.
    return p.stem

def make_subdirs(base: Path) -> Tuple[Path, Path, Path]:
    audio_dir = base / "_audio"
    transcripts_dir = base / "_transcripts"
    structured_dir = base / "_structured"
    audio_dir.mkdir(exist_ok=True)
    transcripts_dir.mkdir(exist_ok=True)
    structured_dir.mkdir(exist_ok=True)
    return audio_dir, transcripts_dir, structured_dir

def ffmpeg_extract_audio(
    src_video: Path,
    dst_audio: Path,
    audio_format: str = "mp3",
    bitrate: str = "64k",
    sample_rate: int = 16000,
    channels: int = 1,
) -> None:
    """
    Extracts audio as mono, 16kHz (by default). Overwrites if target missing (we pre-check).
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(src_video),
        "-ac", str(channels),
        "-ar", str(sample_rate),
    ]
    if audio_format.lower() in ("mp3", "aac", "m4a", "ogg"):
        cmd += ["-b:a", bitrate]
    cmd += [str(dst_audio)]
    run_ffmpeg(cmd)

def ffmpeg_segment_audio(
    src_audio: Path,
    seg_dir: Path,
    base_name: str,
    segment_minutes: int,
) -> List[Path]:
    """
    Segments an audio file into fixed-length chunks.
    Returns the list of segment file paths.
    """
    seg_dir.mkdir(exist_ok=True)
    pattern = seg_dir / f"{base_name}_part_%03d{src_audio.suffix}"
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src_audio),
        "-f", "segment",
        "-segment_time", str(segment_minutes * 60),
        "-c", "copy",
        str(pattern)
    ]
    run_ffmpeg(cmd)
    return sorted(seg_dir.glob(f"{base_name}_part_*{src_audio.suffix}"))

def clean_repetitions(text: str) -> str:
    """
    Reduce obvious looping artifacts (e.g., 'e e e e ...', '... ... ...').
    Keeps natural fillers but caps extreme repetitions.
    """
    # Collapse long runs of dots/punctuation
    text = re.sub(r'(\.\s*){3,}', ' … ', text)
    text = re.sub(r'([,!?:;.\-–—])\s*(\1\s*){2,}', r'\1 ', text)

    # Single-word loops: limit to at most 3 repeats
    text = re.sub(r'\b(\w{1,20})(?:\s+\1){3,}\b', r'\1 \1 \1', text, flags=re.IGNORECASE)

    # Common PT fillers capped to 3
    for filler in [r"e", r"aí", r"né", r"tá", r"sim"]:
        pattern = rf'\b({filler})(?:\s+\1){{3,}}\b'
        text = re.sub(pattern, r'\1 \1 \1', text, flags=re.IGNORECASE)

    # Repeated bi/tri-grams collapsed
    text = re.sub(r'((?:\b\w+\b\s+){1,2}\b\w+\b)(?:\s+\1){3,}', r'\1', text, flags=re.IGNORECASE)

    # Whitespace cleanup
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# ---------- Transcription ----------

def transcribe_file_verbose_json(
    client: OpenAI,
    audio_path: Path,
    model: str = "whisper-1",
    temperature: float = 0.0,
    language_code: str = "pt",
) -> dict:
    """
    Returns Whisper 'verbose_json' dict:
    {
      "task":"transcribe",
      "language":"pt",
      "duration": 123.45,
      "text":"full text...",
      "segments":[
         {"id":0,"start":0.0,"end":1.2,"text":"..."},
         ...
      ]
    }
    """
    with audio_path.open("rb") as f:
        resp = client.audio.transcriptions.create(
            file=f,
            model=model,
            response_format="verbose_json",
            temperature=temperature,
            language=language_code,
            timestamp_granularities=['segment'],  # ensure segment timestamps
        )
    if isinstance(resp, str):
        # Shouldn't happen with verbose_json, but guard anyway
        return {"text": resp, "segments": []}
    # Convert SDK object to plain dict if needed
    if hasattr(resp, "to_dict"):
        return resp.to_dict()
    # Some SDKs return pydantic-like; try to coerce
    try:
        return json.loads(json.dumps(resp, default=lambda o: getattr(o, "__dict__", str(o))))
    except Exception:
        # Last resort
        return {"text": getattr(resp, "text", ""), "segments": getattr(resp, "segments", [])}

def assemble_segments_with_offsets(
    per_chunk_results: List[Tuple[float, dict]],
) -> Tuple[str, List[dict]]:
    """
    per_chunk_results: list of (offset_seconds, verbose_json_dict_for_chunk)
    Returns:
      full_text (cleaned),
      segments: list of {"start": float, "end": float, "text": str}
    """
    all_segments = []
    texts = []
    for offset, data in per_chunk_results:
        segs = data.get("segments") or []
        for s in segs:
            start = float(s.get("start", 0.0)) + offset
            end = float(s.get("end", 0.0)) + offset
            text = str(s.get("text", "")).strip()
            if text:
                all_segments.append({"start": start, "end": end, "text": text})
                texts.append(text)
        # fallback if no segments, use whole text
        if segs == [] and data.get("text"):
            texts.append(str(data["text"]).strip())
    full_text = clean_repetitions(" ".join(texts)).strip()
    return full_text, all_segments

def seconds_to_srt_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int((t - int(t)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def write_srt(srt_path: Path, segments: List[dict], speakers: Optional[List[Tuple[float, float, str]]] = None) -> None:
    """
    speakers: optional list of (start, end, speaker) covering the timeline.
    If provided, we assign the dominant-overlap speaker to each segment.
    """
    def segment_speaker(start: float, end: float) -> Optional[str]:
        if not speakers:
            return None
        best_spk = None
        best_overlap = 0.0
        for s0, s1, spk in speakers:
            overlap = max(0.0, min(end, s1) - max(start, s0))
            if overlap > best_overlap:
                best_overlap = overlap
                best_spk = spk
        return best_spk

    lines = []
    for idx, seg in enumerate(segments, start=1):
        start = float(seg["start"])
        end = float(seg["end"])
        spk = segment_speaker(start, end)
        text = seg["text"].strip()
        if spk:
            text = f"{spk}: {text}"
        lines.append(str(idx))
        lines.append(f"{seconds_to_srt_time(start)} --> {seconds_to_srt_time(end)}")
        lines.append(text)
        lines.append("")  # blank line
    srt_path.write_text("\n".join(lines), encoding="utf-8")

# ---------- Optional diarization (pyannote) ----------

def run_diarization_if_requested(
    audio_path: Path,
    enable: bool,
    hf_token: Optional[str],
) -> Optional[List[Tuple[float, float, str]]]:
    """
    Returns list of (start, end, speaker_label) or None if disabled/unavailable.
    """
    if not enable:
        return None
    if not hf_token:
        print("Diarization requested but HUGGINGFACE_TOKEN not set; skipping diarization.")
        return None
    try:
        from pyannote.audio import Pipeline
        os.environ["PYANNOTE_AUDIO_CACHE"] = str(audio_path.parent / ".pyannote_cache")
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=hf_token)
        diar = pipeline(str(audio_path))
        # Renumber speakers as SPK1, SPK2, ...
        mapping = {}
        spk_counter = 1
        results: List[Tuple[float, float, str]] = []
        for turn, _, speaker in diar.itertracks(yield_label=True):
            if speaker not in mapping:
                mapping[speaker] = f"SPK{spk_counter}"
                spk_counter += 1
            results.append((turn.start, turn.end, mapping[speaker]))
        # Merge small adjacent same-speaker regions
        results.sort(key=lambda x: x[0])
        merged: List[Tuple[float, float, str]] = []
        for s, e, spk in results:
            if not merged:
                merged.append((s, e, spk))
            else:
                ps, pe, pspk = merged[-1]
                if spk == pspk and s <= pe + 0.2:
                    merged[-1] = (ps, max(pe, e), spk)
                else:
                    merged.append((s, e, spk))
        return merged
    except Exception as e:
        print(f"Could not run diarization ({e}). Continuing without speakers.")
        return None

# ---------- High-level per-file flow ----------

def transcribe_with_optional_segments(
    client: OpenAI,
    audio_path: Path,
    work_dir: Path,
    base_name: str,
    segment_minutes: int,
    model: str,
    language_code: str,
) -> Tuple[str, List[dict]]:
    """
    Returns (full_text, segments_with_global_times).
    Each segment dict: {"start": float, "end": float, "text": str}
    """
    if segment_minutes and segment_minutes > 0:
        seg_dir = work_dir / f"{base_name}__segments"
        segments = ffmpeg_segment_audio(audio_path, seg_dir, base_name, segment_minutes)
        if not segments:
            data = transcribe_file_verbose_json(client, audio_path, model=model, language_code=language_code)
            # assemble with zero offset
            full_text, segs = assemble_segments_with_offsets([(0.0, data)])
            return clean_repetitions(full_text), segs

        per_chunk: List[Tuple[float, dict]] = []
        total = len(segments)

        # Build offsets from actual durations to minimize drift
        # Offset for part_k = sum(durations of parts < k)
        cum_offset = 0.0
        for i, seg in enumerate(segments, start=1):
            data = transcribe_file_verbose_json(client, seg, model=model, language_code=language_code)
            per_chunk.append((cum_offset, data))
            print(f"[{base_name}] Segment {i}/{total} done")
            dur = ffprobe_duration_seconds(seg)
            if dur <= 0:
                dur = float(segment_minutes * 60)
            cum_offset += dur

        full_text, segs = assemble_segments_with_offsets(per_chunk)
        return clean_repetitions(full_text), segs
    else:
        data = transcribe_file_verbose_json(client, audio_path, model=model, language_code=language_code)
        full_text, segs = assemble_segments_with_offsets([(0.0, data)])
        return clean_repetitions(full_text), segs

def process_video(
    client: OpenAI,
    video_path: Path,
    audio_dir: Path,
    transcripts_dir: Path,
    structured_dir: Path,
    audio_format: str,
    bitrate: str,
    sample_rate: int,
    channels: int,
    segment_minutes: int,
    model: str,
    language_code: str,
    diarize: bool,
    hf_token: Optional[str],
) -> Tuple[Path, Path, Optional[str]]:
    """
    Returns (audio_path, transcript_path, error_message or None)
    """
    try:
        base = sanitize_basename(video_path)
        audio_path = audio_dir / f"{base}.{audio_format.lower()}"
        transcript_path = transcripts_dir / f"{base}.txt"
        srt_path = structured_dir / f"{base}.srt"
        json_path = structured_dir / f"{base}.json"

        # 1) Extract audio (skip if exists)
        if not audio_path.exists():
            ffmpeg_extract_audio(
                video_path,
                audio_path,
                audio_format=audio_format,
                bitrate=bitrate,
                sample_rate=sample_rate,
                channels=channels,
            )

        # 2) Transcribe (+timestamps)
        if not transcript_path.exists() or not srt_path.exists() or not json_path.exists():
            full_text, segs = transcribe_with_optional_segments(
                client=client,
                audio_path=audio_path,
                work_dir=audio_dir,  # place segment temp folders next to audio
                base_name=base,
                segment_minutes=segment_minutes,
                model=model,
                language_code=language_code,
            )

            # Optional diarization on the whole audio, then assign to segments
            speakers_timeline = run_diarization_if_requested(
                audio_path=audio_path,
                enable=diarize,
                hf_token=hf_token,
            )

            # Write plain text
            transcript_path.write_text(full_text, encoding="utf-8")

            # Write JSON (segments + optional speakers)
            json_obj = {
                "file": base,
                "language": language_code,
                "model": model,
                "segments": [
                    {
                        "start": float(s["start"]),
                        "end": float(s["end"]),
                        "text": s["text"],
                    } for s in segs
                ],
                "speakers": speakers_timeline if speakers_timeline else None,
            }
            json_path.write_text(json.dumps(json_obj, ensure_ascii=False, indent=2), encoding="utf-8")

            # Write SRT (speaker labels if available)
            write_srt(srt_path, segs, speakers=speakers_timeline)

            # Generate CSV summary from SRT (only if missing)
            csv_path = srt_path.with_suffix(".csv")
            if not csv_path.exists():
                run_csv_summarizer(srt_path, language_code, model="gpt-4o")

        # 3) Ensure CSV exists even if transcription was skipped
        try:
            csv_path = srt_path.with_suffix(".csv")
            if srt_path.exists() and not csv_path.exists():
                run_csv_summarizer(srt_path, language_code, model="gpt-4o")
        except Exception as e:
            print(f"⚠️ Failed to ensure CSV for {base}: {e}")

        return audio_path, transcript_path, None
    except Exception as e:
        return Path(), Path(), str(e)

# ---------- CLI ----------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert MP4 → audio → transcript (Windows), with timestamps and optional diarization")
    p.add_argument("--input-dir", required=True, help="Folder containing .mp4 files")
    p.add_argument("--recursive", action="store_true", help="Scan subfolders for .mp4")
    p.add_argument("--audio-format", default="mp3", choices=["mp3", "wav", "m4a", "aac", "ogg"], help="Audio format")
    p.add_argument("--bitrate", default="64k", help="Audio bitrate for compressed formats")
    p.add_argument("--sample-rate", type=int, default=16000, help="Audio sample rate Hz")
    p.add_argument("--channels", type=int, default=1, help="Number of audio channels")
    p.add_argument("--segment-min", type=int, default=0, help="Split audio into N-minute chunks before transcription (0 = off)")
    p.add_argument("--model", default="whisper-1", help="OpenAI transcription model (e.g., whisper-1)")
    p.add_argument("--concurrency", type=int, default=2, help="How many videos to process in parallel")
    p.add_argument("--lang", default="pt", help="2-letter language code for transcription (default: pt)")
    p.add_argument("--diarize", action="store_true", help="Enable speaker diarization via pyannote.audio (requires HUGGINGFACE_TOKEN).")
    return p.parse_args()

def main() -> int:
    # Load .env from current working dir AND from script folder for robustness
    load_dotenv()  # current working dir
    script_env = Path(__file__).with_name(".env")
    if script_env.exists():
        load_dotenv(dotenv_path=script_env, override=False)

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or None
    hf_token = os.getenv("HUGGINGFACE_TOKEN")

    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set (see .env).", file=sys.stderr)
        return 2

    ensure_ffmpeg_available()

    args = parse_args()
    root = Path(args.input_dir).expanduser().resolve()
    if not root.exists():
        print(f"ERROR: Input directory not found: {root}", file=sys.stderr)
        return 2

    audio_dir, transcripts_dir, structured_dir = make_subdirs(root)
    videos = list_videos(root, recursive=args.recursive)
    if not videos:
        print("No .mp4 files found.")
        return 0

    # --- SAFEGUARD PROMPT ---
    try:
        limit_str = input(f"Found {len(videos)} videos. How many do you want to process? ")
        limit = int(limit_str)
        if limit < len(videos):
            videos = videos[:limit]
            print(f"Processing first {limit} video(s)...")
        else:
            print("Processing all videos...")
    except ValueError:
        print("Invalid input. Processing all videos...")

    # More resilient client: retries + larger timeout for uploads
    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=5, timeout=120)

    print(f"Found {len(videos)} video(s). Starting…\n")
    results = []

    # Process in parallel per video
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = []
        for vid in videos:
            futures.append(
                pool.submit(
                    process_video,
                    client,
                    vid,
                    audio_dir,
                    transcripts_dir,
                    structured_dir,
                    args.audio_format,
                    args.bitrate,
                    args.sample_rate,
                    args.channels,
                    args.segment_min,
                    args.model,
                    args.lang,
                    args.diarize,
                    hf_token,
                )
            )

        for f in tqdm(as_completed(futures), total=len(futures), desc="Overall"):
            results.append(f.result())

    # Report
    errors = [e for (_, _, e) in results if e]
    completed = [(a, t) for (a, t, e) in results if not e]

    print("\nDone.")
    print(f"Successfully processed: {len(completed)}")
    if errors:
        print(f"Errors: {len(errors)}")
        for i, e in enumerate(errors, start=1):
            print(f"  {i}. {e}")

    return 0 if not errors else 1

if __name__ == "__main__":
    raise SystemExit(main())
