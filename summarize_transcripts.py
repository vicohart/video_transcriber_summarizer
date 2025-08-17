import argparse
import csv
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

from dotenv import load_dotenv
from openai import OpenAI

# ---------- Setup ----------
load_dotenv()
DEFAULT_MODEL = "gpt-4o"


# ---------- SRT parsing ----------
def ts_to_sec(hms: str) -> int:
    """HH:MM:SS -> seconds (int)."""
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def parse_srt(path: Path) -> List[Dict[str, Any]]:
    """
    Parse SRT into entries with global indices and start time (HH:MM:SS and seconds).
      [{"idx": 1, "start": "HH:MM:SS", "start_s": 12, "text": "..."}, ...]
    """
    entries: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        blocks = f.read().strip().split("\n\n")

    idx = 0
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2 or "-->" not in lines[1]:
            continue
        ts_line = lines[1]
        start_ts = ts_line.split("-->")[0].strip()
        start_hhmmss = start_ts.split(",")[0]  # drop milliseconds
        text = " ".join(lines[2:]).strip()
        if text:
            idx += 1
            entries.append({
                "idx": idx,
                "start": start_hhmmss,
                "start_s": ts_to_sec(start_hhmmss),
                "text": text
            })
    return entries


# ---------- Windowing ----------
def window_entries_by_minutes(entries: List[Dict[str, Any]], window_minutes: int) -> List[Tuple[int, int, List[Dict[str, Any]]]]:
    """
    Split the full SRT into non-overlapping windows by time.
    Returns list of (win_start_sec, win_end_sec, entries_in_window).
    """
    if not entries:
        return []

    w = max(1, int(window_minutes)) * 60
    last_sec = entries[-1]["start_s"]
    windows: List[Tuple[int, int, List[Dict[str, Any]]]] = []
    cur = entries[0]["start_s"]

    # Build simple time bins
    while cur <= last_sec:
        win_start = cur
        win_end = cur + w
        chunk = [e for e in entries if win_start <= e["start_s"] < win_end]
        if chunk:
            windows.append((win_start, win_end, chunk))
        cur = win_end
    return windows


def hms(sec: int) -> str:
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


# ---------- JSON extraction ----------
def extract_json_block(s: str) -> str:
    """Pull the first well-formed JSON object/array from a string."""
    start = s.find("{")
    last = s.rfind("}")
    if 0 <= start < last:
        candidate = s[start:last + 1]
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            pass
    start = s.find("[")
    last = s.rfind("]")
    if 0 <= start < last:
        candidate = s[start:last + 1]
        json.loads(candidate)
        return candidate
    return s


# ---------- OpenAI call per window ----------
def summarize_window(client: OpenAI, model: str, out_lang: str,
                     win_idx_min: int, win_idx_max: int,
                     transcript_lines: List[str]) -> List[Dict[str, Any]]:
    """
    Ask the model for sections ONLY for indices in [win_idx_min, win_idx_max].
    Returns list of section dicts (may be empty).
    """
    system_msg = (
        "You are an expert assistant that organizes transcripts into a clean table of contents. "
        "Return ONLY a valid JSON object. No commentary outside JSON."
    )

    transcript_block = "".join(transcript_lines)

    user_instructions = f"""
LANGUAGE: {out_lang}
Write ALL text fields in the language above. Preserve English technical terms if common.

Each line below has a GLOBAL index and start time:
[#{'{'}index{'}'} @ HH:MM:SS] text...

Return ONLY a JSON object with:
{{
  "sections": [
    {{
      "start_index": 123,            // MUST be an integer present in this window (>= {win_idx_min} and <= {win_idx_max})
      "title": "2-5 words, concise",
      "description": "2-5 sentences, clear and specific",
      "keywords": ["multi-word allowed", "search-friendly", "no generic fillers"]
    }}
  ]
}}

STRICT RULES:
- Create sections ONLY for indices in this window (>= {win_idx_min} and <= {win_idx_max}). Do NOT include earlier/later parts.
- Return ONLY JSON (no extra text).
- Titles concise; descriptions 2–5 sentences; keywords specific (avoid generic words like "exemplos", "introdução", "detalhes", "coisas").
- If a topic clearly continues from earlier windows, start the new section at the first index INSIDE this window where the topic advances materially.

Transcript window:
{transcript_block}
"""

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_instructions},
        ],
    )

    raw = resp.choices[0].message.content or ""
    try:
        parsed = json.loads(extract_json_block(raw))
        sections = parsed.get("sections", []) if isinstance(parsed, dict) else []
        if isinstance(sections, list):
            return sections
        return []
    except Exception:
        # If parsing fails for a window, just return no sections for that window.
        return []


# ---------- Merge/dedupe ----------
def merge_sections(all_sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicate by start_index; keep the first occurrence.
    Also drop obvious empties.
    """
    seen_idx = set()
    merged: List[Dict[str, Any]] = []
    for sec in sorted(all_sections, key=lambda s: int(s.get("start_index", 1_000_000))):
        try:
            idx = int(sec.get("start_index"))
        except Exception:
            continue
        if idx in seen_idx:
            continue
        title = str(sec.get("title", "")).strip()
        desc = str(sec.get("description", "")).strip()
        if not title:
            continue
        seen_idx.add(idx)
        # normalize keywords
        kws = sec.get("keywords", [])
        if isinstance(kws, list):
            cleaned = []
            seen_kw = set()
            generic = {"exemplos", "exemplo", "introdução", "detalhes", "conceitos", "diversos", "geral", "api"}
            for kw in kws:
                k = str(kw).strip()
                kl = k.lower()
                if not k or kl in generic or kl in seen_kw:
                    continue
                seen_kw.add(kl)
                cleaned.append(k)
            sec["keywords"] = cleaned
        else:
            sec["keywords"] = []
        merged.append({"start_index": idx, "title": title, "description": desc, "keywords": sec["keywords"]})
    return merged


# ---------- CSV writing ----------
def write_csv(out_path: Path, sections: List[Dict[str, Any]], index_to_time: Dict[int, str]) -> None:
    rows: List[List[str]] = []
    for sec in sections:
        idx = int(sec["start_index"])
        start_hms = index_to_time.get(idx, "00:00:00")
        title = sec["title"]
        desc = sec["description"]
        kw_str = ", ".join(sec["keywords"]) if isinstance(sec["keywords"], list) else ""
        rows.append([start_hms, title, desc, kw_str])

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=";", quotechar='"', quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["Start time", "Section title", "Section description", "Keywords"])
        writer.writerows(rows)


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(
        description="Summarize SRT into semicolon-delimited CSV (full coverage via windowed processing; no truncation)."
    )
    parser.add_argument("srt_path", help="Path to transcript SRT file")
    parser.add_argument("--lang", default="pt", help="Output language (pt, en, es, auto)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    parser.add_argument("--window-min", type=int, default=10, help="Window size in minutes (default: 10)")
    args = parser.parse_args()

    srt_path = Path(args.srt_path).resolve()
    if not srt_path.exists():
        print(f"Error: {srt_path} not found.")
        return 2

    entries = parse_srt(srt_path)
    if not entries:
        print("No entries parsed from SRT.")
        return 2

    # Language
    out_lang = (args.lang or "pt").lower()
    if out_lang == "auto":
        out_lang = "pt"

    # OpenAI client
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set (see .env).")
        return 2
    client = OpenAI(api_key=api_key)

    # Build index->time map
    index_to_time = {e["idx"]: e["start"] for e in entries}

    # Build windows
    windows = window_entries_by_minutes(entries, args.window_min)

    all_sections: List[Dict[str, Any]] = []
    for (win_start, win_end, chunk) in windows:
        if not chunk:
            continue
        # Prepare per-window transcript lines and index bounds
        win_idx_min = chunk[0]["idx"]
        win_idx_max = chunk[-1]["idx"]
        lines = [f"[#{e['idx']} @ {e['start']}] {e['text']}\n" for e in chunk]

        secs = summarize_window(
            client=client,
            model=args.model,
            out_lang=out_lang,
            win_idx_min=win_idx_min,
            win_idx_max=win_idx_max,
            transcript_lines=lines
        )
        # Keep only those with start_index within the window (paranoid guard)
        for s in secs:
            try:
                idx = int(s.get("start_index"))
            except Exception:
                continue
            if win_idx_min <= idx <= win_idx_max:
                all_sections.append(s)

    # Merge/dedupe across windows
    merged = merge_sections(all_sections)
    if not merged:
        print("Model returned no sections.")
        return 1

    out_path = srt_path.with_suffix(".csv")
    write_csv(out_path, merged, index_to_time)

    print(f"✅ CSV saved (semicolon-delimited): {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
