#!/usr/bin/env python3
"""nudge - turns a YouTube video or a code project into short desktop
notifications (facts + quiz questions) that reach you in whatever app you're in.

Stdlib only. Needs: yt-dlp (transcripts), an AI agent CLI (card writing: claude,
codex, opencode, antigravity or your own command),
notify-send (delivery), systemd --user (schedule).
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DATA = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "nudge"
SOURCES = DATA / "sources"
CONFIG = DATA / "config.json"
UNIT_DIR = Path.home() / ".config/systemd/user"
MODEL = os.environ.get("NUDGE_MODEL", "sonnet")
CHUNK_CHARS = 60_000          # transcript/code sent to the model per call
PROJECT_CHARS = 90_000        # total code budget for a project
ACTION_WAIT = 45              # seconds a notification stays clickable
ASSETS = Path(__file__).resolve().parent / "assets"
QUICK = 180                   # seconds to the next card after you engaged with one
AFTER_WATCH = 90              # seconds after you stop the video before a card about it
POLL = 5                      # seconds between media-player checks

CARD_RULES = """Write learning cards as a JSON array. Output ONLY the JSON array, no prose, no code fence.

Each card is an object with these string fields:
  "title":    max 6 words, names the one idea, without giving away the answer to the question
  "body":     the idea in max 2 plain sentences (<= 180 chars)
  "example":  one concrete example, number, analogy or tiny code snippet (<= 140 chars)
  "question": one question that makes the reader recall or apply this idea (<= 140 chars).
              It is asked later, on its own, so it must make sense without the body.
  "answer":   the answer in max 2 sentences (<= 160 chars)
  "options":  for most cards, 4 short answer choices to the question (<= 60 chars each), exactly
              one right, the others plausible to someone who half-remembers, all of
              similar length and style so the right one doesn't stand out. Use [] when the
              question is better answered in the reader's own words (why/how, give an example).
  "correct":  0-based index of the right option, or -1 when options is []
  "ref":      where it comes from: {ref_hint}

Rules:
- One idea per card. No filler, no "in this video", no praise, no hedging.
- Follow the order of the material.
- Skip intros, sponsors, housekeeping. Only things worth remembering.
- Write {n} cards.
"""


# ---------- storage ----------

@contextlib.contextmanager
def locked():
    """Serialise writes between the daemon, its threads and the CLI."""
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def parse_minutes(v):
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|min|h|hr|hour|hours|minutes)?\s*", str(v))
    if not m:
        sys.exit(f"Can't read duration '{v}'. Use e.g. 20min or 1h.")
    return float(m.group(1)) * (60 if (m.group(2) or "m").startswith("h") else 1)


def load_config():
    cfg = {"focus": None, "every": 20, "paused_until": 0, "offered": []}
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text()))
    if isinstance(cfg["every"], str):
        cfg["every"] = parse_minutes(cfg["every"])
    return cfg


def mutate_config(fn):
    with locked():
        cfg = load_config()
        fn(cfg)
        CONFIG.write_text(json.dumps(cfg, indent=2))
        return cfg


def fix(src):
    """Bring cards and sources written by older versions to the current shape."""
    for c in src["cards"]:
        if c.pop("kind", None) == "question" and not c.get("question"):
            c["question"], c["body"] = c.get("body", ""), c.get("answer", "")
        if c.pop("shown", 0) and not c.get("learned"):
            c["learned"] = c.get("last") or time.time()
    if src.get("type") == "playlist":
        src.setdefault("videos", [])
        for v in src["videos"]:
            v.setdefault("watched", [])
            v.setdefault("cards_status", "pending")
    return src


def playlist_video(src, vid):
    """Return the video entry matching vid inside a playlist source, or None."""
    if not vid:
        return None
    return next((v for v in src.get("videos", []) if v.get("id") == vid), None)


def has_watched(src):
    """True when at least some part of the source has been watched (always True for projects)."""
    if src.get("type") == "playlist":
        return any(v.get("watched") for v in src.get("videos", []))
    if src.get("type") == "video":
        return bool(src.get("watched"))
    return True


def load_sources():
    return [fix(json.loads(p.read_text())) for p in sorted(SOURCES.glob("*.json"))]


def save_source(src):
    SOURCES.mkdir(parents=True, exist_ok=True)
    tmp = SOURCES / f".{src['id']}.tmp"
    tmp.write_text(json.dumps(src, indent=2, ensure_ascii=False))
    tmp.replace(SOURCES / f"{src['id']}.json")


def mutate_source(sid, fn):
    with locked():
        p = SOURCES / f"{sid}.json"
        if not p.exists():
            return None
        src = fix(json.loads(p.read_text()))
        fn(src)
        save_source(src)
        return src


def find_source(key):
    srcs = load_sources()
    hits = [s for s in srcs if s["id"] == key] or [
        s for s in srcs if s["id"].startswith(key) or key.lower() in s["title"].lower()]
    if len(hits) != 1:
        sys.exit(f"'{key}' matches {len(hits)} sources. Run: nudge list")
    return hits[0]


# ---------- model ----------

FILE_HINT = ("Read the file {file} and do exactly what it says. "
             "Print only the result it asks for, nothing else.")
# name -> (command, how the prompt gets in). "stdin": piped in. "file": the command
# contains {file}, replaced by the path of a file holding the prompt.
AGENTS = {
    "claude": ["claude", "-p", "--model", MODEL],
    "codex": ["codex", "exec", "--skip-git-repo-check", "-"],
    "opencode": ["opencode", "run"],
    "antigravity": ["agy", "-p", FILE_HINT],
}


def agent_command(cfg):
    """The argv of the agent that writes cards: a custom command, a preset, or the first installed."""
    if cfg.get("agent_cmd"):
        return "custom", shlex.split(cfg["agent_cmd"])
    name = cfg.get("agent")
    if not name:
        name = next((n for n, c in AGENTS.items() if shutil.which(c[0])), None)
    if not name or not shutil.which(AGENTS[name][0]):
        sys.exit("No AI agent found. Install claude, codex, opencode or antigravity, "
                 "or set your own: nudge agent --cmd '<command>'")
    return name, AGENTS[name]


def run_agent(prompt):
    """Send one prompt to the configured agent, return its text answer."""
    name, argv = agent_command(load_config())
    with tempfile.TemporaryDirectory() as cwd:  # neutral cwd: no project instructions leak in
        f = Path(cwd) / "nudge-prompt.md"
        f.write_text(prompt)
        by_file = any("{file}" in x for x in argv)
        argv = [x.replace("{file}", str(f)) for x in argv]
        try:
            r = subprocess.run(argv, input=None if by_file else prompt, capture_output=True,
                               text=True, cwd=cwd, timeout=900,
                               stdin=subprocess.DEVNULL if by_file else None)
        except (OSError, subprocess.TimeoutExpired) as e:
            sys.exit(f"agent '{name}' failed: {e}")
    if r.returncode != 0:
        sys.exit(f"agent '{name}' failed: {(r.stderr.strip() or r.stdout.strip())[-400:]}")
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", r.stdout)


def json_array(text):
    """The JSON array of objects in an agent's answer."""
    m = re.search(r"\[\s*\{", text)
    end = text.rfind("]")
    if not m or end < 0:
        sys.exit(f"agent returned no JSON:\n{text[:500]}")
    try:
        out = json.loads(text[m.start():end + 1])
    except ValueError as e:
        sys.exit(f"agent returned broken JSON ({e})")
    return [x for x in out if isinstance(x, dict)]


def ask_cards(prompt, material):
    """Ask the agent for cards; return the parsed, cleaned JSON array."""
    cards = json_array(run_agent(f"{prompt}\n\n===== MATERIAL =====\n{material}"))
    cards = [c for c in cards if c.get("title") and c.get("body")]
    for c in cards:
        set_choices(c, c)
    return cards


def valid_choices(q):
    """(options, index of the right one) if q carries usable multiple-choice options, else None."""
    opts, k = q.get("options"), q.get("correct")
    if isinstance(k, str):
        k = k.strip().lower()
        k = int(k) if k.isdigit() else "abcde".find(k[:1]) if k else -1
    if not (isinstance(opts, list) and 3 <= len(opts) <= 5 and isinstance(k, int) and 0 <= k < len(opts)):
        return None
    opts = [re.sub(r"^\s*[A-Ea-e1-5][).:]\s+", "", str(o)).strip() for o in opts]
    return (opts, k) if all(opts) and len(set(opts)) == len(opts) else None


def set_choices(card, given):
    """Store options from `given` on the card; [] marks it as a type-your-answer question."""
    ch = valid_choices(given)
    card["options"], card["correct"] = ch if ch else ([], -1)


def chunks(text, size):
    lines, buf, n = text.splitlines(keepends=True), [], 0
    for ln in lines:
        if n + len(ln) > size and buf:
            yield "".join(buf)
            buf, n = [], 0
        buf.append(ln)
        n += len(ln)
    if buf:
        yield "".join(buf)


# ---------- youtube ----------

AUTO_PLAYLISTS = ("RD", "WL", "LL", "LM")


class NoSubtitlesError(Exception):
    pass


def is_real_playlist_id(pid):
    return bool(pid) and len(pid) >= 10 and not pid.startswith(AUTO_PLAYLISTS)


def parse_youtube_url(url):
    """Return (playlist_id_or_None, video_id_or_None) for a YouTube URL."""
    u = urlparse(str(url).strip())
    q = parse_qs(u.query)
    pid = (q.get("list") or [None])[0]
    vid = (q.get("v") or [None])[0]
    host = u.netloc.lower()
    parts = [p for p in u.path.split("/") if p]
    if not vid:
        if "youtu.be" in host and parts:
            vid = parts[0]
        elif len(parts) >= 2 and parts[0] in ("shorts", "live", "embed"):
            vid = parts[1]
    if parts and parts[0] == "playlist":
        if pid and pid not in ("WL", "LL", "LM"):
            return pid, None
        return None, None
    return (pid if is_real_playlist_id(pid) else None), vid


def fmt_ts(sec):
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


def parse_ts(ref):
    m = re.search(r"(?:(\d+):)?(\d{1,2}):(\d{2})", str(ref or ""))
    if not m:
        return None
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def _fetch_transcript(url):
    """Return (video_id, title, duration_sec, transcript with [m:ss] markers)."""
    with tempfile.TemporaryDirectory() as tmp:
        meta = None
        for langs in ("en", "en.*", "hi.*"):
            r = subprocess.run(
                ["yt-dlp", "--no-playlist", "--skip-download", "--no-simulate",
                 "--write-subs", "--write-auto-subs", "--sub-langs", langs,
                 "--sub-format", "json3", "-P", tmp, "-o", "%(id)s",
                 "--print", "%(id)s\t%(duration)s\t%(title)s", url],
                capture_output=True, text=True)
            if r.returncode != 0 and not r.stdout.strip():
                raise RuntimeError(f"yt-dlp failed: {r.stderr.strip()[-400:]}")
            meta = r.stdout.strip().splitlines()[-1].split("\t", 2)
            files = sorted(Path(tmp).glob("*.json3"))
            if files:
                break
        else:
            raise NoSubtitlesError("No subtitles/auto-captions found for this video.")
        events = json.loads(files[0].read_text()).get("events", [])
    vid, dur, title = meta
    out, last_mark, line = [], -999, []
    for ev in events:
        text = "".join(s.get("utf8", "") for s in ev.get("segs", [])).replace("\n", " ").strip()
        if not text:
            continue
        t = ev.get("tStartMs", 0) / 1000
        if t - last_mark >= 30:
            if line:
                out.append(" ".join(line))
            line, last_mark = [f"[{fmt_ts(t)}]"], t
        line.append(text)
    if line:
        out.append(" ".join(line))
    try:
        dur = float(dur)
    except ValueError:
        dur = 0
    return vid, title, dur, "\n".join(out)


def fetch_transcript(url):
    try:
        return _fetch_transcript(url)
    except (NoSubtitlesError, RuntimeError) as e:
        sys.exit(str(e))


def _fetch_playlist(url):
    """Return (playlist_id, playlist_title, list_of_video_dicts) via flat yt-dlp extraction."""
    pid, _ = parse_youtube_url(url)
    pl_url = f"https://www.youtube.com/playlist?list={pid}" if pid else url
    r = subprocess.run(
        ["yt-dlp", "--flat-playlist", "--yes-playlist", "--dump-single-json", pl_url],
        capture_output=True, text=True)
    if r.returncode != 0 and not r.stdout.strip():
        raise RuntimeError(f"yt-dlp failed: {r.stderr.strip()[-400:]}")
    try:
        data = json.loads(r.stdout)
    except ValueError as e:
        raise RuntimeError(f"yt-dlp returned invalid playlist JSON: {e}")
    pid = data.get("id") or pid
    if not pid:
        raise RuntimeError("Could not determine playlist ID.")
    pl_title = (data.get("title") or "").strip() or f"Playlist {pid}"
    skip_titles = {"[deleted video]", "[private video]", "deleted video", "private video"}
    seen, videos = set(), []
    for entry in data.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        vid = entry.get("id")
        vtitle = (entry.get("title") or "").strip()
        if not vid or vid in seen or vtitle.lower() in skip_titles:
            continue
        seen.add(vid)
        try:
            dur = float(entry.get("duration") or 0)
        except (TypeError, ValueError):
            dur = 0.0
        videos.append({
            "id": vid,
            "title": vtitle or vid,
            "url": f"https://www.youtube.com/watch?v={vid}&list={pid}",
            "duration": dur,
            "watched": [],
            "cards_status": "pending",
        })
    if not videos:
        raise RuntimeError("No playable videos found in this playlist.")
    return pid, pl_title, videos


def fetch_playlist(url):
    try:
        return _fetch_playlist(url)
    except RuntimeError as e:
        sys.exit(str(e))


def video_cards_from_transcript(title, dur, transcript, playlist_ctx=None, avoid=(), quiet=False):
    parts = list(chunks(transcript, CHUNK_CHARS))
    per_part = max(6, min(30, round(max(dur, 600) / 150 / len(parts))))  # ~1 card / 2.5 min
    cards = []
    for i, part in enumerate(parts, 1):
        if not quiet:
            print(f"Writing cards {i}/{len(parts)} ({title[:50]})...")
        prompt = CARD_RULES.format(
            n=per_part,
            ref_hint='the nearest [m:ss] timestamp from the transcript, e.g. "12:30"')
        if playlist_ctx:
            pl_title, idx, total = playlist_ctx
            prompt += f'\nThe material below is lecture {idx} of {total} ("{title}") from the playlist "{pl_title}".'
        else:
            prompt += f'\nThe material below is a transcript of the video "{title}".'
        if avoid:
            prompt += "\nThese ideas are already covered in earlier lectures, do not repeat them: " + "; ".join(avoid[-60:])
        cards += ask_cards(prompt, part)
    return cards


def add_video(url):
    print("Fetching transcript...")
    vid, title, dur, transcript = fetch_transcript(url)
    cards = video_cards_from_transcript(title, dur, transcript)
    src = {"id": vid, "type": "video", "title": title,
           "url": f"https://www.youtube.com/watch?v={vid}",
           "duration": dur, "watched": [], "cards": cards, "added": time.time(),
           "_transcript": transcript}
    return src


def generate_playlist_video_cards(pid, vid, quiet=False):
    """Fetch transcript and generate cards for one video inside a playlist source."""
    src = load_source(pid)
    if not src or src.get("type") != "playlist":
        return 0
    found = next(((i, v) for i, v in enumerate(src["videos"], 1) if v["id"] == vid), None)
    if not found:
        return 0
    idx, v = found
    if v.get("cards_status") == "done":
        return 0
    mutate_source(pid, lambda s: (pv := playlist_video(s, vid)) and pv.update(cards_tried=time.time()))
    if not quiet:
        print(f"Fetching transcript for #{idx}: {v['title'][:50]}...")
    try:
        _, _, dur, transcript = _fetch_transcript(f"https://www.youtube.com/watch?v={vid}")
    except NoSubtitlesError as e:
        mutate_source(pid, lambda s: (pv := playlist_video(s, vid)) and pv.update(cards_status="no_subs"))
        if not quiet:
            print(f"Skipping #{idx} ({v['title'][:40]}): {e}")
        return 0
    except (RuntimeError, SystemExit) as e:
        mutate_source(pid, lambda s: (pv := playlist_video(s, vid)) and pv.update(cards_status="failed"))
        print(f"playlist transcript failed ({vid}): {e}", flush=True)
        return 0
    SOURCES.mkdir(parents=True, exist_ok=True)
    transcript_path(vid).write_text(transcript)
    avoid = [c["title"] for c in src["cards"]]
    try:
        new_cards = video_cards_from_transcript(
            v["title"], v.get("duration") or dur, transcript,
            playlist_ctx=(src["title"], idx, len(src["videos"])), avoid=avoid, quiet=quiet)
    except SystemExit as e:
        mutate_source(pid, lambda s: (pv := playlist_video(s, vid)) and pv.update(cards_status="failed"))
        print(f"playlist cards failed ({vid}): {e}", flush=True)
        return 0
    for c in new_cards:
        c["video_id"], c["video_title"], c["video_idx"] = vid, v["title"], idx

    def upd(s):
        pv = playlist_video(s, vid)
        if not pv or pv.get("cards_status") == "done":
            return
        s["cards"] += new_cards
        if dur and not pv.get("duration"):
            pv["duration"] = dur
        pv["cards_status"] = "done"

    mutate_source(pid, upd)
    if quiet and new_cards:
        print(f"playlist: {len(new_cards)} cards for #{idx} {v['title'][:45]}", flush=True)
    return len(new_cards)


def add_playlist(url, current_vid=None, watched=None, pending_map=None):
    pid, url_vid = parse_youtube_url(url)
    current_vid = current_vid or url_vid
    if not pid:
        sys.exit("Not a valid YouTube playlist URL.")
    print("Fetching playlist...")
    pid, pl_title, videos = fetch_playlist(f"https://www.youtube.com/playlist?list={pid}")
    now = time.time()
    old = load_source(pid)
    old_by_id = {v["id"]: v for v in old.get("videos", [])} if old and old.get("type") == "playlist" else {}
    existing_videos = {s["id"]: s for s in load_sources() if s.get("type") == "video"}
    new_idx = {v["id"]: i for i, v in enumerate(videos, 1)}
    cards = [dict(c) for c in old.get("cards", [])] if old and old.get("type") == "playlist" else []
    for c in cards:
        if c.get("video_id") in new_idx:
            c["video_idx"] = new_idx[c["video_id"]]
    absorbed_ids = []

    for idx, v in enumerate(videos, 1):
        ov = old_by_id.get(v["id"])
        if ov:
            v["watched"] = list(ov.get("watched", []))
            v["cards_status"] = ov.get("cards_status", "pending")
            for k in ("last_seen", "last_pos", "cards_tried"):
                if ov.get(k) is not None:
                    v[k] = ov[k]
            if ov.get("duration") and not v.get("duration"):
                v["duration"] = ov["duration"]
        sv = existing_videos.get(v["id"])
        if sv:
            for seg in sv.get("watched", []):
                v["watched"] = merge(v["watched"], seg)
            if sv.get("last_seen", 0) >= v.get("last_seen", 0):
                if sv.get("last_seen"):
                    v["last_seen"] = sv["last_seen"]
                if sv.get("last_pos") is not None:
                    v["last_pos"] = sv["last_pos"]
            if sv.get("duration") and not v.get("duration"):
                v["duration"] = sv["duration"]
            if v.get("cards_status") != "done" and sv.get("cards"):
                for c in sv["cards"]:
                    cc = dict(c)
                    cc["video_id"], cc["video_title"], cc["video_idx"] = v["id"], v["title"], idx
                    cards.append(cc)
                v["cards_status"] = "done"
            absorbed_ids.append(sv["id"])
        if current_vid and v["id"] == current_vid and watched:
            for seg in watched:
                v["watched"] = merge(v["watched"], seg)
            v["last_seen"] = max(v.get("last_seen", 0), now)
        if pending_map is not None:
            for pk in [k for k in list(pending_map) if norm(k) == norm(v["title"])]:
                for seg in pending_map.pop(pk):
                    v["watched"] = merge(v["watched"], seg)
                v["last_seen"] = max(v.get("last_seen", 0), now)

    src = {
        "id": pid,
        "type": "playlist",
        "title": pl_title,
        "url": f"https://www.youtube.com/playlist?list={pid}",
        "videos": videos,
        "cards": cards,
        "added": old.get("added", now) if old else now,
    }
    if old:
        for k in ("tests", "last_card", "last_seen", "last_video", "last_pos", "reminders", "reminded", "dropped"):
            if k in old:
                src[k] = old[k]
    watched_vs = [v for v in videos if v.get("watched")]
    if watched_vs:
        latest = max(watched_vs, key=lambda v: v.get("last_seen", 0))
        if latest.get("last_seen", 0) >= src.get("last_seen", 0):
            src["last_seen"] = latest.get("last_seen", now)
            src["last_video"] = latest["id"]
            if latest.get("last_pos") is not None:
                src["last_pos"] = latest["last_pos"]

    with locked():
        save_source(src)
        for sid in absorbed_ids:
            (SOURCES / f"{sid}.json").unlink(missing_ok=True)
    mutate_config(lambda c: c.update(focus=pid))

    target_v = (
        playlist_video(src, current_vid)
        or next((v for v in videos if v.get("watched") and v.get("cards_status") != "done"), None)
        or (videos[0] if not cards else None)
    )
    if target_v and target_v.get("cards_status") != "done":
        generate_playlist_video_cards(pid, target_v["id"])
        updated = load_source(pid)
        tv = playlist_video(updated, target_v["id"]) if updated else None
        if not current_vid and target_v["id"] == videos[0]["id"] and tv and tv.get("cards_status") == "no_subs" and len(videos) > 1:
            if videos[1].get("cards_status") != "done":
                generate_playlist_video_cards(pid, videos[1]["id"])
    return load_source(pid)


def transcript_path(sid):
    # Kept beside, not inside, the source JSON: the daemon reloads those every few seconds.
    return SOURCES / f"{sid}.transcript.txt"


# ---------- project ----------

SKIP_DIRS = {".git", "node_modules", "dist", "build", "target", ".venv", "venv",
             "__pycache__", ".next", "vendor", ".cache", "out"}
CODE_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".h", ".cpp", ".hpp",
            ".java", ".kt", ".qml", ".sh", ".md", ".toml", ".yaml", ".yml", ".sql", ".rb",
            ".swift", ".lua", ".html", ".css", ".json"}
SECRETS = re.compile(r"\.env|secret|credential|passw|token|\.pem$|\.key$|id_rsa|keystore", re.I)
MANIFESTS = {"package.json", "pyproject.toml", "Cargo.toml", "go.mod", "requirements.txt",
             "CMakeLists.txt", "Makefile", "pom.xml", "build.gradle", "Gemfile", "deno.json"}
LOCKS = {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "Cargo.lock", "uv.lock", "poetry.lock"}


def project_files(root):
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        files = [root / f for f in r.stdout.splitlines()]
    else:
        files = [p for p in root.rglob("*") if p.is_file()]
    keep = []
    for p in files:
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or p.name in LOCKS or SECRETS.search(p.name):
            continue
        if p.suffix.lower() in CODE_EXT and p.is_file() and p.stat().st_size < 200_000:
            keep.append(p)
    return keep


def project_id(root):
    return "p-" + hashlib.sha1(str(root).encode()).hexdigest()[:8]


def add_project(path, n=24, avoid=()):
    root = Path(path).expanduser().resolve()
    files = project_files(root)
    if not files:
        sys.exit("No readable source files found.")
    # README and entry points first, then most recently changed files.
    def rank(p):
        name = p.name.lower()
        first = 0 if name.startswith("readme") else 1 if name.startswith(("main", "index", "app", "cli")) else 2
        return (first, len(p.relative_to(root).parts), -p.stat().st_mtime)
    files.sort(key=rank)
    tree = "\n".join(str(p.relative_to(root)) for p in sorted(files))[:8000]
    body, used = [f"# FILE TREE\n{tree}\n"], 0
    for p in files:
        try:
            text = p.read_text(errors="replace")[:12_000]
        except OSError:
            continue
        if used + len(text) > PROJECT_CHARS:
            continue
        used += len(text)
        body.append(f"\n# FILE: {p.relative_to(root)}\n{text}")
    log = subprocess.run(["git", "-C", str(root), "log", "--oneline", "-25"],
                         capture_output=True, text=True).stdout
    if log:
        body.append(f"\n# RECENT COMMITS\n{log}")
    recent = [str(p.relative_to(root)) for p in sorted(files, key=lambda p: -p.stat().st_mtime)[:8]]
    print(f"Writing cards for {root.name} ({used // 1000}k chars of code)...")
    prompt = CARD_RULES.format(n=n, ref_hint='the file path, e.g. "src/server.py"')
    prompt += (f"\nThe material below is the source of the project \"{root.name}\". The reader is "
               "having an AI coding agent build it and does not know the code well. Teach them their "
               "own project: what each main part does, how data flows between parts, which libraries "
               "and why, key design decisions, and where they'd go to change something. "
               f"Give extra weight to the most recently changed files: {', '.join(recent)}.")
    if avoid:
        prompt += "\nThese ideas are already covered, do not repeat them: " + "; ".join(avoid)
    cards = ask_cards(prompt, "".join(body))
    return {"id": project_id(root), "type": "project", "title": root.name, "path": str(root),
            "cards": cards, "added": time.time(), "generated": time.time()}


# ---------- watch tracking (MPRIS) ----------

def norm(t):
    return re.sub(r"\s+", " ", t or "").strip().lower()


def mpris_players():
    """What every media player (browser tabs included) is playing right now."""
    r = subprocess.run(["busctl", "--user", "list", "--no-legend"], capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        name = line.split()[0] if line.split() else ""
        if not name.startswith("org.mpris.MediaPlayer2."):
            continue
        g = subprocess.run(
            ["busctl", "--user", "--json=short", "get-property", name, "/org/mpris/MediaPlayer2",
             "org.mpris.MediaPlayer2.Player", "Metadata", "PlaybackStatus", "Position"],
            capture_output=True, text=True)
        try:
            md, status, pos = [json.loads(x)["data"] for x in g.stdout.strip().splitlines()]
            out.append({
                "name": name,
                "title": md.get("xesam:title", {}).get("data", ""),
                "artist": " ".join(md.get("xesam:artist", {}).get("data", []) or []),
                "url": md.get("xesam:url", {}).get("data", ""),
                "length": md.get("mpris:length", {}).get("data", 0) / 1e6,
                "playing": status == "Playing",
                "pos": pos / 1e6,
            })
        except (ValueError, KeyError, TypeError):
            continue
    return out


def merge(intervals, new):
    out = []
    for a, b in sorted(intervals + [new]):
        if out and a <= out[-1][1] + 2:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def watched_seconds(src):
    if src.get("type") == "playlist":
        return sum(watched_seconds(v) for v in src.get("videos", []))
    return sum(b - a for a, b in src.get("watched", []))


def covered(src, ts, tail=0):
    """Was the moment ts really played? tail: how much of what follows must be played too."""
    return any(a - 5 <= ts <= b - tail for a, b in src.get("watched", []))


def is_watched(src, card):
    """A card counts only if its timestamp sits inside a stretch you actually played.
    No readable timestamp means we can't tell, so it waits."""
    ts = parse_ts(card.get("ref"))
    if src.get("type") == "playlist":
        v = playlist_video(src, card.get("video_id"))
        return v is not None and ts is not None and covered(v, ts)
    return ts is not None and covered(src, ts)


def match_playing(title, length=0):
    """Return (source, playlist_video_or_None) for a currently playing title."""
    t = norm(title)
    if not t:
        return None, None
    srcs = load_sources()
    pl_hits = []
    for s in srcs:
        if s.get("type") == "playlist":
            for v in s.get("videos", []):
                if norm(v.get("title")) == t:
                    pl_hits.append((s, v))
    if pl_hits:
        if length:
            for s, v in pl_hits:
                if v.get("duration") and abs(v["duration"] - length) <= 5:
                    return s, v
        return pl_hits[0]
    for s in srcs:
        if s.get("type") == "video" and norm(s.get("title")) == t:
            return s, None
    return None, None


def match_source(title, length=0):
    return match_playing(title, length)[0]


def load_source(sid):
    return next((s for s in load_sources() if s["id"] == sid), None)


def track(players, st):
    """Credit only stretches that were really played (seeking ahead earns nothing)."""
    now = time.time()
    for p in players:
        prev = st["prev"].get(p["name"])
        st["prev"][p["name"]] = (p["title"], p["pos"], now, p["playing"])
        src, vid_entry = match_playing(p["title"], p.get("length", 0)) if p["playing"] and p["title"] else (None, None)
        if src:
            st["playing"][src["id"]] = now
        if not (p["playing"] and prev and prev[3] and prev[0] == p["title"] and p["title"]):
            continue
        delta = p["pos"] - prev[1]
        if not 0 < delta <= (now - prev[2]) * 2.5 + 2:  # up to 2.5x speed
            continue
        seg = [prev[1], p["pos"]]
        if src:
            pending_segs = st["pending"].pop(p["title"], [])
            if src.get("type") == "playlist" and vid_entry:
                def upd(s, seg=seg, pending_segs=pending_segs, p=p, vid=vid_entry["id"]):
                    v = playlist_video(s, vid)
                    if not v:
                        return
                    for ps in pending_segs:
                        v["watched"] = merge(v.get("watched", []), ps)
                    v["watched"] = merge(v.get("watched", []), seg)
                    v["last_seen"], v["last_pos"] = now, p["pos"]
                    if p.get("length"):
                        v["duration"] = p["length"]
                    s["last_seen"], s["last_video"], s["last_pos"] = now, v["id"], p["pos"]
                    s["reminders"], s["dropped"] = 0, False  # you came back
                mutate_source(src["id"], upd)
            else:
                def upd(s, seg=seg, pending_segs=pending_segs, p=p):
                    for ps in pending_segs:
                        s["watched"] = merge(s.get("watched", []), ps)
                    s["watched"] = merge(s.get("watched", []), seg)
                    s["last_seen"], s["last_pos"] = now, p["pos"]
                    s["reminders"], s["dropped"] = 0, False  # you came back
                    if p.get("length"):
                        s["duration"] = p["length"]
                mutate_source(src["id"], upd)
        else:
            st["pending"][p["title"]] = merge(st["pending"].get(p["title"], []), seg)


def maybe_playlist_cards(st):
    """Lazily generate cards for playlist videos as soon as the user watches them."""
    if st["working"]:
        return
    now = time.time()
    best = None
    for s in load_sources():
        if s.get("type") != "playlist" or s.get("dropped"):
            continue
        for v in s.get("videos", []):
            if watched_seconds(v) < 15:
                continue
            status = v.get("cards_status", "pending")
            due = status == "pending" or (status == "failed" and now - v.get("cards_tried", 0) >= 3600)
            if due:
                cand = (v.get("last_seen", 0), s["id"], v["id"])
                if best is None or cand[0] > best[0]:
                    best = cand
    if best:
        background(st, generate_playlist_video_cards, best[1], best[2], True)


# ---------- AI agents working on your projects ----------

AGENT_NAMES = {"claude", "codex", "opencode", "agy", "antigravity", "kimi", "gemini", "aider",
               "cursor-agent", "goose", "crush", "amp", "qwen"}
AGENT_OFFER_AFTER = 600       # an agent must work on a project 10 min before nudge offers
REFRESH = 6 * 3600            # new project cards at most every 6h, and only if code changed


def project_root(d):
    d, home, tmp = Path(d), Path.home(), Path(tempfile.gettempdir())
    if d == tmp or tmp in d.parents or str(d).startswith(f"/run/user/"):
        return None  # includes nudge's own agent runs
    for p in [d, *d.parents]:
        if p in (home, Path("/")):
            return None
        if (p / ".git").exists() or any((p / m).exists() for m in MANIFESTS):
            return p
    return None


def running_agents():
    """{project root: agent name} for every agent CLI running in a project folder."""
    found = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            hit = {Path(x.decode(errors="ignore")).name for x in argv[:2] if x} & AGENT_NAMES
            if not hit:
                continue
            root = project_root(os.readlink(proc / "cwd"))
        except OSError:
            continue
        if root:
            found[str(root)] = sorted(hit)[0]
    return found


def watch_agents(st):
    now = time.time()
    for root, name in running_agents().items():
        first, last = st["agents"].get(root, (now, now))
        st["agents"][root] = (now if now - last > 180 else first, now)
        st["agent_name"][root] = name
    return {r for r, (_, last) in st["agents"].items() if now - last < 60}


def changed_since(root, t):
    return any(p.stat().st_mtime > t for p in project_files(Path(root)))


def background(st, fn, *args):
    def run():
        try:
            fn(*args)
        except Exception as e:
            print(f"background error: {e!r}", flush=True)
        finally:
            st["working"] = False
    st["working"] = True
    threading.Thread(target=run, daemon=True).start()


def offer_project(root, agent):
    choice = notify(f"You're building {Path(root).name} with {agent}",
                    "Want me to quiz you on your own code while it works?",
                    {"yes": "Yes, quiz me", "no": "No"}, mood="question")
    if choice == "yes":
        add_quietly(root)


def refresh_project(src):
    try:
        new = add_project(src["path"], n=8, avoid=[c["title"] for c in src["cards"]])["cards"]
    except SystemExit as e:
        print(f"refresh failed: {e}", flush=True)
        new = []

    def upd(s):
        s["cards"] += new
        s["generated"] = time.time()  # set even on failure, so it doesn't retry every poll
    mutate_source(src["id"], upd)
    print(f"refresh: {len(new)} new cards for {src['title']}", flush=True)


def maybe_project(st, cfg, active):
    if st["working"]:
        return
    now = time.time()
    for root in active:
        src = load_source(project_id(Path(root)))
        if src:
            if now - src.get("generated", src["added"]) >= REFRESH and changed_since(root, src.get("generated", src["added"])):
                background(st, refresh_project, src)
                return
        elif root not in cfg["offered"] and now - st["agents"][root][0] >= AGENT_OFFER_AFTER:
            mutate_config(lambda c: c.update(offered=(c["offered"] + [root])[-200:]))
            background(st, offer_project, root, st["agent_name"][root])
            return


# ---------- not being annoying ----------

def hypr(*args):
    r = subprocess.run(["hyprctl", "-i", "0", *args, "-j"], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return None


def busy(players):
    """True when a card would interrupt: fullscreen app, or you're watching one of your videos."""
    if (hypr("activewindow") or {}).get("fullscreen") in (2, 3, True):
        return True
    return any(p["playing"] and match_source(p["title"], p.get("length", 0)) for p in players)


# ---------- Nub, the character ----------

VOICE = {
    "learn": ["Quick one:", "Worth keeping:", "Tiny idea, big payoff:", "Here's a good one:"],
    "quiz": ["Pop quiz!", "Do you remember?", "Quick check!", "Test yourself:"],
    "knew": ["Nailed it!", "Yes! That one's sticking.", "Sharp."],
    "missed": ["No worries, I'll ask again soon.", "That's how memory works. I'll bring it back."],
    "return": ["Hey, you left mid-video!", "Still curious about this one?", "Your video misses you."],
}


def notify(title, body, actions=None, timeout_ms=25_000, mood="fact"):
    """Show a notification from Nub. Returns the clicked action key, or None."""
    cmd = ["notify-send", "-a", "Nub", "-t", str(timeout_ms)]
    icon = ASSETS / f"{mood}.png"
    if icon.exists():
        cmd += ["-i", str(icon)]
    cmd += [title, body]
    for key, label in (actions or {}).items():
        cmd += ["-A", f"{key}={label}"]
    if not actions:
        subprocess.run(cmd)
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=ACTION_WAIT)
        return r.stdout.strip() or None
    except subprocess.TimeoutExpired:
        return None


def open_video(src, ts, card=None, video_url=None):
    url = video_url
    if not url:
        if src.get("type") == "playlist" and card and card.get("video_id"):
            url = f"https://www.youtube.com/watch?v={card['video_id']}&list={src['id']}"
        else:
            url = src["url"]
    if ts is not None and ts > 0:
        url = f"{url}{'&' if '?' in url else '?'}t={int(ts)}s"
    subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------- choosing what to show ----------

QUIZ_GAPS = [600, 86400, 3 * 86400, 7 * 86400, 21 * 86400]  # after each correct answer


def quiz_due(c, now):
    if not (c.get("learned") and c.get("question") and c.get("answer")):
        return False
    gap = QUIZ_GAPS[min(c.get("q_ok", 0), len(QUIZ_GAPS) - 1)]
    return now - max(c["learned"], c.get("q_last", 0)) >= gap


def pick_card(src):
    """(index, mode) with mode learn | quiz, or (None, None) when nothing is due.
    For a video or playlist only the parts you have actually watched count: nothing from ahead."""
    now, cards = time.time(), src["cards"]
    gated = src["type"] in ("video", "playlist")
    pool = [i for i, c in enumerate(cards) if not gated or is_watched(src, c)]
    fresh = [i for i in pool if not cards[i].get("learned")]
    due = [i for i in pool if quiz_due(cards[i], now)]
    if due and (not fresh or random.random() < 0.4):
        return min(due, key=lambda i: cards[i].get("q_last", cards[i]["learned"])), "quiz"
    if fresh:
        return min(fresh, key=lambda i: (cards[i].get("last", 0), cards[i].get("video_idx", 0),
                                         parse_ts(cards[i].get("ref")) or 0, i)), "learn"
    return None, None


def pick_source(cfg, active=()):
    """Among the focus, projects an agent is working on, and videos watched in the last
    2 days: the one that has something due and waited longest."""
    now, out = time.time(), []
    for s in load_sources():
        if not s["cards"] or s.get("dropped"):
            continue
        if (s["id"] == cfg.get("focus") or s.get("path") in active
                or now - s.get("last_seen", 0) < 2 * 86400):
            if pick_card(s)[0] is not None:
                out.append(s)
    return min(out, key=lambda s: s.get("last_card", 0)) if out else None


def card_where(src, card):
    ref = f" · {card['ref']}" if card.get("ref") else ""
    if src.get("type") == "playlist":
        return f"{src['title'][:25]} · #{card.get('video_idx', '?')} {card.get('video_title', '')[:25]}{ref}"
    return f"{src['title'][:40]}{ref}"


def show_card(src, card, mode):
    """Returns ok | knew | missed | revealed | open | snooze | ignored."""
    ts = parse_ts(card.get("ref")) if src["type"] in ("video", "playlist") else None
    where = card_where(src, card)
    watch = {"open": f"Watch at {fmt_ts(ts)}"} if ts is not None else {}
    say = random.choice(VOICE[mode])
    example = f"\n\ne.g. {card['example']}" if card.get("example") else ""
    if mode == "quiz":
        return ask_quiz(src, card, ts, say, where, watch, example)
    title, body = card["title"], f"{say} {card['body']}{example}\n\n{where}"
    choice = notify(title, body, {"ok": "Got it", **watch, "snooze": "Snooze 1h"}, mood="fact")
    if choice == "open":
        open_video(src, ts, card=card)
        return "ok"
    return choice or "ignored"


def self_grade(src, card, ts, where, watch, example):
    """Show the answer and let you say whether you knew it."""
    choice = notify(card["title"], f"{card['answer']}{example}\n\n{where}",
                    {"knew": "I knew it", "missed": "Missed it", **watch}, mood="question")
    if choice == "knew":
        notify(random.choice(VOICE["knew"]), "", timeout_ms=4000, mood="cheer")
    elif choice == "missed":
        notify(random.choice(VOICE["missed"]), "", timeout_ms=4000, mood="fact")
    elif choice == "open":
        open_video(src, ts, card=card)
        return "missed"
    return choice or "revealed"


def result(src, ts, title, body, watch, good, card=None):
    """The verdict on your answer, with a way back into the video."""
    if notify(title, body, {"ok": "OK", **watch}, mood="cheer" if good else "question") == "open":
        open_video(src, ts, card=card)


def ask_quiz(src, card, ts, say, where, watch, example):
    """A quiz card: A-D buttons when the card has options, else a box to type your answer.
    Returns knew | missed | revealed | snooze | ignored."""
    ch = valid_choices(card)
    if ch and random.random() < 0.7:  # the rest of the time: type it yourself
        opts, k = ch
        order = random.sample(range(len(opts)), len(opts))  # new order every time it's asked
        shown, right = [opts[i] for i in order], order.index(k)
        letters = "ABCDE"[:len(shown)]
        lines = "\n".join(f"{l}) {o}" for l, o in zip(letters, shown))
        acts = {l.lower(): l for l in letters}
        choice = notify(say, f"{card['question']}\n\n{lines}\n\n{where}",
                        {**acts, "type": "Type answer", "snooze": "Snooze 1h"}, mood="question")
        if choice in acts:
            ok = choice == letters[right].lower()
            title = random.choice(VOICE["knew"]) if ok else f"Not quite: it's {letters[right]}"
            result(src, ts, title, f"{letters[right]}) {shown[right]}\n{card['answer']}{example}\n\n{where}",
                   watch, ok, card=card)
            return "knew" if ok else "missed"
    else:
        choice = notify(say, f"{card['question']}\n\n{where}",
                        {"type": "Type answer", "reveal": "Show answer", "snooze": "Snooze 1h"}, mood="question")
        if choice == "reveal":
            return self_grade(src, card, ts, where, watch, example)
    if choice != "type":
        return choice or "ignored"
    given = answer_box(card["question"], where)
    if not given:  # skipped, or no window possible
        return self_grade(src, card, ts, where, watch, example)
    notify("Checking your answer...", "", timeout_ms=3000, mood="fact")
    verdict, feedback = grade(card, given)
    if verdict is None:
        return self_grade(src, card, ts, where, watch, example)
    title = {"right": random.choice(VOICE["knew"]), "partly": "Partly right", "wrong": "Not quite"}[verdict]
    result(src, ts, title, f"{feedback}\n\nAnswer: {card['answer']}{example}\n\n{where}",
           watch, verdict == "right", card=card)
    return {"right": "knew", "partly": "revealed", "wrong": "missed"}[verdict]


def answer_box(question, where=""):
    """Ask in a small window. Returns the typed text, '' when skipped, None when no window."""
    try:
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "answer-box", "--", question, where],
                           capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


CHOICE_RULES = """Below are numbered quiz questions with their answers. For each, write multiple-choice options.
Output ONLY a JSON array, one object per question, no prose, no code fence:
  {"n": <the question's number>, "options": [4 short choices, <= 60 chars each], "correct": <0-based index of the right one>}
- Exactly one choice is right and matches the given answer; the others are plausible to someone who half-remembers.
- All choices of similar length and style, so the right one doesn't stand out.
- Use "options": [] when the question is better answered in the reader's own words (why/how, give an example).
  Aim for about two thirds with options.
"""


def add_choices(src):
    """Cards written before options existed get them, all in one agent call (once per source)."""
    todo = [i for i, c in enumerate(src["cards"]) if c.get("question") and "options" not in c]
    if not todo or time.time() - src.get("choices_tried", 0) < 3600:
        return src
    mutate_source(src["id"], lambda s: s.update(choices_tried=time.time()))
    qs = "\n".join(f"{n}. Q: {src['cards'][i]['question']}\n   A: {src['cards'][i].get('answer', '')}"
                   for n, i in enumerate(todo, 1))
    try:
        got = {x.get("n"): x for x in json_array(run_agent(f"{CHOICE_RULES}\n{qs}"))}
    except SystemExit as e:
        print(f"choices failed: {e}", flush=True)
        return src

    def upd(s):
        for n, i in enumerate(todo, 1):
            if n in got:
                set_choices(s["cards"][i], got[n])
    return mutate_source(src["id"], upd) or src


def deliver(src):
    """Pick, show and score one card. Returns the outcome, or 'empty'."""
    idx, mode = pick_card(src)
    if idx is None:
        return "empty"
    if mode == "quiz" and "options" not in src["cards"][idx]:
        src = add_choices(src)
    now = time.time()

    def mark(s):
        s["cards"][idx]["last"] = s["last_card"] = now
    mutate_source(src["id"], mark)
    outcome = show_card(src, src["cards"][idx], mode)

    def score(s):
        c = s["cards"][idx]
        if mode == "learn" and outcome == "ok":
            c["learned"] = now  # ignored cards stay unlearned and come back
        elif mode == "quiz" and outcome in ("knew", "missed", "revealed"):
            c["q_last"] = now
            c["q_ok"] = {"knew": c.get("q_ok", 0) + 1, "missed": 0}.get(outcome, c.get("q_ok", 0))
    mutate_source(src["id"], score)
    if outcome == "snooze":
        mutate_config(lambda c: c.update(paused_until=time.time() + 3600))
    return outcome


# ---------- come back to an unfinished video ----------

RETURN_GAPS = [86400, 3 * 86400, 7 * 86400]  # 1, 3 and 7 days, then never again
RETURN_MIN_GAP = 20 * 3600                   # at most one of these a day, across all videos


def playlist_return_target(src):
    """For a playlist, return ('resume', idx, v, None) or ('next', idx, v, nxt_v) or None."""
    watched_vs = [(i, v) for i, v in enumerate(src.get("videos", []), 1) if v.get("watched")]
    if not watched_vs:
        return None
    last_vid = src.get("last_video")
    cur = next(((i, v) for i, v in watched_vs if v["id"] == last_vid), None)
    if cur is None:
        cur = max(watched_vs, key=lambda iv: iv[1].get("last_seen", 0))
    idx, v = cur
    d = v.get("duration") or 0
    if d and v.get("last_pos", 0) < d * 0.9:
        return "resume", idx, v, None
    nxt_v = next((pv for pv in src["videos"][idx:] if watched_seconds(pv) < 60), None)
    if nxt_v:
        return "next", idx, v, nxt_v
    return None


def return_candidate(cfg):
    now = time.time()
    if now - cfg.get("last_return", 0) < RETURN_MIN_GAP:
        return None
    for s in sorted(load_sources(), key=lambda s: -s.get("last_seen", 0)):
        r = s.get("reminders", 0)
        if s.get("dropped") or not s.get("last_seen") or watched_seconds(s) < 120 or r >= len(RETURN_GAPS):
            continue
        if now - max(s["last_seen"], s.get("reminded", 0)) < RETURN_GAPS[r]:
            continue
        if s["type"] == "video":
            d = s.get("duration") or 0
            if d and s.get("last_pos", 0) < d * 0.9:
                return s
        elif s["type"] == "playlist":
            if playlist_return_target(s) is not None:
                return s
    return None


def remind_return(src):
    if src.get("type") == "playlist":
        target = playlist_return_target(src)
        if not target:
            return "ignored"
        kind, idx, v, nxt_v = target
        if kind == "resume":
            pos, d = v.get("last_pos", 0), v.get("duration") or 0
            nxt = next((c for c in src["cards"]
                        if c.get("video_id") == v["id"] and (parse_ts(c.get("ref")) or 0) > pos + 5), None)
            body = f"{src['title']}\n#{idx}: {v['title']}\nYou stopped at {fmt_ts(pos)} of {fmt_ts(d)}."
            if nxt:
                body += f"\nNext up: {nxt['title']}."
            open_label, open_ts, open_url = f"Continue at {fmt_ts(pos)}", max(0, pos - 5), v["url"]
        else:
            body = f"{src['title']}\nYou finished #{idx}: {v['title']}.\nNext up: #{idx + 1}: {nxt_v['title']}."
            nxt_idx = next((i for i, pv in enumerate(src["videos"], 1) if pv["id"] == nxt_v["id"]), idx + 1)
            if nxt_idx != idx + 1:
                body = f"{src['title']}\nYou finished #{idx}: {v['title']}.\nNext up: #{nxt_idx}: {nxt_v['title']}."
            open_label, open_ts, open_url = f"Start #{nxt_idx}", 0, nxt_v["url"]
    else:
        pos, d = src.get("last_pos", 0), src.get("duration") or 0
        nxt = next((c for c in src["cards"] if (parse_ts(c.get("ref")) or 0) > pos + 5), None)
        body = f"{src['title']}\nYou stopped at {fmt_ts(pos)} of {fmt_ts(d)}."
        if nxt:
            body += f"\nNext up: {nxt['title']}."
        open_label, open_ts, open_url = f"Continue at {fmt_ts(pos)}", max(0, pos - 5), src["url"]

    def upd(s):
        s["reminders"], s["reminded"] = s.get("reminders", 0) + 1, time.time()
    mutate_source(src["id"], upd)
    mutate_config(lambda c: c.update(last_return=time.time()))
    choice = notify(random.choice(VOICE["return"]), body,
                    {"open": open_label, "later": "Not now", "done": "I'm done with it"},
                    mood="wave")
    if choice == "open":
        open_video(src, open_ts, video_url=open_url)
    elif choice == "done":
        mutate_source(src["id"], lambda s: s.update(dropped=True))
    return choice or "ignored"


# ---------- adding ----------

YT = r"https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?\S*v=|playlist\?\S*list=|shorts/|live/)|youtu\.be/)[\w-]{6,}\S*"

BROWSER_HISTORY_PATTERNS = [
    ("chromium", "~/.config/chromium/*/History"),
    ("chromium", "~/.config/google-chrome/*/History"),
    ("chromium", "~/.config/BraveSoftware/Brave-Browser/*/History"),
    ("chromium", "~/.config/vivaldi/*/History"),
    ("chromium", "~/.config/microsoft-edge/*/History"),
    ("chromium", "~/.config/helium/*/History"),
    ("chromium", "~/.var/app/*/config/*/*/History"),
    ("firefox", "~/.mozilla/firefox/*/places.sqlite"),
    ("firefox", "~/.config/mozilla/firefox/*/places.sqlite"),
    ("firefox", "~/.zen/*/places.sqlite"),
    ("firefox", "~/.librewolf/*/places.sqlite"),
    ("firefox", "~/.var/app/org.mozilla.firefox/.mozilla/firefox/*/places.sqlite"),
    ("firefox", "~/.var/app/app.zen_browser.zen/.zen/*/places.sqlite"),
]


def clean_browser_yt_title(t):
    t = re.sub(r"^\(\d+\)\s*", "", t or "")
    t = re.sub(r"\s*-\s*YouTube\s*$", "", t, flags=re.I)
    return norm(t)


def find_browser_youtube_url(vid=None, title=None, max_age=7200):
    """Best-effort lookup of a recently visited YouTube watch URL (with ?list=...) from local browser history."""
    if not vid and not title:
        return None
    now = time.time()
    candidates = []
    for kind, pattern in BROWSER_HISTORY_PATTERNS:
        expanded = Path(pattern).expanduser()
        for p in expanded.parent.parent.glob(f"{expanded.parent.name}/{expanded.name}") if "*" in str(expanded) else [expanded]:
            try:
                if not p.is_file() or p.stat().st_size > 200 * 1024 * 1024:
                    continue
                wal = Path(f"{p}-wal")
                mtime = max(p.stat().st_mtime, wal.stat().st_mtime if wal.exists() else 0)
                if now - mtime <= max_age:
                    candidates.append((mtime, kind, p))
            except OSError:
                continue
    candidates.sort(key=lambda x: -x[0])
    target_title = norm(title) if title else ""
    for _, kind, db_path in candidates:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dst = Path(tmp) / db_path.name
                shutil.copy2(db_path, dst)
                for suf in ("-wal", "-shm"):
                    side = Path(f"{db_path}{suf}")
                    if side.exists():
                        shutil.copy2(side, Path(f"{dst}{suf}"))
                if kind == "chromium":
                    cutoff = int((now + 11644473600 - max_age) * 1_000_000)
                    sql = ("SELECT url, title FROM urls WHERE last_visit_time >= ? "
                           "AND (url LIKE '%youtube.com/watch%' OR url LIKE '%youtu.be/%') "
                           "ORDER BY last_visit_time DESC LIMIT 40")
                else:
                    cutoff = int((now - max_age) * 1_000_000)
                    sql = ("SELECT url, title FROM moz_places WHERE last_visit_date >= ? "
                           "AND (url LIKE '%youtube.com/watch%' OR url LIKE '%youtu.be/%') "
                           "ORDER BY last_visit_date DESC LIMIT 40")
                with contextlib.closing(sqlite3.connect(f"file:{dst}?mode=ro", uri=True)) as conn:
                    rows = conn.execute(sql, (cutoff,)).fetchall()
            for row_url, row_title in rows:
                if vid and parse_youtube_url(row_url)[1] == vid:
                    return row_url
                if target_title and clean_browser_yt_title(row_title) == target_title:
                    return row_url
        except Exception:
            continue
    return None


def add_target(target, watched=None, allow_playlist=True, pending_map=None):
    if re.match(r"https?://", target):
        pid, vid = parse_youtube_url(target)
        if allow_playlist and pid:
            return add_playlist(target, current_vid=vid, watched=watched, pending_map=pending_map)
        src = add_video(target)
    elif Path(target).expanduser().is_dir():
        src = add_project(target)
    else:
        sys.exit("Give a YouTube URL or a project directory.")
    if not src["cards"]:
        sys.exit("The agent produced no usable cards.")
    transcript = src.pop("_transcript", None)
    if transcript:
        SOURCES.mkdir(parents=True, exist_ok=True)
        transcript_path(src["id"]).write_text(transcript)
    old = load_source(src["id"]) or {}
    if src["type"] == "video":
        src["watched"] = watched or old.get("watched", [])
        for k in ("last_seen", "last_pos", "duration"):
            if old.get(k):
                src[k] = old[k]
    with locked():
        save_source(src)
    mutate_config(lambda c: c.update(focus=src["id"]))
    return src


def add_quietly(target, watched=None, allow_playlist=True, pending_map=None):
    """Add from a background context; report through notifications instead of the terminal."""
    is_pl = allow_playlist and str(target).startswith("http") and parse_youtube_url(target)[0]
    what = "the playlist" if is_pl else "the video" if str(target).startswith("http") else "your code"
    notify(f"Reading {what}...", "Cards will be ready in about a minute.", timeout_ms=6000, mood="fact")
    try:
        src = add_target(target, watched, allow_playlist=allow_playlist, pending_map=pending_map)
    except SystemExit as e:
        notify("Couldn't add that", str(e)[:200], mood="question")
        return
    if src["type"] == "playlist":
        notify("Ready!", f"{len(src['videos'])} videos in {src['title']}\n{len(src['cards'])} cards ready — more as you watch.",
               timeout_ms=8000, mood="cheer")
    else:
        notify("Ready!", f"{len(src['cards'])} cards from\n{src['title']}", timeout_ms=8000, mood="cheer")


def resolve_youtube(title, artist, length):
    """The browser tells us title and length but not the link, so look the link up."""
    r = subprocess.run(
        ["yt-dlp", f"ytsearch8:{title} {artist}", "--flat-playlist",
         "--print", "%(id)s\t%(duration)s\t%(title)s"], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        vid, dur, t = (line.split("\t", 2) + ["", ""])[:3]
        try:
            close = abs(float(dur) - length) <= 3
        except ValueError:
            close = False
        if close and norm(t) == norm(title):
            return f"https://www.youtube.com/watch?v={vid}"
    return None


SKIP_CATEGORIES = {"Music", "Gaming", "Comedy", "Sports"}
LEARN_CATEGORIES = {"Education"}


def video_info(url):
    r = subprocess.run(["yt-dlp", "--no-playlist", "--skip-download",
                        "--print", "%(categories.0)s\t%(description).700s", url],
                       capture_output=True, text=True)
    cat, _, desc = r.stdout.strip().partition("\t")
    return cat, desc.replace("\n", " ")


def is_educational(p, url):
    """Step 1: YouTube's category. Step 2, only when that is inconclusive: ask the agent."""
    cat, desc = video_info(url) if url else ("", "")
    if cat in SKIP_CATEGORIES:
        return False, f"category {cat}"
    if cat in LEARN_CATEGORIES:
        return True, f"category {cat}"
    try:
        ans = run_agent(
            "Decide if a YouTube video is something a person watches to LEARN (lecture, tutorial, "
            "course, explainer, technical talk, documentary, how-to) as opposed to entertainment "
            "(music, vlog, gaming, comedy, sports, reaction, trailer, gossip).\n"
            f"Title: {p['title']}\nChannel: {p['artist']}\nYouTube category: {cat or 'unknown'}\n"
            f"Description: {desc or 'unknown'}\n\nAnswer with one word: LEARN or FUN.")
    except SystemExit:
        return True, "agent unavailable, asking anyway"
    words = re.findall(r"\b(LEARN|FUN)\b", ans.upper())
    return (not words or words[-1] == "LEARN"), f"agent said {words[-1] if words else '?'} (category {cat or '?'})"


def offer(p, st):
    mpris_url = p.get("url") or ""
    if not ("youtube.com" in mpris_url or "youtu.be" in mpris_url):
        mpris_url = ""
    browser_url = "" if mpris_url else (find_browser_youtube_url(title=p["title"]) or "")
    best_url = mpris_url or browser_url
    if not best_url:
        resolved = resolve_youtube(p["title"], p["artist"], p["length"])
        if resolved:
            _, rvid = parse_youtube_url(resolved)
            best_url = find_browser_youtube_url(vid=rvid) or resolved
    pid, vid = parse_youtube_url(best_url) if best_url else (None, None)
    video_url = f"https://www.youtube.com/watch?v={vid}" if vid else best_url

    if pid:
        existing_pl = load_source(pid)
        if existing_pl:
            if vid and not playlist_video(existing_pl, vid):
                try:
                    add_playlist(best_url, current_vid=vid, pending_map=st["pending"])
                except SystemExit:
                    pass
            return
        if f"playlist:{pid}" in load_config()["offered"]:
            return

    learn, why = is_educational(p, video_url)
    print(f"offer check: {p['title'][:60]!r} -> {'offer' if learn else 'skip'} ({why})", flush=True)
    if not learn:
        return

    if pid:
        try:
            pid, pl_title, pl_videos = _fetch_playlist(f"https://www.youtube.com/playlist?list={pid}")
        except RuntimeError:
            pid = None
        else:
            choice = notify(
                "Want me to quiz you on this playlist?",
                f"{pl_title} ({len(pl_videos)} videos)\nWatching: {p['title']}\n\n"
                "Facts and quizzes from everything you watch across it.",
                {"playlist": "Whole playlist", "video": "Just this video", "no": "No"},
                mood="question",
            )
            if choice == "playlist":
                target_url = f"https://www.youtube.com/watch?v={vid}&list={pid}" if vid else f"https://www.youtube.com/playlist?list={pid}"
                add_quietly(target_url, pending_map=st["pending"])
            elif choice == "video":
                if not video_url:
                    notify("Couldn't find the link", "Copy the video link, then press Super + Alt + N.", mood="question")
                    return
                add_quietly(video_url, watched=st["pending"].pop(p["title"], None), allow_playlist=False)
            elif choice == "no":
                mutate_config(lambda c: c.update(offered=(c["offered"] + [f"playlist:{pid}"])[-200:]))
            return

    choice = notify("Want me to quiz you on this?", f"{p['title']}\n\nShort facts and questions as you go.",
                    {"yes": "Yes, nudge me", "no": "No"}, mood="question")
    if choice != "yes":
        return
    if not video_url:
        notify("Couldn't find the link", "Copy the video link, then press Super + Alt + N.", mood="question")
        return
    add_quietly(video_url, st["pending"].pop(p["title"], None), allow_playlist=False)


def maybe_offer(players, st, cfg):
    """After 2 minutes of a long YouTube video you haven't added, ask once."""
    for p in players:
        t = p["title"]
        if not (p["playing"] and t and p["length"] >= 300) or t in cfg["offered"]:
            continue
        if sum(b - a for a, b in st["pending"].get(t, [])) < 120 or match_source(t, p.get("length", 0)):
            continue
        if not any(norm(t) in norm(c.get("title")) and "youtube" in norm(c.get("title"))
                   for c in hypr("clients") or []):
            continue
        mutate_config(lambda c: c.update(offered=(c["offered"] + [t])[-200:]))
        threading.Thread(target=offer, args=(p, st), daemon=True).start()


# ---------- test mode ----------

TEST_RULES = """Write quiz questions as a JSON array. Output ONLY the JSON array, no prose, no code fence.

Each question is one of these two kinds of object:
  {{"type": "mcq", "question": "...", "options": ["...", "...", "...", "..."], "correct": 0,
    "explain": "why that option is right, max 1 sentence (<= 160 chars)", "ref": "..."}}
  {{"type": "open", "question": "...", "answer": "the model answer, max 2 sentences (<= 200 chars)", "ref": "..."}}

  "correct": the 0-based index of the one right option.
  "ref":     where in the material it comes from: {ref_hint}

Rules:
- Ask ONLY about what is in the material below. It is everything the reader has seen so far;
  never ask about anything that is not in it, even if you know what comes later.
- Test understanding and application, not trivia like exact wording, names of variables or timestamps.
- mcq: exactly 4 short options, one clearly right, the wrong ones plausible, all of similar length and style
  so the right one doesn't stand out.
- open: something a person can answer in one or two typed sentences.
- About two thirds mcq, one third open, mixed order. Each question must make sense on its own.
- Cover different parts of the material, not just the start.
- Write {n} questions.
"""
TEST_BATCH = 8
STOP_WORDS = re.compile(r"\s*(stop|enough|that'?s enough|quit|exit|q|end|done)\s*[.!]*\s*", re.I)


class Style:
    on = sys.stdout.isatty()
    bold, dim, green, red, yellow, end = (
        ("\x1b[1m", "\x1b[2m", "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[0m") if on else ("",) * 6)


def test_source(key):
    """The named source, else the video/playlist you watched most recently, else the focus."""
    if key:
        return find_source(key)
    srcs = [s for s in load_sources() if has_watched(s) and (s["cards"] or s["type"] == "playlist")]
    if not srcs:
        sys.exit("Nothing to test you on yet. Add a video or playlist and watch some of it: nudge add <url>")
    seen = [s for s in srcs if s.get("last_seen")]
    if seen:
        return max(seen, key=lambda s: s["last_seen"])
    focus = load_config().get("focus")
    return next((s for s in srcs if s["id"] == focus), srcs[-1])


def watched_material(src):
    """(transcript lines or playlist lecture segments you played, notes from reached cards). Never anything ahead."""
    if src["type"] == "playlist":
        cards = [c for c in src["cards"] if is_watched(src, c)]
        segments, fetched_any = [], False
        for idx, v in enumerate(src.get("videos", []), 1):
            if not v.get("watched"):
                continue
            p = transcript_path(v["id"])
            if not p.exists():
                if not fetched_any:
                    print(f"{Style.dim}Fetching missing transcripts (only the first time)...{Style.end}", flush=True)
                    fetched_any = True
                try:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(_fetch_transcript(f"https://www.youtube.com/watch?v={v['id']}")[3])
                except (NoSubtitlesError, RuntimeError, SystemExit) as e:
                    print(f"{Style.dim}No transcript for #{idx} ({e}); using cards only.{Style.end}")
            if p.exists():
                v_lines = [ln for ln in p.read_text().splitlines()
                           if (ts := parse_ts(ln[:12])) is not None and covered(v, ts, tail=15)]
                if v_lines:
                    segments.append((idx, v["title"], v_lines))
        notes = "\n".join(
            f"- [#{c.get('video_idx', '?')} {c.get('video_title', '')[:35]} · {c.get('ref', '')}] "
            f"{c['title']}: {c['body']} {c.get('example', '')}".rstrip()
            for c in cards
        )
        return segments, notes
    if src["type"] != "video":
        cards, lines = src["cards"], []
    else:
        cards, lines = [c for c in src["cards"] if is_watched(src, c)], []
        p = transcript_path(src["id"])
        if not p.exists() and src.get("watched"):
            print(f"{Style.dim}Fetching the transcript (only the first time)...{Style.end}", flush=True)
            try:
                p.write_text(fetch_transcript(src["url"])[3])
            except SystemExit as e:
                print(f"{Style.dim}No transcript ({e}); using the cards only.{Style.end}")
        if p.exists():
            # Each line is a ~30s block starting at its [m:ss] mark: keep it only if you
            # played at least half of it.
            lines = [ln for ln in p.read_text().splitlines()
                     if (ts := parse_ts(ln[:12])) is not None and covered(src, ts, tail=15)]
    notes = "\n".join(f"- [{c.get('ref', '')}] {c['title']}: {c['body']} {c.get('example', '')}".rstrip()
                      for c in cards)
    return lines, notes


def playlist_transcript_sample(segments, budget=CHUNK_CHARS):
    """Combine watched lecture transcripts, sampling across multiple lectures if total exceeds budget."""
    if not segments:
        return ""
    blocks = [f"## Lecture #{idx}: {title}\n" + "\n".join(v_lines) for idx, title, v_lines in segments]
    if sum(len(b) + 2 for b in blocks) <= budget:
        return "\n\n".join(blocks)
    per_lec = max(4000, budget // max(2, min(len(segments), 4)))
    sliced = []
    for idx, title, v_lines in segments:
        lec_chunks = list(chunks("\n".join(v_lines), per_lec))
        random.shuffle(lec_chunks)
        sliced.append((idx, title, lec_chunks))
    random.shuffle(sliced)
    out, used = [], 0
    while sliced and used < budget:
        nxt = []
        for idx, title, lec_chunks in sliced:
            if not lec_chunks or used >= budget:
                continue
            piece = f"## Lecture #{idx}: {title} (excerpt)\n{lec_chunks.pop(0)}"
            if used + len(piece) <= budget or not out:
                out.append(piece)
                used += len(piece) + 2
            if lec_chunks:
                nxt.append((idx, title, lec_chunks))
        sliced = nxt
    return "\n\n".join(out)


def playlist_ref_allowed(src, ref):
    """Verify that a generated question ref only cites watched lectures and watched timestamps."""
    nums = [int(x) for x in re.findall(r"#(\d+)", str(ref or ""))]
    ts = parse_ts(ref)
    videos = src.get("videos", [])
    if nums:
        for n in nums:
            if n < 1 or n > len(videos) or not videos[n - 1].get("watched"):
                return False
        if len(nums) == 1 and ts is not None:
            if not covered(videos[nums[0] - 1], ts):
                return False
        return True
    if ts is not None:
        return any(covered(v, ts) for v in videos if v.get("watched"))
    return True


def make_questions(src, lines, notes, avoid, n=TEST_BATCH):
    kind = src["type"]
    material = f"# KEY POINTS\n{notes}\n" if notes else ""
    if kind == "playlist":
        sample = playlist_transcript_sample(lines, CHUNK_CHARS)
        if sample:
            material += f"\n# TRANSCRIPT OF WATCHED LECTURES SO FAR\n{sample}"
        prompt = TEST_RULES.format(
            n=n,
            ref_hint='lecture number and nearest [m:ss] timestamp, e.g. "#2 12:30" (or "#1 & #3" when connecting multiple lectures)',
        )
        prompt += (f'\nThe material is from the playlist "{src["title"]}". '
                   "Draw questions from across all the watched lectures shown below, "
                   "including questions that connect or compare concepts across lectures when natural.")
    else:
        video = kind == "video"
        parts = list(chunks("\n".join(lines), CHUNK_CHARS))
        if parts:  # a long watched stretch: a different slice each batch
            material += f"\n# TRANSCRIPT OF THE PART WATCHED SO FAR\n{random.choice(parts)}"
        prompt = TEST_RULES.format(
            n=n, ref_hint='the nearest [m:ss] timestamp, e.g. "12:30"' if video else 'the file path')
        prompt += f"\nThe material is from {'the video' if video else 'the code project'} \"{src['title']}\"."
    if avoid:
        prompt += ("\nAlready asked; do not repeat these or ask the same thing in other words:\n"
                   + "\n".join(f"- {q}" for q in avoid[-80:]))
    out = []
    for q in json_array(run_agent(f"{prompt}\n\n===== MATERIAL =====\n{material}")):
        q["question"] = str(q.get("question") or "").strip()
        if not q["question"]:
            continue
        if kind == "playlist":
            if not playlist_ref_allowed(src, q.get("ref")):
                continue
        elif kind == "video":
            ts = parse_ts(q.get("ref"))
            if ts is not None and not covered(src, ts):
                continue  # the agent wandered past where you are
        if q.get("type") == "mcq":
            ch = valid_choices(q)
            if not ch:
                continue
            opts, k = ch
            right = opts[k]
            random.shuffle(opts)  # agents like to put the right answer first
            q["options"], q["correct"] = opts, opts.index(right)
        elif q.get("type") == "open" and q.get("answer"):
            pass
        else:
            continue
        out.append(q)
    return out


class Feed:
    """Questions in batches; the next batch gets written while you answer this one."""

    def __init__(self, make):
        self.make, self.queue, self.asked = make, [], []
        self.thread, self.fails, self.error = None, 0, ""

    def _fill(self):
        try:
            new = self.make(self.asked + [q["question"] for q in self.queue])
        except SystemExit as e:
            new, self.error = [], str(e)
        except Exception as e:
            new, self.error = [], repr(e)
        known = {norm(q) for q in self.asked} | {norm(q["question"]) for q in self.queue}
        new = [q for q in new if norm(q["question"]) not in known]
        self.queue += new
        self.fails = 0 if new else self.fails + 1

    def prefetch(self):
        if not (self.thread and self.thread.is_alive()):
            self.thread = threading.Thread(target=self._fill, daemon=True)
            self.thread.start()

    def next(self):
        if len(self.queue) <= 2:
            self.prefetch()
        while not self.queue:
            if self.fails >= 2:
                return None
            print(f"{Style.dim}Writing questions from what you've watched...{Style.end}", flush=True)
            self.thread.join()
            if not self.queue:
                self.prefetch()
        q = self.queue.pop(0)
        self.asked.append(q["question"])
        return q


def grade(q, given):
    """('right' | 'partly' | 'wrong', feedback), or (None, '') if the agent can't say."""
    try:
        text = run_agent(
            "Grade a learner's answer to a quiz question. Judge the substance only: ignore wording, "
            "spelling, grammar and length. Different words for the same idea are right.\n"
            f"Question: {q['question']}\nReference answer: {q['answer']}\nLearner's answer: {given}\n\n"
            'Reply with only this JSON: {"verdict": "right" or "partly" or "wrong", '
            '"feedback": "one short sentence to the learner about what they got or missed"}')
        d = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        if d.get("verdict") in ("right", "partly", "wrong"):
            return d["verdict"], str(d.get("feedback", ""))
    except (SystemExit, AttributeError, ValueError, TypeError):
        pass
    return None, ""


def ask(prompt=" > "):
    """One line of input; None means you want to stop."""
    try:
        text = input(prompt)
    except EOFError:
        print()
        return None
    return None if STOP_WORDS.fullmatch(text) else text.strip()


def run_test(src):
    S = Style
    lines, notes = watched_material(src)
    if not lines and not notes:
        sys.exit(f"You haven't watched enough of \"{src['title']}\" yet. Watch some, then try again.")
    print(f"\n{S.bold}Test mode: {src['title']}{S.end}")
    if src["type"] == "video":
        upto = max(b for _, b in src["watched"])
        print(f"Only about what you've watched: {fmt_ts(watched_seconds(src))} of it, up to {fmt_ts(upto)}.")
    elif src["type"] == "playlist":
        watched_vids = sum(1 for v in src.get("videos", []) if v.get("watched"))
        print(f"Only about what you've watched: {watched_vids} of {len(src['videos'])} lectures ({fmt_ts(watched_seconds(src))} total).")
    print(f"{S.dim}Choices: type the letter. Open questions: type your answer. "
          f"'skip' to pass, 'stop' or 'enough' to finish.{S.end}")
    feed = Feed(lambda avoid: make_questions(src, lines, notes, avoid))
    score = {"right": 0, "partly": 0, "wrong": 0, "skipped": 0}
    n = 0
    while True:
        q = feed.next()
        if q is None:
            print(f"\n{S.yellow}Couldn't write more questions.{S.end} {feed.error[:300]}")
            break
        n += 1
        ref = f" · {q['ref']}" if q.get("ref") else ""
        kind = "pick one" if q["type"] == "mcq" else "your own words"
        print(f"\n{S.bold}Q{n}{S.end} {S.dim}({kind}{ref}){S.end}\n{q['question']}")
        if q["type"] == "mcq":
            letters = "abcde"[:len(q["options"])]
            for l, o in zip(letters, q["options"]):
                print(f"   {l}) {o}")
            right = letters[q["correct"]]
            while True:
                given = ask()
                if given is None or given.lower() in ("skip", "") or given.lower()[:1] in letters and len(given) <= 2:
                    break
                if given.isdigit() and 1 <= int(given) <= len(letters):
                    given = letters[int(given) - 1]
                    break
                print(f"{S.dim}Type a letter {letters[0]}-{letters[-1]}, 'skip', or 'stop'.{S.end}")
            if given is None:
                break
            explain = f" {q['explain']}" if q.get("explain") else ""
            if given.lower() in ("skip", ""):
                score["skipped"] += 1
                print(f"{S.yellow}Skipped.{S.end} Answer: {right}) {q['options'][q['correct']]}.{explain}")
            elif given.lower()[:1] == right:
                score["right"] += 1
                print(f"{S.green}✓ Right.{S.end}{explain}")
            else:
                score["wrong"] += 1
                print(f"{S.red}✗ Not quite.{S.end} It's {right}) {q['options'][q['correct']]}.{explain}")
        else:
            given = ask()
            if given is None:
                break
            if given.lower() in ("skip", ""):
                score["skipped"] += 1
                print(f"{S.yellow}Skipped.{S.end} Answer: {q['answer']}")
                continue
            print(f"{S.dim}Checking...{S.end}", flush=True)
            verdict, feedback = grade(q, given)
            if verdict is None:  # agent unavailable: you judge
                print(f"Model answer: {q['answer']}")
                yn = ask("Did you get it? [y/n] ")
                if yn is None:
                    break
                verdict = "right" if yn.lower().startswith("y") else "wrong"
            score[verdict] += 1
            mark = {"right": f"{S.green}✓ Right.", "partly": f"{S.yellow}~ Partly.",
                    "wrong": f"{S.red}✗ Not quite."}[verdict]
            print(f"{mark}{S.end} {feedback}".rstrip())
            if verdict != "right":
                print(f"{S.dim}Model answer:{S.end} {q['answer']}")
    answered = score["right"] + score["partly"] + score["wrong"]
    print(f"\n{S.bold}Done.{S.end} {answered} answered: {score['right']} right, {score['partly']} partly, "
          f"{score['wrong']} wrong, {score['skipped']} skipped.")
    if answered:
        pct = (score["right"] + score["partly"] / 2) / answered
        print(f"Score: {pct:.0%}")

        def rec(s):
            s["tests"] = (s.get("tests", []) + [{"at": time.time(), **score}])[-50:]
        mutate_source(src["id"], rec)


def cmd_answer_box(a):
    """The window behind 'Type answer'. Prints what you typed; exit 3 when GTK is missing."""
    try:
        import gi
        gi.require_version("Gtk", "4.0")
        gi.require_version("Gdk", "4.0")
        from gi.repository import Gdk, Gio, Gtk
    except (ImportError, ValueError):
        sys.exit(3)
    typed = {"text": ""}
    # "TUI.float" is a class Omarchy's window rules already float and centre.
    app = Gtk.Application(application_id="TUI.float", flags=Gio.ApplicationFlags.NON_UNIQUE)

    def activate(app):
        win = Gtk.ApplicationWindow(application=app, title="Nub: your answer")
        win.set_default_size(560, 280)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12,
                      margin_top=24, margin_bottom=20, margin_start=24, margin_end=24)
        head = Gtk.Label(label="Pop quiz! Answer in your own words", xalign=0)
        head.add_css_class("dim-label")
        q = Gtk.Label(label=a.question, wrap=True, xalign=0, selectable=False)
        q.add_css_class("title-3")
        view = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR, top_margin=8, bottom_margin=8,
                            left_margin=8, right_margin=8)
        scroll = Gtk.ScrolledWindow(child=view, vexpand=True, min_content_height=90)
        scroll.add_css_class("frame")
        hint = Gtk.Label(label=(f"{a.where} · " if a.where else "")
                         + "Enter to check · Shift+Enter for a new line · Esc to skip", xalign=0, wrap=True)
        hint.add_css_class("dim-label")
        skip, check = Gtk.Button(label="Skip"), Gtk.Button(label="Check")
        check.add_css_class("suggested-action")
        row = Gtk.Box(spacing=8, halign=Gtk.Align.END)
        row.append(skip)
        row.append(check)
        for w in (head, q, scroll, hint, row):
            box.append(w)
        win.set_child(box)

        def submit(*_):
            buf = view.get_buffer()
            typed["text"] = buf.get_text(buf.get_start_iter(), buf.get_end_iter(), False)
            win.close()

        def key(_ctl, keyval, _code, state):
            if keyval == Gdk.KEY_Escape:
                win.close()
                return True
            if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and not state & Gdk.ModifierType.SHIFT_MASK:
                submit()
                return True
            return False
        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", key)
        win.add_controller(keys)
        keys.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        check.connect("clicked", submit)
        skip.connect("clicked", lambda *_: win.close())
        win.present()
        view.grab_focus()

    app.connect("activate", activate)
    app.run([])
    print(" ".join(typed["text"].split()))


def cmd_testme(a):
    if not sys.stdin.isatty():  # started from a keybinding: open a terminal for it
        term = shutil.which("xdg-terminal-exec") or os.environ.get("TERMINAL")
        if not term:
            notify("Can't start a test", "No terminal found to run it in.", mood="question")
            return
        os.environ["NUDGE_HOLD"] = "1"
        argv = [term, sys.executable, str(Path(__file__).resolve()), "testme", *([a.source] if a.source else [])]
        os.execvp(argv[0], argv)
    src = test_source(a.source)

    def hangup(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, hangup)
    signal.signal(signal.SIGTERM, hangup)
    # No notification cards while you're in a test; put the old pause back afterwards.
    before = load_config()["paused_until"]
    mutate_config(lambda c: c.update(paused_until=max(c["paused_until"], time.time() + 4 * 3600)))
    try:
        run_test(src)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        mutate_config(lambda c: c.update(paused_until=before if before > time.time() else 0))
    if os.environ.pop("NUDGE_HOLD", None):
        with contextlib.suppress(EOFError, KeyboardInterrupt):
            input("\nPress Enter to close.")


# ---------- daemon ----------

ENGAGED = {"ok", "knew", "missed", "revealed"}


def cmd_run(a):
    st = {"prev": {}, "pending": {}, "playing": {}, "after_done": {}, "agents": {}, "agent_name": {},
          "ignored": 0, "showing": False, "working": False, "last_shown": 0,
          "next_at": time.time() + load_config()["every"] * 60}

    def worker(src, kind):
        outcome = "ignored"
        try:
            outcome = remind_return(src) if kind == "return" else deliver(src)
        except Exception as e:
            print(f"card error: {e!r}", flush=True)
        finally:
            cfg, now = load_config(), time.time()
            st["ignored"] = st["ignored"] + 1 if outcome == "ignored" else 0
            # Ignored 3 in a row -> half as often; 6 -> a quarter. Any click resets it.
            backoff = 4 if st["ignored"] >= 6 else 2 if st["ignored"] >= 3 else 1
            # You're engaging: keep going every few minutes while there's something due.
            quick = kind == "card" and outcome in ENGAGED
            st["next_at"] = now + (QUICK if quick else cfg["every"] * 60 * backoff)
            st["last_shown"], st["showing"] = now, False

    while True:
        try:
            now = time.time()
            players = mpris_players()
            track(players, st)
            cfg = load_config()
            maybe_offer(players, st, cfg)
            active = watch_agents(st)
            maybe_project(st, cfg, active)
            maybe_playlist_cards(st)
            job = None
            if not (st["showing"] or now < cfg["paused_until"] or now - st["last_shown"] < 60 or busy(players)):
                # You stopped one of your videos 90s ago: best moment to ask about it.
                for sid, t in list(st["playing"].items()):
                    if now - t >= AFTER_WATCH and t > st["after_done"].get(sid, 0):
                        st["after_done"][sid] = t
                        src = load_source(sid)
                        if src and pick_card(src)[0] is not None:
                            job = (src, "card")
                            break
                if not job and now >= st["next_at"]:
                    ret = return_candidate(cfg)
                    src = pick_source(cfg, active)
                    job = (ret, "return") if ret else (src, "card") if src else None
                    if not job:
                        st["next_at"] = now + 60
            if job:
                st["showing"], st["last_shown"] = True, now
                threading.Thread(target=worker, args=job, daemon=True).start()
        except Exception as e:  # never let one bad poll kill the service
            print(f"poll error: {e!r}", file=sys.stderr, flush=True)
        time.sleep(POLL)


# ---------- commands ----------

def clipboard_youtube_url():
    """Return a YouTube video or playlist URL from the Wayland clipboard, or None."""
    try:
        clip = subprocess.run(["wl-paste", "-n"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(YT, clip)
    return m.group(0).rstrip(").,;>\"'") if m else None


def cmd_add(a):
    target = a.target
    if target == "-":
        if not sys.stdin.isatty():
            target = sys.stdin.read().strip()
        else:
            try:
                target = input("Paste YouTube URL or project path: ").strip()
            except (EOFError, KeyboardInterrupt):
                sys.exit("\nCancelled.")
    elif not target:
        if not sys.stdin.isatty():
            target = sys.stdin.read().strip()
        else:
            url = clipboard_youtube_url()
            if url:
                print(f"From clipboard: {url}")
                target = url
            else:
                try:
                    target = input("Paste YouTube URL or project path: ").strip()
                except (EOFError, KeyboardInterrupt):
                    sys.exit("\nCancelled.")
    target = (target or "").strip().strip("'\"")
    if not target:
        sys.exit("No URL or path given.")
    src = add_target(target, allow_playlist=not a.no_playlist)
    if src["type"] == "playlist":
        ready = sum(1 for v in src["videos"] if v.get("cards_status") == "done")
        print(f"Added playlist '{src['title']}' ({len(src['videos'])} videos, {len(src['cards'])} cards from {ready} video(s)). It is now the focus.")
    else:
        print(f"Added '{src['title']}' with {len(src['cards'])} cards. It is now the focus.")


def cmd_add_clipboard(a):
    url = clipboard_youtube_url()
    if not url:
        notify("Nothing to add", "No YouTube link in the clipboard. Copy the video or playlist link first.", mood="question")
        return
    add_quietly(url)


def cmd_next(a):
    cfg = load_config()
    if a.source:
        src = find_source(a.source)
    else:
        src = pick_source(cfg, set(running_agents()))
        if not src:
            # If the focus/recent playlist has watched videos whose cards haven't been generated yet, do it now.
            for s in load_sources():
                if s.get("type") == "playlist" and not s.get("dropped") and (s["id"] == cfg.get("focus") or time.time() - s.get("last_seen", 0) < 2 * 86400):
                    if any(watched_seconds(v) >= 15 and v.get("cards_status", "pending") == "pending" for v in s.get("videos", [])):
                        src = s
                        break
    if src and src.get("type") == "playlist" and pick_card(src)[0] is None:
        for v in src.get("videos", []):
            if watched_seconds(v) >= 15 and v.get("cards_status", "pending") == "pending":
                generate_playlist_video_cards(src["id"], v["id"])
        src = load_source(src["id"])
    if not src or deliver(src) == "empty":
        notify("All caught up!", "Nothing new from what you've watched. Watch a bit more, "
               "or I'll quiz you later.", timeout_ms=6000, mood="cheer")
        print("Nothing due right now.")


def cmd_list(a):
    cfg, srcs = load_config(), load_sources()
    if not srcs:
        print("No sources yet. nudge add <youtube-url | project-dir>")
    for s in srcs:
        learned = sum(1 for c in s["cards"] if c.get("learned"))
        prog = f"{learned}/{len(s['cards'])} learned"
        if s["type"] == "video":
            w, d = watched_seconds(s), s.get("duration") or 0
            prog += f", watched {fmt_ts(w)}" + (f" of {fmt_ts(d)} ({w / d:.0%})" if d else "")
            prog += ", marked done" if s.get("dropped") else ""
        elif s["type"] == "playlist":
            w = watched_seconds(s)
            wv = sum(1 for v in s.get("videos", []) if v.get("watched"))
            prog += f", {wv}/{len(s.get('videos', []))} videos, watched {fmt_ts(w)}"
            prog += ", marked done" if s.get("dropped") else ""
        print(f"{'*' if s['id'] == cfg.get('focus') else ' '} {s['id']:<12} {s['title'][:45]:<45} {prog}")
    agents = running_agents()
    for root, name in agents.items():
        print(f"  agent at work: {name} in {root}")
    if cfg["paused_until"] > time.time():
        print(f"Paused until {time.strftime('%H:%M', time.localtime(cfg['paused_until']))}")


def cmd_focus(a):
    src = find_source(a.source)
    mutate_config(lambda c: c.update(focus=src["id"]))
    print(f"Focus: {src['title']}")


def cmd_rm(a):
    src = find_source(a.source)
    (SOURCES / f"{src['id']}.json").unlink()
    transcript_path(src["id"]).unlink(missing_ok=True)
    if src.get("type") == "playlist":
        for v in src.get("videos", []):
            transcript_path(v["id"]).unlink(missing_ok=True)
    print(f"Removed {src['title']}")


def cmd_cards(a):
    src = find_source(a.source)
    if src.get("type") == "playlist":
        indexed = sum(1 for v in src.get("videos", []) if v.get("cards_status") == "done")
        print(f"{src['title']} ({indexed}/{len(src.get('videos', []))} videos have cards)")
    for i, c in enumerate(src["cards"]):
        flag = ("learned" if c.get("learned") else
                "watched" if src["type"] in ("video", "playlist") and is_watched(src, c) else "")
        ref = f"#{c['video_idx']} {c.get('ref', '')}".strip() if src.get("type") == "playlist" else c.get("ref", "")
        print(f"{i + 1:>3}. {c['title']}  ({ref}) {flag}\n      {c['body']}")
        if c.get("example"):
            print(f"      e.g. {c['example']}")
        if c.get("question"):
            print(f"      Q: {c['question']}\n      A: {c.get('answer', '')}")


def cmd_pause(a):
    mins = parse_minutes(a.duration)
    mutate_config(lambda c: c.update(paused_until=time.time() + mins * 60))
    notify("Taking a break", f"No cards for {mins:g} minutes.", timeout_ms=5000, mood="wave")


def cmd_resume(a):
    mutate_config(lambda c: c.update(paused_until=0))
    notify("I'm back!", "Cards are back on.", timeout_ms=5000, mood="cheer")


def cmd_agent(a):
    args = a.args
    if not args:
        name = None
    elif len(args) == 2 and args[0] == "set":
        name = args[1]
    elif len(args) == 1 and args[0] != "set":
        name = args[0]
    else:
        sys.exit(f"Usage: nudge agent set <{' | '.join(AGENTS)}>")

    if a.cmd_string:
        mutate_config(lambda c: c.update(agent_cmd=a.cmd_string, agent=None))
    elif name:
        if name not in AGENTS:
            sys.exit(f"Unknown agent '{name}'. Choose from: {', '.join(AGENTS)} or use --cmd.")
        mutate_config(lambda c: c.update(agent=name, agent_cmd=None))
    if a.cmd_string or name:
        systemctl("try-restart", "nudge.service")
    cfg = load_config()
    current = "custom" if cfg.get("agent_cmd") else (
        cfg.get("agent") or next((n for n, c in AGENTS.items() if shutil.which(c[0])), None))
    for n, c in AGENTS.items():
        have = "installed" if shutil.which(c[0]) else "not installed"
        print(f"{'*' if n == current else ' '} {n:<12} {have}")
    if cfg.get("agent_cmd"):
        print(f"* custom       {cfg['agent_cmd']}")
    if a.test:
        print("Testing... ", end="", flush=True)
        print(run_agent("Reply with the single word: working").strip()[-200:])


def systemctl(*args):
    return subprocess.run(["systemctl", "--user", *args], capture_output=True)


def cmd_start(a):
    if a.every:
        mutate_config(lambda c: c.update(every=parse_minutes(a.every)))
    cfg = load_config()
    me = f"{sys.executable} {Path(__file__).resolve()}"
    UNIT_DIR.mkdir(parents=True, exist_ok=True)
    systemctl("disable", "--now", "nudge.timer")  # v1 used a timer
    (UNIT_DIR / "nudge.timer").unlink(missing_ok=True)
    (UNIT_DIR / "nudge.service").write_text(
        "[Unit]\nDescription=nudge: learning cards from what you watch and build\n"
        "After=graphical-session.target\n\n"
        f"[Service]\nExecStart={me} run\nRestart=on-failure\nRestartSec=10\n\n"
        "[Install]\nWantedBy=graphical-session.target\n")
    systemctl("daemon-reload")
    systemctl("enable", "nudge.service")
    systemctl("restart", "nudge.service")
    print(f"Running in the background and at every login: one card about every {cfg['every']:g} min.")


def cmd_stop(a):
    systemctl("disable", "--now", "nudge.service")
    print("Stopped. Start again with: nudge start")


def main():
    p = argparse.ArgumentParser(prog="nudge", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def cmd(name, fn, help, *args):
        s = sub.add_parser(name, help=help)
        for arg, kw in args:
            s.add_argument(arg, **kw)
        s.set_defaults(fn=fn)

    opt = {"nargs": "?"}
    cmd("add", cmd_add, "add a YouTube video/playlist URL or a project directory",
        ("target", {"nargs": "?", "help": "YouTube URL or project dir (omit to use clipboard or paste interactively)"}),
        ("--no-playlist", {"action": "store_true", "help": "add only the single video even if the URL has a playlist"}))
    cmd("add-clipboard", cmd_add_clipboard, "add the YouTube link currently in the clipboard")
    cmd("next", cmd_next, "show a card now", ("source", opt))
    cmd("testme", cmd_testme, "quiz yourself on what you've watched, until you say stop",
        ("source", opt))
    cmd("list", cmd_list, "sources, progress, and agents at work (* = focus)")
    cmd("focus", cmd_focus, "always include this source", ("source", {}))
    cmd("cards", cmd_cards, "print all cards of a source", ("source", {}))
    cmd("rm", cmd_rm, "remove a source", ("source", {}))
    cmd("pause", cmd_pause, "no cards for a while (default 1h)", ("duration", {"nargs": "?", "default": "1h"}))
    cmd("resume", cmd_resume, "end a pause or snooze")
    cmd("agent", cmd_agent, "show or choose the AI agent that writes the cards",
        ("args", {"nargs": "*", "metavar": "[set] <name>", "help": f"set <{' | '.join(AGENTS)}>"}),
        ("--cmd", {"dest": "cmd_string", "metavar": "COMMAND",
                   "help": "your own command; gets the prompt on stdin, or in a file if it contains {file}"}),
        ("--test", {"action": "store_true", "help": "send a one-word test prompt"}))
    cmd("start", cmd_start, "run in the background, now and at every login",
        ("--every", {"help": "minutes between cards, e.g. 20min, 1h"}))
    cmd("stop", cmd_stop, "stop the background service")
    cmd("run", cmd_run, "the background loop itself (used by the service)")
    cmd("answer-box", cmd_answer_box, "the window behind 'Type answer' (used by notifications)",
        ("question", {}), ("where", {"nargs": "?", "default": ""}))
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
