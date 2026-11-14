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
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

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
    """Bring cards written by older versions to the current shape."""
    for c in src["cards"]:
        if c.pop("kind", None) == "question" and not c.get("question"):
            c["question"], c["body"] = c.get("body", ""), c.get("answer", "")
        if c.pop("shown", 0) and not c.get("learned"):
            c["learned"] = c.get("last") or time.time()
    return src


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

def fmt_ts(sec):
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


def parse_ts(ref):
    m = re.search(r"(?:(\d+):)?(\d{1,2}):(\d{2})", str(ref or ""))
    if not m:
        return None
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def fetch_transcript(url):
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
                sys.exit(f"yt-dlp failed: {r.stderr.strip()[-400:]}")
            meta = r.stdout.strip().splitlines()[-1].split("\t", 2)
            files = sorted(Path(tmp).glob("*.json3"))
            if files:
                break
        else:
            sys.exit("No subtitles/auto-captions found for this video.")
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


def add_video(url):
    print("Fetching transcript...")
    vid, title, dur, transcript = fetch_transcript(url)
    parts = list(chunks(transcript, CHUNK_CHARS))
    per_part = max(6, min(30, round(max(dur, 600) / 150 / len(parts))))  # ~1 card / 2.5 min
    cards = []
    for i, part in enumerate(parts, 1):
        print(f"Writing cards {i}/{len(parts)} ({title[:50]})...")
        prompt = CARD_RULES.format(
            n=per_part,
            ref_hint='the nearest [m:ss] timestamp from the transcript, e.g. "12:30"')
        prompt += f"\nThe material below is a transcript of the video \"{title}\"."
        cards += ask_cards(prompt, part)
    src = {"id": vid, "type": "video", "title": title,
           "url": f"https://www.youtube.com/watch?v={vid}",
           "duration": dur, "watched": [], "cards": cards, "added": time.time(),
           "_transcript": transcript}
    return src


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
    return sum(b - a for a, b in src.get("watched", []))


def covered(src, ts, tail=0):
    """Was the moment ts really played? tail: how much of what follows must be played too."""
    return any(a - 5 <= ts <= b - tail for a, b in src.get("watched", []))


def is_watched(src, card):
    """A card counts only if its timestamp sits inside a stretch you actually played.
    No readable timestamp means we can't tell, so it waits."""
    ts = parse_ts(card.get("ref"))
    return ts is not None and covered(src, ts)


def match_source(title):
    for s in load_sources():
        if s["type"] == "video" and norm(s["title"]) == norm(title):
            return s
    return None


def load_source(sid):
    return next((s for s in load_sources() if s["id"] == sid), None)


def track(players, st):
    """Credit only stretches that were really played (seeking ahead earns nothing)."""
    now = time.time()
    for p in players:
        prev = st["prev"].get(p["name"])
        st["prev"][p["name"]] = (p["title"], p["pos"], now, p["playing"])
        src = match_source(p["title"]) if p["playing"] and p["title"] else None
        if src:
            st["playing"][src["id"]] = now
        if not (p["playing"] and prev and prev[3] and prev[0] == p["title"] and p["title"]):
            continue
        delta = p["pos"] - prev[1]
        if not 0 < delta <= (now - prev[2]) * 2.5 + 2:  # up to 2.5x speed
            continue
        seg = [prev[1], p["pos"]]
        if src:
            def upd(s, seg=seg, p=p):
                s["watched"] = merge(s.get("watched", []), seg)
                s["last_seen"], s["last_pos"] = now, p["pos"]
                s["reminders"], s["dropped"] = 0, False  # you came back
                if p["length"]:
                    s["duration"] = p["length"]
            mutate_source(src["id"], upd)
        else:
            st["pending"][p["title"]] = merge(st["pending"].get(p["title"], []), seg)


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
    return any(p["playing"] and match_source(p["title"]) for p in players)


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


def open_video(src, ts):
    subprocess.Popen(["xdg-open", f"{src['url']}&t={int(ts)}s"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------- choosing what to show ----------

QUIZ_GAPS = [600, 86400, 3 * 86400, 7 * 86400, 21 * 86400]  # after each correct answer


def quiz_due(c, now):
    if not (c.get("learned") and c.get("question") and c.get("answer")):
        return False
    gap = QUIZ_GAPS[min(c.get("q_ok", 0), len(QUIZ_GAPS) - 1)]
    return now - max(c["learned"], c.get("q_last", 0)) >= gap


def pick_card(src):
    """(index, mode) with mode learn | quiz, or (None, None) when nothing is due.
    For a video only the parts you have actually watched count: nothing from ahead."""
    now, cards, video = time.time(), src["cards"], src["type"] == "video"
    pool = [i for i, c in enumerate(cards) if not video or is_watched(src, c)]
    fresh = [i for i in pool if not cards[i].get("learned")]
    due = [i for i in pool if quiz_due(cards[i], now)]
    if due and (not fresh or random.random() < 0.4):
        return min(due, key=lambda i: cards[i].get("q_last", cards[i]["learned"])), "quiz"
    if fresh:
        return min(fresh, key=lambda i: (cards[i].get("last", 0), i)), "learn"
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


def show_card(src, card, mode):
    """Returns ok | knew | missed | revealed | open | snooze | ignored."""
    ts = parse_ts(card.get("ref")) if src["type"] == "video" else None
    where = f"{src['title'][:40]}" + (f" · {card['ref']}" if card.get("ref") else "")
    watch = {"open": f"Watch at {fmt_ts(ts)}"} if ts is not None else {}
    say = random.choice(VOICE[mode])
    example = f"\n\ne.g. {card['example']}" if card.get("example") else ""
    if mode == "quiz":
        return ask_quiz(src, card, ts, say, where, watch, example)
    title, body = card["title"], f"{say} {card['body']}{example}\n\n{where}"
    choice = notify(title, body, {"ok": "Got it", **watch, "snooze": "Snooze 1h"}, mood="fact")
    if choice == "open":
        open_video(src, ts)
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
        open_video(src, ts)
        return "missed"
    return choice or "revealed"


def result(src, ts, title, body, watch, good):
    """The verdict on your answer, with a way back into the video."""
    if notify(title, body, {"ok": "OK", **watch}, mood="cheer" if good else "question") == "open":
        open_video(src, ts)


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
                   watch, ok)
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
    result(src, ts, title, f"{feedback}\n\nAnswer: {card['answer']}{example}\n\n{where}", watch, verdict == "right")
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


def return_candidate(cfg):
    now = time.time()
    if now - cfg.get("last_return", 0) < RETURN_MIN_GAP:
        return None
    for s in sorted(load_sources(), key=lambda s: -s.get("last_seen", 0)):
        d, r = s.get("duration") or 0, s.get("reminders", 0)
        if (s["type"] != "video" or s.get("dropped") or not s.get("last_seen") or not d
                or watched_seconds(s) < 120 or s.get("last_pos", 0) >= d * 0.9 or r >= len(RETURN_GAPS)):
            continue
        if now - max(s["last_seen"], s.get("reminded", 0)) >= RETURN_GAPS[r]:
            return s
    return None


def remind_return(src):
    pos, d = src.get("last_pos", 0), src.get("duration") or 0
    nxt = next((c for c in src["cards"] if (parse_ts(c.get("ref")) or 0) > pos + 5), None)
    body = f"{src['title']}\nYou stopped at {fmt_ts(pos)} of {fmt_ts(d)}."
    if nxt:
        body += f"\nNext up: {nxt['title']}."

    def upd(s):
        s["reminders"], s["reminded"] = s.get("reminders", 0) + 1, time.time()
    mutate_source(src["id"], upd)
    mutate_config(lambda c: c.update(last_return=time.time()))
    choice = notify(random.choice(VOICE["return"]), body,
                    {"open": f"Continue at {fmt_ts(pos)}", "later": "Not now", "done": "I'm done with it"},
                    mood="wave")
    if choice == "open":
        open_video(src, max(0, pos - 5))
    elif choice == "done":
        mutate_source(src["id"], lambda s: s.update(dropped=True))
    return choice or "ignored"


# ---------- adding ----------

YT = r"https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?\S*v=|shorts/|live/)|youtu\.be/)[\w-]{6,}\S*"


def add_target(target, watched=None):
    if re.match(r"https?://", target):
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


def add_quietly(target, watched=None):
    """Add from a background context; report through notifications instead of the terminal."""
    what = "the video" if str(target).startswith("http") else "your code"
    notify(f"Reading {what}...", "Cards will be ready in about a minute.", timeout_ms=6000, mood="fact")
    try:
        src = add_target(target, watched)
    except SystemExit as e:
        notify("Couldn't add that", str(e)[:200], mood="question")
        return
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
    url = resolve_youtube(p["title"], p["artist"], p["length"])
    learn, why = is_educational(p, url)
    print(f"offer check: {p['title'][:60]!r} -> {'offer' if learn else 'skip'} ({why})", flush=True)
    if not learn:
        return
    choice = notify("Want me to quiz you on this?", f"{p['title']}\n\nShort facts and questions as you go.",
                    {"yes": "Yes, nudge me", "no": "No"}, mood="question")
    if choice != "yes":
        return
    if not url:
        notify("Couldn't find the link", "Copy the video link, then press Super + Alt + N.", mood="question")
        return
    add_quietly(url, st["pending"].pop(p["title"], None))


def maybe_offer(players, st, cfg):
    """After 2 minutes of a long YouTube video you haven't added, ask once."""
    for p in players:
        t = p["title"]
        if not (p["playing"] and t and p["length"] >= 300) or t in cfg["offered"]:
            continue
        if sum(b - a for a, b in st["pending"].get(t, [])) < 120 or match_source(t):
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
    """The named source, else the video you watched most recently, else the focus."""
    if key:
        return find_source(key)
    srcs = [s for s in load_sources() if s["cards"] and (s["type"] != "video" or s.get("watched"))]
    if not srcs:
        sys.exit("Nothing to test you on yet. Add a video and watch some of it: nudge add <url>")
    seen = [s for s in srcs if s.get("last_seen")]
    if seen:
        return max(seen, key=lambda s: s["last_seen"])
    focus = load_config().get("focus")
    return next((s for s in srcs if s["id"] == focus), srcs[-1])


def watched_material(src):
    """(transcript lines you played, notes from the cards you reached). Never anything ahead."""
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


def make_questions(src, lines, notes, avoid, n=TEST_BATCH):
    video = src["type"] == "video"
    parts = list(chunks("\n".join(lines), CHUNK_CHARS))
    material = f"# KEY POINTS\n{notes}\n" if notes else ""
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
        ts = parse_ts(q.get("ref")) if video else None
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

def cmd_add(a):
    src = add_target(a.target)
    print(f"Added '{src['title']}' with {len(src['cards'])} cards. It is now the focus.")


def cmd_add_clipboard(a):
    clip = subprocess.run(["wl-paste", "-n"], capture_output=True, text=True).stdout
    m = re.search(YT, clip)
    if not m:
        notify("Nothing to add", "No YouTube link in the clipboard. Copy the video link first.", mood="question")
        return
    add_quietly(m.group(0))


def cmd_next(a):
    cfg = load_config()
    src = find_source(a.source) if a.source else pick_source(cfg, set(running_agents()))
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
    print(f"Removed {src['title']}")


def cmd_cards(a):
    src = find_source(a.source)
    for i, c in enumerate(src["cards"]):
        flag = ("learned" if c.get("learned") else
                "watched" if src["type"] == "video" and is_watched(src, c) else "")
        print(f"{i + 1:>3}. {c['title']}  ({c.get('ref', '')}) {flag}\n      {c['body']}")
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
    if a.cmd_string:
        mutate_config(lambda c: c.update(agent_cmd=a.cmd_string, agent=None))
    elif a.name:
        if a.name not in AGENTS:
            sys.exit(f"Unknown agent '{a.name}'. Choose from: {', '.join(AGENTS)} or use --cmd.")
        mutate_config(lambda c: c.update(agent=a.name, agent_cmd=None))
    if a.cmd_string or a.name:
        systemctl("try-restart", "nudge.service")
    cfg = load_config()
    current = "custom" if cfg.get("agent_cmd") else agent_command(cfg)[0]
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
    cmd("add", cmd_add, "add a YouTube video URL or a project directory", ("target", {}))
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
        ("name", {"nargs": "?", "help": " | ".join(AGENTS)}),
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
