"""Small helpers shared by the relay, the stand-in and the bench scripts."""
import ctypes
import json
import math
import re
import sys
import time
from pathlib import Path

import yaml


def now_ms() -> float:
    """Monotonic clock in milliseconds — only for measuring durations."""
    return time.perf_counter() * 1000


def wall_time() -> str:
    """Wall-clock timestamp for the CSV's start_time column."""
    return time.strftime("%Y-%m-%dT%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"


def fine_timer() -> None:
    """Ask Windows for a 1 ms timer tick for this process. By default asyncio sleeps and
    timeouts there round up to ~15.6 ms (measured: a 5 ms sleep took 16 ms), so a 5 ms
    batch window would really be 16 ms. Linux timers are already fine: nothing to do."""
    if sys.platform == "win32":
        ctypes.windll.winmm.timeBeginPeriod(1)


def estimate_tokens(text: str) -> int:
    """Rough token count: ~4 characters per token for English. Good enough for reserving."""
    return math.ceil(len(text) / 4)


def percentile(values, p):
    """Nearest-rank percentile, so anyone can recompute it by hand from the CSV."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def percent(part: int, whole: int) -> str:
    """A share with its n, e.g. "25.0% (1/4)": a report never shows a bare percentage."""
    if whole == 0:
        return "n/a (0/0)"
    return f"{100 * part / whole:.1f}% ({part}/{whole})"


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_json(text: str) -> dict | None:
    """The JSON object inside a model reply, or None. Models wrap JSON in code
    fences or add a sentence around it, so take the outermost { ... }."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        reply = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return reply if isinstance(reply, dict) else None


def load_yaml(path: Path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class Deadline:
    """The time budget of one request. Every step asks it how much time is left."""

    def __init__(self, seconds: float, spent_s: float = 0.0):
        """`spent_s`: time already used before we got the request (waiting in the work queue)."""
        self.seconds = seconds
        self.start = time.perf_counter() - spent_s

    def left(self) -> float:
        return self.seconds - (time.perf_counter() - self.start)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000
