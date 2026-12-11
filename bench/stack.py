"""Start and stop the whole service as separate processes, sized from the RAM that is free (stage 4c).

  .venv\\Scripts\\python -m bench.stack footprint   # memory and start time of each kind of process
  .venv\\Scripts\\python -m bench.stack smoke       # start the planned stack, ask 3 questions, stop

The stack: Redis (started only if none is running), the stand-in model, the embedding
service, S shards x R replicas, M answer workers and one API. Every process writes its
output to results/service/logs/<name>.log. Use it as `with running(Stack(...)) as stack:`
so every process is stopped even when a run fails half way.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx
import psutil
import redis

from bench.cluster import BASE_PORT
from groundswell import config
from groundswell.evals.questions import load_questions
from groundswell.utils import append_jsonl, read_jsonl

OUT = config.RESULTS_DIR / "service"
LOGS = OUT / "logs"
ROLES = ("redis", "standin", "embed", "shard", "worker", "api")
FIXED_ROLES = ("redis", "standin", "embed", "api", "loadgen")   # one of each, whatever S and M are
POLL_S = 0.5
UNBOUNDED_KNOBS = dict(config.UNLIMITED_LIMITS)   # the stand-in's own limits, lifted the same way


class NotEnoughMemory(Exception):
    def __init__(self, needed_mb: float, budget_mb: float):
        super().__init__(f"this run needs {needed_mb:.0f} MB of RAM and {budget_mb:.0f} MB is available; "
                         "close something (Chrome is usually the biggest) and retry")
        self.needed_mb, self.budget_mb = needed_mb, budget_mb


class PortBusy(Exception):
    pass


@dataclass
class Proc:
    role: str
    name: str
    popen: subprocess.Popen | None   # None: not ours (a Redis that was already running)
    pid: int
    port: int | None = None
    started_at: float = field(default_factory=time.monotonic)
    ready_s: float | None = None


# ---- pure helpers -------------------------------------------------------------------------
def plan_counts(free_mb: float, footprint_mb: dict[str, float], shards: int = config.SHARDS,
                reserve_mb: float = config.LOAD_RESERVE_MB) -> dict:
    """S is fixed by the shards built on disk; R and M start at the minimums the kill tests
    need, and spare memory buys more workers, up to the cap."""
    replicas = config.LOAD_MIN_REPLICAS
    fixed = sum(footprint_mb[role] for role in FIXED_ROLES) + shards * replicas * footprint_mb["shard"]
    budget = free_mb - reserve_mb
    workers = config.LOAD_MIN_WORKERS
    if fixed + workers * footprint_mb["worker"] > budget:
        raise NotEnoughMemory(fixed + workers * footprint_mb["worker"], budget)
    while workers < config.LOAD_MAX_WORKERS and fixed + (workers + 1) * footprint_mb["worker"] <= budget:
        workers += 1
    return {"shards": shards, "replicas": replicas, "workers": workers}


def resolve_kill(names: list[str], target: str) -> list[str]:
    """'shard:1' = every replica of shard 1, 'replica:0:1' = one process, 'worker:0' = one worker."""
    kind, _, rest = target.partition(":")
    parts = rest.split(":")
    if kind == "shard" and len(parts) == 1:
        matched = [n for n in names if n.startswith(f"shard{rest}r")]
    elif kind == "replica" and len(parts) == 2:
        matched = [n for n in names if n == f"shard{parts[0]}r{parts[1]}"]
    elif kind == "worker" and len(parts) == 1:
        matched = [n for n in names if n == f"worker{rest}"]
    else:
        matched = []
    if not matched:
        raise ValueError(f"kill target {target!r} matches no process in {names}")
    return matched


def check_port_free(port: int):
    holders = [c.pid for c in psutil.net_connections("tcp")
               if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN]
    if holders:
        raise PortBusy(f"port {port} is already in use by pid {holders[0]} ({process_name(holders[0])}); "
                       "stop it first (a stack left over from a crashed run?)")


def process_name(pid: int | None) -> str:
    if pid is None:
        return "unknown"
    try:
        return psutil.Process(pid).name()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return "unknown"


def flush_load_db(client: redis.Redis):
    """Every load run starts from an empty database: no queue, cache or bucket left over."""
    if client.connection_pool.connection_kwargs.get("db", 0) == 0:
        raise ValueError("refusing to flush database 0: load runs use their own database")
    client.flushdb()


def unbounded_limits() -> dict:
    return {model: dict(config.UNLIMITED_LIMITS) for model in config.PROVIDER_LIMITS}


def tree_usage(pid: int) -> dict:
    """Memory and CPU of a process and everything it started. On Windows the venv's
    python.exe is a small launcher and the real interpreter is its child.

    Three memory numbers, because each misleads alone (measured on one shard: 273 MB in RAM,
    1,380 MB reserved): `rss_mb` is in RAM now and shrinks when Windows trims idle pages under
    pressure; `private_mb` counts memory reserved but never touched (ONNX Runtime and FAISS
    reserve a lot); `peak_mb`, the most it ever held in RAM, is what sizing uses."""
    root = psutil.Process(pid)
    totals = {"rss_mb": 0.0, "peak_mb": 0.0, "private_mb": 0.0, "cpu_s": 0.0}
    for process in [root, *root.children(recursive=True)]:
        try:
            info, times = process.memory_info(), process.cpu_times()
        except psutil.NoSuchProcess:
            continue   # a child that exited between listing and reading
        totals["rss_mb"] += info.rss / 2**20
        totals["peak_mb"] += getattr(info, "peak_wset", info.rss) / 2**20   # Windows only; else now
        totals["private_mb"] += getattr(info, "private", info.rss) / 2**20
        totals["cpu_s"] += times.user + times.system
    return {key: round(value, 2 if key == "cpu_s" else 1) for key, value in totals.items()}


def free_mb() -> float:
    return psutil.virtual_memory().available / 2**20


def require_free_memory():
    free = free_mb()
    if free < config.LOAD_MIN_FREE_MB:
        raise NotEnoughMemory(config.LOAD_MIN_FREE_MB, free)


def latest_footprint(embed: str = "remote") -> dict[str, float]:
    """The last measured peak MB per role (worker rows are kept per embedding mode)."""
    rows = read_jsonl(OUT / "footprint.jsonl")
    if not rows:
        raise SystemExit("no footprint measured yet: run python -m bench.stack footprint")
    found = {r["role"]: r["peak_mb"] for r in rows if r["role"] != "worker" or r.get("embed") == embed}
    return found


# ---- the stack ----------------------------------------------------------------------------
class Stack:
    def __init__(self, shards: int, replicas: int, workers: int, knobs: dict | None = None,
                 redis_url: str = config.LOAD_REDIS_URL, embed: str = "remote"):
        self.shards, self.replicas, self.workers = shards, replicas, workers
        self.knobs = knobs or {}
        self.redis_url = redis_url
        self.embed = embed
        self.redis = redis.Redis.from_url(redis_url, decode_responses=True)
        self.procs_by_name: dict[str, Proc] = {}
        self.logs = []

    # -- start --
    def start(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.ensure_redis()
        flush_load_db(self.redis)
        knobs = json.dumps({**UNBOUNDED_KNOBS, **self.knobs})
        self.spawn("standin", "standin", ["standin.server", "--port", str(config.STANDIN_PORT), "--knobs", knobs],
                   config.STANDIN_PORT)
        self.spawn("embed", "embed", ["groundswell.embed_service", "--port", str(config.EMBED_PORT)],
                   config.EMBED_PORT)
        for shard in range(self.shards):
            for replica in range(self.replicas):
                port = BASE_PORT + shard * self.replicas + replica
                self.spawn("shard", f"shard{shard}r{replica}",
                           ["groundswell.shard_server", "--shard", str(shard), "--port", str(port)], port)
        for worker in range(self.workers):
            self.spawn("worker", f"worker{worker}", self.worker_args(f"worker{worker}"), env=self.worker_env())
        self.spawn("api", "api", ["groundswell.api", "--port", str(config.API_PORT)], config.API_PORT)
        self.wait_ready()

    def worker_env(self) -> dict[str, str]:
        """Workers always call the stand-in, whatever BASE_URL says: real Groq is never load-tested.
        The lifted limits make the run measure our service, not Groq's free tier."""
        return {"BASE_URL": f"http://127.0.0.1:{config.STANDIN_PORT}/openai/v1",
                "GS_LIMITS": json.dumps(unbounded_limits())}

    def worker_args(self, name: str) -> list[str]:
        shards = ";".join(",".join(f"http://127.0.0.1:{BASE_PORT + s * self.replicas + r}"
                                   for r in range(self.replicas)) for s in range(self.shards))
        args = ["groundswell.answer_worker", "--name", name, "--shards", shards]
        if self.embed == "remote":
            args += ["--embed-url", f"http://127.0.0.1:{config.EMBED_PORT}"]
        return args

    def spawn(self, role: str, name: str, args: list[str], port: int | None = None, env: dict | None = None):
        if port is not None:
            check_port_free(port)
        log = open(LOGS / f"{name}.log", "w", encoding="utf-8")
        self.logs.append(log)
        popen = subprocess.Popen([sys.executable, "-m", *args], cwd=config.ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "REDIS_URL": self.redis_url, **(env or {})})
        self.procs_by_name[name] = Proc(role, name, popen, popen.pid, port)

    def ensure_redis(self):
        if self.redis_answers():
            pid = next((p.pid for p in psutil.process_iter(["name"]) if p.info["name"] == "redis-server.exe"), None)
            self.procs_by_name["redis"] = Proc("redis", "redis", None, pid, 6379, ready_s=0.0)
            return
        log = open(LOGS / "redis.log", "w", encoding="utf-8")
        self.logs.append(log)
        popen = subprocess.Popen([str(config.REDIS_SERVER), config.REDIS_CONF], cwd=config.ROOT,
                                 stdout=log, stderr=subprocess.STDOUT)
        proc = self.procs_by_name["redis"] = Proc("redis", "redis", popen, popen.pid, 6379)
        self.wait_for(proc, self.redis_answers)

    def redis_answers(self) -> bool:
        try:
            return self.redis.ping()
        except redis.ConnectionError:
            return False

    def wait_ready(self):
        for proc in self.procs_by_name.values():
            if proc.ready_s is None:
                self.wait_for(proc, lambda proc=proc: self.is_ready(proc))

    def wait_for(self, proc: Proc, ready) -> None:
        deadline = proc.started_at + config.STACK_START_TIMEOUT_S
        while not ready():
            if proc.popen and proc.popen.poll() is not None:
                raise RuntimeError(f"{proc.name} exited with {proc.popen.returncode} while starting; "
                                   f"see {LOGS / (proc.name + '.log')}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"{proc.name} not ready after {config.STACK_START_TIMEOUT_S} s")
            time.sleep(POLL_S)
        proc.ready_s = round(time.monotonic() - proc.started_at, 1)

    def is_ready(self, proc: Proc) -> bool:
        if proc.role == "worker":
            return self.worker_listening(proc.name)
        url = f"http://127.0.0.1:{proc.port}"
        try:
            if proc.role == "standin":
                httpx.get(f"{url}/admin/knobs", timeout=1).raise_for_status()
            elif proc.role == "embed":
                httpx.post(f"{url}/embed", json={"text": "ready?"}, timeout=5).raise_for_status()
            else:
                httpx.get(f"{url}/health", timeout=1).raise_for_status()
        except httpx.HTTPError:
            return False   # not listening yet
        return True

    def worker_listening(self, name: str) -> bool:
        """A worker is ready once its first loop has asked the stream for work."""
        try:
            consumers = self.redis.xinfo_consumers("gs:jobs", "answerers")
        except redis.ResponseError:
            return False   # the stream or group isn't there yet
        return any(c["name"].startswith(f"{name}-") for c in consumers)

    # -- during a run --
    def procs(self, role: str) -> list[Proc]:
        return [p for p in self.procs_by_name.values() if p.role == role]

    def kill(self, target: str) -> list[str]:
        """Kill without warning, like a crash (TerminateProcess on Windows)."""
        names = resolve_kill([n for n, p in self.procs_by_name.items() if p.popen], target)
        for name in names:
            self.procs_by_name[name].popen.kill()
            self.procs_by_name[name].popen.wait()
        return names

    def usage(self) -> dict[str, dict]:
        """Memory now and CPU seconds so far, per live process."""
        found = {}
        for name, proc in self.procs_by_name.items():
            if proc.pid is None:
                continue   # a Redis we didn't start and couldn't find
            try:
                found[name] = {"role": proc.role, **tree_usage(proc.pid)}
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue   # killed during the run
        return found

    # -- stop --
    def stop(self):
        for proc in reversed(list(self.procs_by_name.values())):
            if proc.popen and proc.popen.poll() is None:
                proc.popen.kill()
                proc.popen.wait()
        for log in self.logs:
            log.close()


@contextmanager
def running(stack: Stack):
    try:
        stack.start()
        yield stack
    finally:
        stack.stop()


# ---- commands -----------------------------------------------------------------------------
def footprint(embed: str):
    """The smallest stack (1 shard, 1 replica, 1 worker): what each kind of process costs."""
    require_free_memory()
    before = free_mb()
    stack = Stack(shards=1, replicas=1, workers=1, embed=embed)
    with running(stack):
        time.sleep(5)   # let start-up allocations settle
        usage = stack.usage()
        ready = {p.role: p.ready_s for p in stack.procs_by_name.values()}
    me = tree_usage(os.getpid())
    for role in ROLES:
        largest = max((u for u in usage.values() if u["role"] == role), key=lambda u: u["peak_mb"])
        row = {"role": role, **{k: largest[k] for k in ("peak_mb", "rss_mb", "private_mb")}, "startup_s": ready[role], "free_mb_before": round(before),
               "embed": embed}
        append_jsonl(OUT / "footprint.jsonl", row)
        print(row)
    append_jsonl(OUT / "footprint.jsonl", {"role": "loadgen", **{k: me[k] for k in ("peak_mb", "rss_mb", "private_mb")}, "startup_s": 0,
                                           "free_mb_before": round(before), "embed": embed})


def smoke(embed: str):
    require_free_memory()
    counts = plan_counts(free_mb(), latest_footprint(embed))
    print("stack:", counts)
    questions = load_questions("dev")[:3]
    with running(Stack(**counts, embed=embed)):
        for q in questions:
            started = time.monotonic()
            reply = httpx.post(f"http://127.0.0.1:{config.API_PORT}/ask",
                               json={"question": q["question"], "user_id": "smoke"}, timeout=60)
            body = reply.json()
            print(reply.status_code, body.get("status"), body.get("level"), body.get("outcome"),
                  f"{(time.monotonic() - started) * 1000:.0f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["footprint", "smoke"])
    parser.add_argument("--embed", choices=["local", "remote"], default="remote")
    args = parser.parse_args()
    {"footprint": footprint, "smoke": smoke}[args.command](args.embed)


if __name__ == "__main__":
    main()
