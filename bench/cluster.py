"""Start and stop a local shard cluster: S shards x R replicas, one process each.

Used by the stage 4 experiments and load tests. Ports start at BASE_PORT:
shard s, replica r listens on BASE_PORT + s * replicas + r.
"""
import subprocess
import sys
import time

import httpx

BASE_PORT = 8100
START_TIMEOUT_S = 120   # a shard builds its BM25 and FAISS index on start


def start_cluster(shards: int, replicas: int, slow: dict | None = None) -> tuple[list[list[str]], list]:
    """(replica URLs per shard, processes). `slow` = {"shard", "replica", "delay_ms", "slow_share"}
    makes one replica sometimes slow on purpose."""
    urls, processes = [], []
    for shard in range(shards):
        urls.append([])
        for replica in range(replicas):
            port = BASE_PORT + shard * replicas + replica
            command = [sys.executable, "-m", "groundswell.shard_server", "--shard", str(shard), "--port", str(port)]
            if slow and (slow["shard"], slow["replica"]) == (shard, replica):
                command += ["--delay-ms", str(slow["delay_ms"]), "--slow-share", str(slow["slow_share"])]
            processes.append(subprocess.Popen(command))
            urls[-1].append(f"http://127.0.0.1:{port}")
    wait_until_healthy([u for shard_urls in urls for u in shard_urls])
    return urls, processes


def wait_until_healthy(urls: list[str]):
    deadline = time.monotonic() + START_TIMEOUT_S
    waiting = set(urls)
    while waiting:
        if time.monotonic() > deadline:
            raise TimeoutError(f"shards not up after {START_TIMEOUT_S} s: {sorted(waiting)}")
        for url in sorted(waiting):
            try:
                httpx.get(f"{url}/health", timeout=1).raise_for_status()
                waiting.discard(url)
            except httpx.HTTPError:
                pass   # not listening yet
        time.sleep(0.5)


def stop_cluster(processes: list):
    for process in processes:
        process.terminate()
    for process in processes:
        process.wait()
