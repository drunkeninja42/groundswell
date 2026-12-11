"""A Redis-protocol server in pure Python (fakeredis), for when no real Redis is running.

  .venv\\Scripts\\python -m bench.fake_redis --port 6379

Real clients in other processes connect to it exactly as to Redis, so the code under
test is unchanged. It serves each connection on its own thread but runs every
command, and every whole Lua script, under one lock: one at a time, as Redis does,
so atomicity holds. It is Python, though: right for checking behaviour, not for
quoting Redis speed. Measured numbers say which server they ran on.
"""
import argparse

from fakeredis import TcpFakeServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=6379)
    args = parser.parse_args()
    print(f"fake Redis listening on 127.0.0.1:{args.port}", flush=True)
    TcpFakeServer(("127.0.0.1", args.port), server_type="redis").serve_forever()


if __name__ == "__main__":
    main()
