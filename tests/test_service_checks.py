from bench.service_checks import FAKE_SERVER, describe_server, service_lines

REAL = "Redis 8.12.1 (MINGW64_NT-10.0-26300)"


def limiter_rows(server, private=2160, shared=720):
    base = {"processes": 3, "seconds": 20, "per_minute": 600, "amount": 10, "allowed": 720, "server": server}
    return [{**base, "mode": "private", "granted": private}, {**base, "mode": "shared", "granted": shared}]


def ops_rows(server, ping=0.21, take=0.48):
    return [{"op": "PING", "n": 1000, "p50_ms": ping, "p99_ms": 0.9, "server": server},
            {"op": "bucket take (Lua)", "n": 1000, "p50_ms": take, "p99_ms": 1.7, "server": server}]


def test_limiter_lines_compare_private_and_shared_budgets():
    lines = service_lines({"limiter": limiter_rows(FAKE_SERVER), "redis_ops": ops_rows(FAKE_SERVER)})
    text = "\n".join(lines)
    assert "3 processes" in text and "20 s" in text and "600 per minute" in text
    assert f"| {FAKE_SERVER} | one bucket per process | 2160 | 720 | 3.00x |" in lines
    assert f"| {FAKE_SERVER} | one shared bucket in Redis | 720 | 720 | 1.00x |" in lines


def test_redis_ops_lines_show_n_and_the_server():
    lines = service_lines({"redis_ops": ops_rows(FAKE_SERVER)})
    assert f"| {FAKE_SERVER} | bucket take (Lua) | 1000 | 0.48 | 1.7 |" in lines
    assert any("not Redis speed" in line for line in lines)


def test_rows_from_two_servers_sit_side_by_side():
    lines = service_lines({"limiter": limiter_rows(FAKE_SERVER) + limiter_rows(REAL, 2150, 715),
                           "redis_ops": ops_rows(FAKE_SERVER) + ops_rows(REAL, 0.1, 0.15)})
    assert f"| {REAL} | one shared bucket in Redis | 715 | 720 | 0.99x |" in lines
    assert f"| {REAL} | PING | 1000 | 0.1 | 0.9 |" in lines
    assert f"| {FAKE_SERVER} | PING | 1000 | 0.21 | 0.9 |" in lines


def test_the_fake_server_warning_appears_only_with_fake_rows():
    lines = service_lines({"redis_ops": ops_rows(REAL)})
    assert not any("not Redis speed" in line for line in lines)


def test_describe_server_names_the_version_and_os():
    info = {"redis_version": "8.12.1", "os": "MINGW64_NT-10.0-26300 3.6.12-50c44b7c.x86_64 x86_64"}
    assert describe_server(info) == REAL


def test_missing_results_say_how_to_run_them():
    lines = service_lines({})
    assert sum("Not run yet" in line for line in lines) == 2
