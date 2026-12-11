"""Every tunable number in one place, so nothing in the logic is a magic number.

Values marked PROVISIONAL are placeholders until the probe / eval measures the real ones.
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- Where things live -------------------------------------------------------
PAPERS_DIR = ROOT / "papers"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "results.csv"
TRACES_JSONL = RESULTS_DIR / "traces.jsonl"

EVAL_QUESTIONS = DATA_DIR / "eval" / "questions.jsonl"
EVAL_RESULTS_DIR = RESULTS_DIR / "eval"

CORPUS_JSON = DATA_DIR / "corpus.json"   # the registry of papers (groundswell/corpus.py)
CORPUS_TARGET = 300                      # how many papers the corpus grows to
ARXIV_API = "http://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/"
ARXIV_DELAY_S = 3.0                      # arXiv asks for one request every 3 seconds

# --- Model service -----------------------------------------------------------
API_KEY = os.getenv("GROQ_API_KEY", "")
BASE_URL = os.getenv("BASE_URL", "https://api.groq.com/openai/v1")

DRAFT_MODEL = "openai/gpt-oss-120b"   # writes the answer
CHECK_MODEL = "openai/gpt-oss-20b"    # judges the answer (cheap, separate limits)

# CONFIRMED 2026-11-12 from the console Limits page, free plan (results/evidence/console_limits_2026-11-12.png).
PROVIDER_LIMITS = {
    DRAFT_MODEL: {"rpm": 30, "tpm": 8_000, "rpd": 1_000, "tpd": 200_000},
    CHECK_MODEL: {"rpm": 30, "tpm": 8_000, "rpd": 1_000, "tpd": 200_000},
}
# Load runs (stage 4c) lift the limits so they measure our service, not Groq's free tier.
UNLIMITED_LIMITS = {"rpm": 1_000_000, "tpm": 1_000_000_000, "rpd": 1_000_000_000, "tpd": 1_000_000_000}


def config_limits_from_env() -> dict:
    """The limits this process paces to: GS_LIMITS (JSON, per model) when a load run sets it,
    else a copy of Groq's. PROVIDER_LIMITS itself always keeps Groq's real numbers."""
    raw = os.getenv("GS_LIMITS")
    return json.loads(raw) if raw else {model: dict(limits) for model, limits in PROVIDER_LIMITS.items()}


LIMITS = config_limits_from_env()
SAFETY_MARGIN = 0.9   # we pace at 90% of a limit so small counting errors don't cause 429s

DRAFT_MAX_TOKENS = 900    # covers hidden reasoning + the answer
CHECK_MAX_TOKENS = 300
CONTEXTUALIZE_MAX_TOKENS = 300   # hidden reasoning + one rewritten question
HISTORY_TURNS = 3               # turns kept per conversation: enough for follow-ups, bounded memory
HISTORY_REPLY_CHARS = 300       # each past reply is cut to this in the rewrite prompt
DRAFT_REASONING = "low"   # probe: medium made ~85 reasoning tokens vs ~5-12, and 2.4x the output
CHECK_REASONING = "low"

# The eval judge. It starts on the small model because that has its own daily budget;
# bench/judge_agreement.py decides whether its grades are good enough.
JUDGE_MODEL = CHECK_MODEL
QUESTION_MODEL = CHECK_MODEL    # drafts candidate eval questions (bench/draft_questions.py)
JUDGE_MAX_TOKENS = 700    # hidden reasoning + a claim list of up to about ten claims
JUDGE_TIMEOUT_S = 30.0    # an offline job: no user is waiting, so it can be patient

JUDGE_RESERVE_TOKENS = 2_500   # room one judge call needs: 4 passages + the answer + its reply

# --- Evaluation runs (bench/run_eval.py) ----------------------------------------
EVAL_RETRIEVAL_K = 10             # retrieval is measured this deep, beyond what the answer prompt uses
EVAL_TOKENS_PER_ANSWER = 3_300    # measured on the large model: one full answer, redrafts included
EVAL_DAILY_TOKEN_CAP = 150_000    # stop a run here, safely below the 200K daily limit

CALL_TIMEOUT_S = 10.0     # measured p99 of a real draft call: 9.97 s (eval A+B, bench/admission_numbers.py)
RETRY_BACKOFF_S = 0.2     # base wait before retrying a 5xx / connection error
MAX_ATTEMPTS = 2          # per model call: the first try + one retry

# --- Deadlines (an assumption, not a measurement) ---------------
DEADLINE_S = {"lookup": 10.0, "reasoning": 20.0}

# --- Retrieval settings (Table 3) --------------------------------------------
# size = chunk size in tokens, k = pieces given to the model,
# fetch = pieces fetched before re-ranking, rerank = use the cross-encoder
SETTINGS = {
    "A": {"size": 300, "k": 4, "fetch": 4, "rerank": False},
    "B": {"size": 800, "k": 4, "fetch": 4, "rerank": False},
    "C": {"size": 300, "k": 2, "fetch": 2, "rerank": False},
    "D": {"size": 300, "k": 4, "fetch": 15, "rerank": True},
}
LEAN_SETTING = "C"         # the "weaker answer" under pressure is exactly setting C
ENGINES = ("plain", "graph")   # pipeline.py or graph.py (stage 2); same behaviour
DEFAULT_SETTING = "A"      # load runs use A: same answered count as B on the eval at ~2/3 the tokens

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_BLOCK = 500    # chunks embedded between saves to disk (a cut-off run resumes from the last save)
EMBED_BATCH = 16     # chunks per model call: small, to keep memory use low on a laptop
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
VECTOR_INDEX = "flat"       # FAISS exact search; "hnsw" = approximate (stage 3 measures both)
FUSION_CANDIDATES = 1000    # each method's top N goes into fusion. Chosen without labels (bench.retrieval_experiments
                            # fusion): the smallest N whose top 4 matches full fusion on every question text
HNSW_M = 32                 # graph links per vector: more = better recall, more memory
HNSW_EF_SEARCH = 64         # candidates explored per query: more = better recall, slower. Tuned on dev.
RRF_K = 60

# --- Sharded retrieval (stage 4a) ----------------------------------------------
SHARDS = 2           # set from free RAM: each shard process holds its slice (~100-200 MB)
INDEX_VERSION = 1    # shard folders live in data/shards/v<version>; a new version loads beside the old
HEDGE_AFTER_MS = 70   # measured p95 of one shard call over HTTP, n=400 (results/shards/hedging.jsonl, calibration)
HEDGE_BUDGET = 0.05   # at most this share of shard calls may be hedged: hedges add load ("The Tail at Scale")
EMBED_MAX_BATCH = 4     # measured (results/shards/batching.jsonl): best capacity on real questions, n=512 x 3 rounds;
                        # larger batches lose on this CPU because each batch is padded to its longest question
EMBED_CALL_TIMEOUT_S = 5.0   # PROVISIONAL: a worker's call to the embedding service; a batch takes ms
EMBED_MAX_WAIT_MS = 5   # not swept: "a few ms" (spec); on Windows it needs utils.fine_timer to mean 5 ms

# --- The distributed service (stage 4b) ------------------------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")   # Redis (bench/redis-local.conf) or bench.fake_redis
REDIS_PREFIX = "gs:"   # every key starts with this, so the service's keys are easy to find and clear
BREAKER_FAILURES = 5    # PROVISIONAL: failed model calls in a row before we stop calling (common default)
BREAKER_OPEN_S = 10.0   # PROVISIONAL: how long to stop before one trial call
CACHE_TTL_S = 3600      # PROVISIONAL: a cached answer lives an hour; a version flip retires it sooner
QUEUE_LIMIT = 200       # PROVISIONAL: jobs waiting + running; 4c sets it from measured worker throughput
                        # (Little's law: limit = throughput x the longest wait worth queueing for)
CLAIM_IDLE_MS = 30_000  # a job unacknowledged this long belongs to a dead worker: above the longest
                        # deadline (20 s) so a slow but live worker keeps its job
MAX_DELIVERIES = 3      # a job that killed this many workers is answered with an error, not retried
RESULT_TTL_S = 300      # replies wait this long for their API worker
USER_MAX_IN_FLIGHT = 3  # PROVISIONAL: a user's requests queued or running at once (fairness)
USER_SLOT_TTL_S = 120   # an in-flight entry older than this was lost with a dead API worker
QUEUE_RETRY_S = 5       # PROVISIONAL: "try again in" for a full queue or a user at their cap
REPLY_GRACE_S = 2.0     # the API waits the deadline plus this for the reply to come back
WORKER_CONCURRENCY = 8  # PROVISIONAL: jobs one answer worker runs at once (they mostly wait on I/O)
WORKER_BLOCK_MS = 1000  # an idle worker loop waits this long for a job before checking for stop

# --- Load and capacity (stage 4c) ---------------------------------------------------
LOAD_REDIS_URL = "redis://127.0.0.1:6379/1"   # load runs use database 1, wiped at each start; 0 is left alone
REDIS_SERVER = ROOT / "tools" / "redis" / "Redis-8.12.1-Windows-x64-msys2" / "redis-server.exe"
REDIS_CONF = "bench/redis-local.conf"   # relative to ROOT: the MSYS2 build reads it from its working dir
API_PORT = 8000
STANDIN_PORT = 8090
EMBED_PORT = 8095       # shards start at bench.cluster.BASE_PORT (8100)
LOAD_RESERVE_MB = 300   # RAM left free for Windows and this session while a stack runs
LOAD_MIN_FREE_MB = 1200 # below this no stack starts: even the smallest one would push Windows into
                        # trimming memory, which skews every measurement (and the reaper may kill it)
LOAD_MIN_REPLICAS = 2   # a replica kill needs a surviving replica
LOAD_MIN_WORKERS = 2    # a worker kill needs a surviving worker to claim its jobs
LOAD_MAX_WORKERS = 4    # one laptop: more workers only share the same cores
STACK_START_TIMEOUT_S = 180   # workers and shards load models and indexes on start
LOAD_BASE_RATE = 1.0    # PROVISIONAL: requests per second that scenarios scale from; the ramp sets it
LOAD_START_DELAY_S = 1.0   # the schedule starts this long after the client is ready
LOAD_USERS = 20         # light users; one more, "heavy", sends LOAD_HEAVY_SHARE of all requests
LOAD_HEAVY_SHARE = 0.3  # enough to hit the per-user cap and show fairness
LOAD_MAX_SEND_LAG_MS = 50   # a run whose generator sent 1% of requests later than this is invalid
RAMP_START_RATE = 0.25  # requests per second in the ramp's first step; each step doubles it
RAMP_MAX_RATE = 16.0    # far past what one laptop serves: the ramp stops at its first failed step
RAMP_STEP_S = 60        # long enough for a queue to show whether it is growing
RAMP_USERS = 1000       # the ramp spreads load thin so the per-user cap never binds: it measures capacity, not fairness
RAMP_MAX_FAIL_SHARE = 0.01   # a sustained step rejects or loses at most 1% of requests
RAMP_QUEUE_GROWTH = 1.5      # queue wait in a step's second half at most this times its first half...
RAMP_QUEUE_FLOOR_MS = 500    # ...unless it is still under this: small waits are noise, not a trend
AUTOSCALE_TICK_S = 5          # how often the simulated autoscaler looks
AUTOSCALE_COOLDOWN_S = 30     # at least this long between two scale-downs (scale-up is never held back)
AUTOSCALE_TARGET_WAIT_S = 2.0 # queue rule: add a worker when the queue per worker takes longer to clear
AUTOSCALE_CPU_HIGH = 0.7      # CPU rule: add above 70% of a core, the usual Kubernetes autoscaler target
AUTOSCALE_CPU_LOW = 0.3       # ...remove below 30%
AUTOSCALE_MAX_WORKERS = 16

# Refusal thresholds for the decide step, tuned on a dev set with three papers; retune on the dev split.
# Kept loose on purpose: on-topic but unanswerable questions score as high as answerable
# ones (0.78 vs 0.72 cosine), so this only stops clearly unrelated questions (~0.45).
# The real refusing is done by NOT_IN_PAPERS and the check.
MIN_COSINE = 0.60
MIN_RERANK = -5.0

SEARCH_TIMEOUT_S = 5.0     # the retrieval tool's own timeout (re-ranking alone takes ~2.5 s on this laptop)

# --- Admission: MEASURED on the real eval, setting A (bench/admission_numbers.py) ---
# Tokens one request's first round (draft + check) needs on each model, p90.
# "lean" (setting C, 2 pieces) was not measured yet: estimated at ~70% of full.
RESERVE_TOKENS = {
    "full": {DRAFT_MODEL: 1_900, CHECK_MODEL: 1_850},
    "lean": {DRAFT_MODEL: 1_350, CHECK_MODEL: 1_300},
}
# Extra tokens a redraft needs (one more draft + one more check), p90.
REDRAFT_TOKENS = {DRAFT_MODEL: 2_100, CHECK_MODEL: 1_850}
# Expected seconds of work once a request starts, p90 (draft p90 1.34 s + check p90 1.30 s + search).
SERVICE_P90_S = {"full": 3.0, "lean": 2.5}
# Seconds a step needs at the slow end; a step is skipped if less time than this is left.
STEP_P90_S = {"draft": 1.4, "check": 1.3}
# New arrivals see this many fewer tokens, so redrafts/retries of requests already
# in flight get served first.
ARRIVAL_HEADROOM_TOKENS = 1_000

# --- Pricing for "cost per 1,000 answers" (Groq's published paid prices, $ per 1M tokens)
PRICE_PER_M = {
    DRAFT_MODEL: {"in": 0.15, "out": 0.60},
    CHECK_MODEL: {"in": 0.075, "out": 0.30},
}
