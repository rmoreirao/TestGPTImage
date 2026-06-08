import time
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from openai import OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

endpoint = "https://foundry-aif-z335k2fzca4xm.services.ai.azure.com/openai/v1"
deployment_name = "gpt-image-2"
token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://ai.azure.com/.default")

client = OpenAI(
    base_url=endpoint,
    api_key=token_provider,
    max_retries=0,   # don't let the SDK retry 429s (would push us past the deadline)
    timeout=30.0,    # cap any single request
)

DURATION_SECONDS = 3 * 60
CONCURRENCY = 3  # parallel in-flight requests
SLEEP_BETWEEN_CALLS = 5  # seconds each worker waits after each call

lock = threading.Lock()
counter = {"n": 0}
success = 0
errors = Counter()
start = time.time()

def now():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]

def call_once():
    global success
    with lock:
        counter["n"] += 1
        idx = counter["n"]
    t0 = time.time()
    ts_start = now()
    try:
        r = client.images.with_raw_response.generate(
            model=deployment_name,
            prompt="a small black dot on a white background",
            n=1,
            size="1024x1024",
            quality="low",
        )
        elapsed = time.time() - t0
        status = r.status_code
        limit = r.headers.get("x-ratelimit-limit-requests")
        remaining = r.headers.get("x-ratelimit-remaining-requests")
        print(f"[{idx}] start={ts_start} end={now()} dur={elapsed:5.2f}s "
              f"status={status} limit={limit} remaining={remaining}")
        with lock:
            if 200 <= status < 300:
                success += 1
            else:
                errors[status] += 1
    except Exception as e:
        elapsed = time.time() - t0
        resp = getattr(e, "response", None)
        status = getattr(e, "status_code", None) or getattr(resp, "status_code", "EXC")
        headers = getattr(resp, "headers", {}) or {}
        limit = headers.get("x-ratelimit-limit-requests")
        remaining = headers.get("x-ratelimit-remaining-requests")
        print(f"[{idx}] start={ts_start} end={now()} dur={elapsed:5.2f}s "
              f"status={status} limit={limit} remaining={remaining} err={type(e).__name__}")
        with lock:
            errors[status] += 1

def worker():
    while time.time() - start < DURATION_SECONDS:
        call_once()
        # sleep but wake early if the deadline passes
        slept = 0.0
        while slept < SLEEP_BETWEEN_CALLS and time.time() - start < DURATION_SECONDS:
            time.sleep(0.1)
            slept += 0.1

print(f"Starting at {now()} | concurrency={CONCURRENCY} | duration={DURATION_SECONDS}s")
pool = ThreadPoolExecutor(max_workers=CONCURRENCY)
for _ in range(CONCURRENCY):
    pool.submit(worker)

# Hard stop: wait exactly DURATION_SECONDS, then stop accepting new submissions
# and don't wait for in-flight requests to finish.
remaining = DURATION_SECONDS - (time.time() - start)
if remaining > 0:
    time.sleep(remaining)
pool.shutdown(wait=False, cancel_futures=True)

print("\n===== Summary =====")
print(f"Duration:      {time.time() - start:.1f}s")
print(f"Total calls:   {counter['n']}")
print(f"Success calls: {success}")
print(f"Failed calls:  {sum(errors.values())}")
for code, count in sorted(errors.items(), key=lambda x: str(x[0])):
    print(f"  {code}: {count}")
