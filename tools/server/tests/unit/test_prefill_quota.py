import threading
import time
import pytest
from utils import *

server = ServerPreset.tinyllama2()

N_PROMPT = 120
N_BATCH = 32


def make_prompt(seed: int, n: int = N_PROMPT):
    return [10 + (i * seed + seed) % 200 for i in range(n)]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_gpu_layer = 0
    server.no_op_offload = True
    server.n_slots = 2
    server.n_ctx = 1024
    server.n_batch = N_BATCH
    server.n_ubatch = N_BATCH
    server.n_predict = 1
    server.temperature = 0.0
    yield


def progress_events(prompt, **kwargs):
    events = []
    chunks = server.make_stream_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": 1,
        "stream": True,
        "return_progress": True,
        "cache_prompt": False,
        **kwargs,
    })
    for chunk in chunks:
        if "prompt_progress" in chunk:
            events.append(chunk["prompt_progress"])
    return events


# with no slot generating, the quota does not limit the prompt batch
def test_quota_ignored_without_generating(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_PREFILL_QUOTA", "8")
    server.start()
    events = progress_events(make_prompt(3))
    assert events[0]["processed"] == 0
    assert events[-1]["processed"] == N_PROMPT
    assert len(events) == 1 + (N_PROMPT + N_BATCH - 1) // N_BATCH


# while a slot generates, the quota limits the prompt tokens per batch
def test_quota_limits_prefill_while_generating(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_PREFILL_QUOTA", "8")
    server.start()

    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": "A",
        "n_predict": 400,
        "ignore_eos": True,
        "stream": True,
        "cache_prompt": False,
    })
    next(stream)
    try:
        events = progress_events(make_prompt(5))
    finally:
        stream.close()

    assert events[-1]["processed"] == N_PROMPT
    assert len(events) == 1 + (N_PROMPT + 8 - 1) // 8


# the quota does not change the answer
def test_quota_keeps_result(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_PREFILL_QUOTA", "8")
    server.start()
    prompt = make_prompt(7)

    ref = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": 8,
        "cache_prompt": False,
        "return_tokens": True,
    })
    assert ref.status_code == 200

    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": "A",
        "n_predict": 400,
        "ignore_eos": True,
        "stream": True,
        "cache_prompt": False,
    })
    next(stream)
    try:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 8,
            "cache_prompt": False,
            "return_tokens": True,
        })
    finally:
        stream.close()
    assert res.status_code == 200
    assert res.body["tokens"] == ref.body["tokens"]


# with two prompts waiting, the quota rotates the start slot so both make progress
def test_quota_round_robin(monkeypatch):
    global server
    server.n_slots = 3
    server.n_ctx = 1536
    monkeypatch.setenv("LLAMA_ARG_PREFILL_QUOTA", "1")
    server.start()

    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": "A",
        "n_predict": 400,
        "ignore_eos": True,
        "stream": True,
        "cache_prompt": False,
    })
    next(stream)

    events = {}
    errors = []

    def run(name, prompt):
        try:
            events[name] = progress_events(prompt)
        except Exception as e:
            errors.append((name, str(e)))

    threads = [
        threading.Thread(target=run, args=("a", make_prompt(3))),
        threading.Thread(target=run, args=("b", make_prompt(5))),
    ]
    for t in threads:
        t.start()
    time.sleep(0.05)
    for t in threads:
        t.join()
    stream.close()

    assert not errors
    assert events["a"][-1]["processed"] == N_PROMPT
    assert events["b"][-1]["processed"] == N_PROMPT
    # one token per batch: a slot that never gets the turn would stay at 0 until the other ends
    assert len(events["a"]) > 1 + (N_PROMPT + N_BATCH - 1) // N_BATCH
    assert len(events["b"]) > 1 + (N_PROMPT + N_BATCH - 1) // N_BATCH
    # both prompts advance before either finishes
    first_a = next(e["processed"] for e in events["a"] if e["processed"] > 0)
    first_b = next(e["processed"] for e in events["b"] if e["processed"] > 0)
    assert first_a < N_PROMPT and first_b < N_PROMPT
