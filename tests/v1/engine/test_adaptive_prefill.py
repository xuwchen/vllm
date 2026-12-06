# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm import envs
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.engine.core import EngineCore


def test_adaptive_prefill_releases_sparse_full_and_expired_queues(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_PREFILL_MERGE_MIN_REQS", 4)
    monkeypatch.setattr(envs, "VLLM_PREFILL_MERGE_MAX_WAIT_MS", 170)
    monkeypatch.setattr(envs, "VLLM_PREFILL_MERGE_ADAPTIVE", True)
    now = 100.0
    monkeypatch.setattr("vllm.v1.engine.core.time.time", lambda: now)
    core = EngineCore.__new__(EngineCore)
    waiting = FCFSRequestQueue()
    skipped = FCFSRequestQueue()
    core.scheduler = SimpleNamespace(waiting=waiting, skipped_waiting=skipped)

    assert not core._should_throttle_prefills()
    waiting.add_request(SimpleNamespace(arrival_time=now))
    assert not core._should_throttle_prefills()

    now += 0.05
    skipped.add_request(SimpleNamespace(arrival_time=now))
    assert core._should_throttle_prefills()
    assert core._should_throttle_prefills()

    for queue in (waiting, skipped):
        now += 0.01
        queue.add_request(SimpleNamespace(arrival_time=now))
    assert not core._should_throttle_prefills()

    skipped.clear()
    now = 100.18
    assert not core._should_throttle_prefills()
    waiting.clear()
    now += 10.0
    waiting.add_request(SimpleNamespace(arrival_time=now))
    assert not core._should_throttle_prefills()
