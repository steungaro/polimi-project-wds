"""A small client for the Gemini API, used with the open Gemma models.

The key is read from the environment (GEMINI_API_KEY) or from the file .env at the project root,
which git ignores. Never put a key in the code or in a commit. Keys of other projects (each person
of the team has their own quota) can be added as GEMINI_API_KEY_2, GEMINI_API_KEY_3...; then each
request goes to the key with the most room in its last minute. GEMINI_KEY_SLOTS="1,2" limits a
process to some of them (two processes can share the keys without sharing a quota).

The free tier allows Gemma 4 about 30 requests and 16,000 tokens per minute per project: generate()
keeps a count of the tokens sent with each key in the last minute and waits when the next request
would go over it.
Gemma is often overloaded (HTTP 503 "high demand"): each request is retried with growing waits,
moving to the next model of the list when one keeps failing.
"""

import json
import logging
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

import requests

log = logging.getLogger("llm")

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MODELS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it"]
TOKENS_PER_MINUTE = 15000  # a little under the free tier's 16,000
ENV = Path(__file__).resolve().parents[2] / ".env"


KEY_NAME = re.compile(r"GEMINI_API_KEY(?:_(\d+))?$")


def api_keys() -> list[str]:
    """GEMINI_API_KEY, GEMINI_API_KEY_2, ... from the environment or from .env (the environment
    wins), in that order; only those of GEMINI_KEY_SLOTS ("1,3") when it is set."""
    found = {}
    if ENV.exists():
        for line in ENV.read_text().splitlines():
            name, _, value = line.partition("=")
            if KEY_NAME.match(name.strip()) and value.strip():
                found[name.strip()] = value.strip()
    found.update({k: v for k, v in os.environ.items() if KEY_NAME.match(k) and v})
    keys = [found[n] for n in sorted(found, key=lambda name: int(KEY_NAME.match(name).group(1) or 1))]
    slots = os.environ.get("GEMINI_KEY_SLOTS")
    if slots:
        keys = [k for i, k in enumerate(keys, 1) if str(i) in slots.replace(" ", "").split(",")]
    if not keys:
        raise SystemExit("no Gemini API key: set GEMINI_API_KEY or write GEMINI_API_KEY=... in .env")
    return list(dict.fromkeys(keys))


def api_key() -> str:
    return api_keys()[0]


class Budget:
    """Tokens sent in the last minute, shared by all requests of the process."""

    def __init__(self, per_minute: int):
        self.per_minute, self.sent, self.lock = per_minute, deque(), threading.Lock()

    def wait(self, tokens: int) -> None:
        while True:
            with self.lock:
                now = time.time()
                while self.sent and now - self.sent[0][0] > 60:
                    self.sent.popleft()
                used = sum(n for _, n in self.sent)
                if used + tokens <= self.per_minute or not self.sent:
                    self.sent.append((now, tokens))
                    return
                pause = 60 - (now - self.sent[0][0]) + 0.5
            log.info("token budget: waiting %.0f s", pause)
            time.sleep(pause)

    def fill(self) -> None:
        """The limit was reached anyway (HTTP 429): count this minute as full."""
        with self.lock:
            self.sent.append((time.time(), self.per_minute))

    def used(self) -> int:
        with self.lock:
            now = time.time()
            return sum(n for t, n in self.sent if now - t <= 60)

    def correct(self, estimated: int, actual: int) -> None:
        with self.lock:
            for i in range(len(self.sent) - 1, -1, -1):
                if self.sent[i][1] == estimated:
                    self.sent[i] = (self.sent[i][0], actual)
                    break


BUDGETS: dict[str, Budget] = {}


def pick_key() -> tuple[str, Budget]:
    """The key with the most room in its last minute, and its budget."""
    keys = api_keys()
    for k in keys:
        BUDGETS.setdefault(k, Budget(TOKENS_PER_MINUTE))
    key = min(keys, key=lambda k: BUDGETS[k].used())
    return key, BUDGETS[key]


class LLMError(RuntimeError):
    pass


def generate(prompt: str, system: str | None = None, json_output: bool = False, models: list[str] | None = None,
             temperature: float = 0.2, max_tokens: int = 4096, thinking: str | None = "minimal", attempts: int = 4,
             timeout: int = 180) -> dict:
    """One answer: {"text", "model", "seconds", "usage"}. Thinking parts are dropped.

    thinking: "minimal" skips Gemma's reasoning step (an answer in seconds instead of half a minute or
    more, and no output tokens spent on it); None leaves the model's default, which reasons first."""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_output:
        body["generationConfig"]["responseMimeType"] = "application/json"
    if thinking:
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": thinking}
    estimate = (len(prompt) + len(system or "")) // 3 + max_tokens // 4
    t0, errors = time.perf_counter(), []
    for model in models or MODELS:
        for attempt in range(attempts):
            key, budget = pick_key()
            budget.wait(estimate)
            try:
                r = requests.post(URL.format(model=model), headers={"x-goog-api-key": key}, json=body, timeout=timeout)
            except requests.RequestException as e:
                errors.append(f"{model}: {e}")
                time.sleep(2 ** attempt)
                continue
            if r.ok:
                j = r.json()
                usage = j.get("usageMetadata", {})
                budget.correct(estimate, usage.get("totalTokenCount", estimate))
                cand = (j.get("candidates") or [{}])[0]
                parts = cand.get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                if not text:
                    errors.append(f"{model}: empty answer ({cand.get('finishReason')})")
                    break
                return {"text": text, "model": model, "seconds": round(time.perf_counter() - t0, 1), "usage": usage}
            msg = r.text[:200]
            try:
                msg = r.json()["error"]["message"][:200]
            except (ValueError, KeyError):
                pass
            errors.append(f"{model}: {r.status_code} {msg}")
            if r.status_code == 429:  # this key's per-minute limit: count it as full, or wait as told
                budget.fill()
                if len(api_keys()) == 1:
                    m = re.search(r"retry in ([\d.]+)s", r.text)
                    time.sleep(float(m.group(1)) + 1 if m else 60)
            elif r.status_code in (500, 502, 503, 504):
                time.sleep(min(5 * 2 ** attempt, 40))
            else:
                break  # a bad request will not get better
        log.warning("%s failed, trying the next model", model)
    raise LLMError("; ".join(errors[-4:]))


def parse_json(text: str) -> dict:
    """The JSON object in a model's answer (with or without ``` fences)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise LLMError(f"no JSON in the answer: {text[:200]}")
    return json.loads(m.group(0))
