"""A small client for the Gemini API: the open Gemma models, and Gemini Decision 1 (decide()).

The key is read from the environment (GEMINI_API_KEY) or from the file .env at the project root,
which git ignores. Never put the key in the code or in a commit.

The free tier allows Gemma 4 about 30 requests and 16,000 tokens per minute: generate() keeps a
count of the tokens sent in the last minute and waits when the next request would go over it.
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


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key and ENV.exists():
        for line in ENV.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("no Gemini API key: set GEMINI_API_KEY or write GEMINI_API_KEY=... in .env")
    return key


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

    def correct(self, estimated: int, actual: int) -> None:
        with self.lock:
            for i in range(len(self.sent) - 1, -1, -1):
                if self.sent[i][1] == estimated:
                    self.sent[i] = (self.sent[i][0], actual)
                    break


BUDGET = Budget(TOKENS_PER_MINUTE)


class LLMError(RuntimeError):
    pass


def generate(prompt: str, system: str | None = None, json_output: bool = False, models: list[str] | None = None,
             temperature: float = 0.2, max_tokens: int = 4096, thinking: str | None = "minimal", attempts: int = 4,
             timeout: int = 180) -> dict:
    """One answer: {"text", "model", "seconds", "usage"}. Thinking parts are dropped.

    thinking: "minimal" skips Gemma's reasoning step (an answer in seconds instead of half a minute or
    more, and no output tokens spent on it); None leaves the model's default, which reasons first."""
    key = api_key()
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
            BUDGET.wait(estimate)
            try:
                r = requests.post(URL.format(model=model), headers={"x-goog-api-key": key}, json=body, timeout=timeout)
            except requests.RequestException as e:
                errors.append(f"{model}: {e}")
                time.sleep(2 ** attempt)
                continue
            if r.ok:
                j = r.json()
                usage = j.get("usageMetadata", {})
                BUDGET.correct(estimate, usage.get("totalTokenCount", estimate))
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
            if r.status_code == 429:  # per-minute limit: wait as told, or a minute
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


# ------------------------------------------------------------ Gemini Decision 1

DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DECISION_MODEL = "gemini-decision-1"
DECISION_BUDGET = Budget(45000)  # a little under the free tier's 50,000 tokens a minute


def decide(input_text: str, questions: dict, attempts: int = 4, timeout: int = 60) -> dict:
    """Gemini Decision 1: calibrated answers to many questions on one shared input, in one pass.

    questions: {key: {"type": "noul" | "choice" | "score", "instructions": ..., "criteria": ...}}
    ("noul" is yes/no; "choice" has criteria {option: description}). Returns {"answers", "usage",
    "seconds"}: for each key the probability of yes ("noul") or the chosen option with the
    probability of each ("choice", "probabilities"). It gives no explanation."""
    key = api_key()
    body = {"model": DECISION_MODEL, "input": input_text, "questions": questions}
    estimate = (len(input_text) + len(json.dumps(questions))) // 3
    t0, errors = time.perf_counter(), []
    for attempt in range(attempts):
        DECISION_BUDGET.wait(estimate)
        try:
            r = requests.post(DECISIONS_URL, headers={"x-goog-api-key": key}, json=body, timeout=timeout)
        except requests.RequestException as e:
            errors.append(str(e))
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            out = r.json()
            DECISION_BUDGET.correct(estimate, int(out.get("usage", {}).get("total_input_tokens", estimate)))
            out["seconds"] = round(time.perf_counter() - t0, 2)
            return out
        errors.append(f"{r.status_code} {r.text[:200]}")
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * 2 ** attempt)
            continue
        break
    raise LLMError(f"{DECISION_MODEL}: " + " | ".join(errors[-2:]))
