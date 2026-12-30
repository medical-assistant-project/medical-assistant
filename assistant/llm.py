"""Talks to the language models.

Order for text:   Groq (chosen model) -> Groq (other model) -> Ollama -> NoLLM error
Order for images: Gemini Flash -> Gemini Flash-Lite -> NoLLM error
When NoLLM is raised, each agent uses its own simple rules, so the app never crashes.
"""
import base64
import hashlib
import json
import re
import time

import requests

from . import config, metrics

USE_CACHE = True      # evaluate.py turns this off so that time and tokens are real


class NoLLM(Exception):
    """No language model could answer."""


def http(method, url, **kw):
    """One HTTP request with retries. Waits when the free tier says 'slow down' (429)."""
    kw.setdefault("timeout", 60)
    error = "no attempt made"
    for attempt in range(config.MAX_RETRIES):
        delay = 2 ** attempt
        try:
            r = requests.request(method, url, **kw)
            if r.status_code < 400:
                return r
            error = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (408, 429, 500, 502, 503, 504):
                break                          # wrong key, wrong model name...: retrying won't help
            try:
                delay = float(r.headers.get("retry-after", delay))
            except ValueError:
                pass
            if delay > config.MAX_WAIT:
                error = "daily free limit reached"
                break
        except requests.ConnectionError:
            error = "could not connect"
        except requests.RequestException as e:
            error = type(e).__name__
        if attempt < config.MAX_RETRIES - 1:
            t = time.perf_counter()
            time.sleep(delay)
            metrics.current().add_wait(time.perf_counter() - t)
    raise RuntimeError(error)


# ---------- small file cache ----------
def _cache_file(payload):
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]
    return config.CACHE / f"{key}.json"


def cached(payload, call):
    """Return the saved answer for the same payload, otherwise call and save it."""
    path = _cache_file(payload)
    if USE_CACHE and path.exists():
        return json.loads(path.read_text(encoding="utf-8")), True
    answer = call()
    config.CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(answer), encoding="utf-8")
    return answer, False


def parse_json(text):
    """Models sometimes add words around the JSON, so take the outer { ... }."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError("no JSON in the answer")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")
    return data


# ---------- text models ----------
def ollama_running():
    try:
        return requests.get(config.OLLAMA_URL + "/api/tags", timeout=0.5).ok
    except requests.RequestException:
        return False


def _providers(level):
    key = config.env("GROQ_API_KEY")
    if key:
        other = "fast" if level == "strong" else "strong"
        for name in (level, other):
            yield "groq", config.GROQ_URL, config.GROQ_MODELS[name], {"Authorization": f"Bearer {key}"}
    if ollama_running():
        yield "ollama", config.OLLAMA_URL + "/v1/chat/completions", config.OLLAMA_MODEL, {}


def chat(messages, level="fast", tools=None, want_json=False, check=None):
    """Send a chat request. Returns the assistant message (a dict).

    check: optional function that raises an error if the answer is not usable;
    the next model is then tried.
    """
    problems = []
    for provider, url, model, headers in _providers(level):
        body = {"model": model, "messages": messages, "temperature": 0.1, "max_tokens": 2000}
        if provider == "groq":
            body["reasoning_effort"] = "low"
        if tools:
            body["tools"] = tools
        if want_json:
            body["response_format"] = {"type": "json_object"}
        try:
            data, was_cached = cached(
                {"url": url, "body": body},
                lambda: http("POST", url, headers=headers, json=body,
                             timeout=180 if provider == "ollama" else 60).json())
            use = data.get("usage") or {}
            metrics.current().add_llm(provider, model, use.get("prompt_tokens", 0),
                                      use.get("completion_tokens", 0), was_cached)
            message = data["choices"][0]["message"]
            if check:
                check(message)
            return message
        except Exception as e:
            problems.append(f"{model}: {e}")
            metrics.current().add_fallback(f"{model} failed ({str(e)[:90]})")
    raise NoLLM("; ".join(problems) or "no Groq key and Ollama is not running")


def ask_json(system, user, level="fast"):
    """Ask a question and get a Python dict back."""
    message = chat([{"role": "system", "content": system + " Answer with one JSON object only."},
                    {"role": "user", "content": user}],
                   level=level, want_json=True, check=lambda m: parse_json(m.get("content")))
    return parse_json(message["content"])


# ---------- image model ----------
def ask_gemini(prompt, png_bytes):
    key = config.env("GEMINI_API_KEY")
    if not key:
        raise NoLLM("no Gemini key")
    body = {"contents": [{"parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/png",
                                 "data": base64.b64encode(png_bytes).decode()}}]}],
            "generationConfig": {"responseMimeType": "application/json"}}
    problems = []
    for model in config.GEMINI_MODELS:
        url = config.GEMINI_URL.format(model=model)
        try:
            data, was_cached = cached(
                {"url": url, "body": body},
                lambda: http("POST", url, headers={"x-goog-api-key": key}, json=body, timeout=90).json())
            use = data.get("usageMetadata") or {}
            metrics.current().add_llm(
                "gemini", model, use.get("promptTokenCount", 0),
                use.get("candidatesTokenCount", 0) + use.get("thoughtsTokenCount", 0), was_cached)
            parts = data["candidates"][0]["content"]["parts"]
            return parse_json("".join(p.get("text", "") for p in parts if not p.get("thought")))
        except Exception as e:
            problems.append(f"{model}: {e}")
            metrics.current().add_fallback(f"{model} failed ({str(e)[:90]})")
    raise NoLLM("; ".join(problems))
