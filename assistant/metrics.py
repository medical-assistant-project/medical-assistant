"""Counts tokens, tool calls and time for one run.

A context variable gives every run its own counter, even though LangGraph
runs some agents in parallel threads.
"""
import contextvars
import functools
import threading
import time


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.start = time.perf_counter()
        self.tokens_in = self.tokens_out = 0
        self.wait_seconds = 0.0      # time spent waiting for free-tier rate limits
        self.llm_calls, self.tool_calls = [], []
        self.fallbacks = []

    def add_llm(self, provider, model, tokens_in, tokens_out, cached=False):
        with self.lock:
            self.llm_calls.append({"provider": provider, "model": model, "cached": cached})
            if not cached:
                self.tokens_in += tokens_in
                self.tokens_out += tokens_out

    def add_tool(self, name, ok, note=""):
        with self.lock:
            self.tool_calls.append({"tool": name, "ok": ok, "note": note})

    def add_fallback(self, text):
        with self.lock:
            self.fallbacks.append(text)

    def add_wait(self, seconds):
        with self.lock:
            self.wait_seconds += seconds

    def summary(self):
        total = time.perf_counter() - self.start
        ok = sum(t["ok"] for t in self.tool_calls)
        return {
            "latency_s": round(max(total - self.wait_seconds, 0), 2),
            "rate_limit_wait_s": round(self.wait_seconds, 2),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_total": self.tokens_in + self.tokens_out,
            "llm_calls": len(self.llm_calls),
            "models": sorted({c["model"] for c in self.llm_calls}),
            "tool_calls": len(self.tool_calls),
            "tool_ok": ok,
            "tool_success_rate": round(ok / len(self.tool_calls), 3) if self.tool_calls else None,
            "fallbacks": list(self.fallbacks),
        }


_current = contextvars.ContextVar("metrics", default=None)


def new_run():
    m = Metrics()
    _current.set(m)
    return m


def current():
    return _current.get() or new_run()


def tool(name):
    """Decorator: records whether each tool call worked."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                current().add_tool(name, False, str(e)[:200])
                raise
            current().add_tool(name, True)
            return result
        return inner
    return wrap
