from types import SimpleNamespace

from finrisk import llm
from finrisk.narrator import LLMNarrator
from finrisk.schema import Metric


class FakeResponses:
    def create(self, **kw):
        assert kw["model"] and kw["input"]
        return SimpleNamespace(output_text="VaR is $1,000 [compute_var-aaaaaaaa].")


def test_openai_narrator_path(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    n = LLMNarrator()
    assert n.model == llm.DEFAULT_MODEL["openai"] or n.model
    n.llm.client = SimpleNamespace(responses=FakeResponses())
    m = [Metric(name="var_value", value=1000, unit="usd", source_call_id="compute_var-aaaaaaaa", confidence=1)]
    assert "1,000" in n.narrate("var", "What is the VaR?", m, {})


def test_missing_key_message(monkeypatch):
    for k in ("LLM_PROVIDER", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm, "load_env", lambda path=None: None)
    try:
        llm.provider()
        assert False
    except RuntimeError as e:
        assert ".env" in str(e)


class Err(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.status_code = code


def test_quota_raises_and_transient_retries(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    c = llm.LLM()
    seq = [Err(503, "overloaded"), SimpleNamespace(output_text="ok")]

    def create(**kw):
        x = seq.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    c.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert c.complete("hi") == "ok"

    def quota(**kw):
        raise Err(429, "Rate limit reached ... requests per day (RPD)")
    c.client = SimpleNamespace(responses=SimpleNamespace(create=quota))
    try:
        c.complete("hi")
        assert False
    except llm.QuotaExhausted:
        pass
