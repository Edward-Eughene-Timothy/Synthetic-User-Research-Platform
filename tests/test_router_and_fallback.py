from src.config import Settings
from src.llm_router import LLMRouter
from src.schemas import InterviewTurn


def test_router_falls_back_gemini_to_groq_to_ollama(monkeypatch):
    settings = Settings(
        gemini_api_key="fake-gemini",
        groq_api_key="fake-groq",
        ollama_local_model="gemma3:4b",
        ollama_num_ctx=2048,
    )
    router = LLMRouter(settings=settings)
    assert router.is_agentic_available() is True

    calls = []

    def fake_invoke(self, provider, system_prompt, user_prompt, response_model, max_tokens, temperature):
        calls.append(provider)
        if provider in ("gemini", "groq"):
            raise RuntimeError("429 quota exceeded")
        return (
            '{"question":"test","answer":"Local Gemma answer","sentiment":"Neutral","polarity_score":0.1,"adoption_score":62}',
            50,
            25,
            12.0,
            "gemma3:4b",
        )

    monkeypatch.setattr(LLMRouter, "_invoke_provider", fake_invoke)

    res = router.generate(
        system_prompt="Persona card",
        user_prompt="What do you think?",
        response_model=InterviewTurn,
        max_tokens=200,
    )

    assert calls == ["gemini", "groq", "ollama"]
    assert res.provider == "ollama"
    assert res.mode == "single_task"
    assert res.parsed.answer == "Local Gemma answer"
    # Cloud tiers marked exhausted so local single-task mode takes over
    assert router.is_agentic_available() is False


def test_router_passes_kv_cache_bounds_to_ollama(monkeypatch):
    settings = Settings(
        gemini_api_key=None,
        groq_api_key=None,
        ollama_local_model="gemma3:4b",
        ollama_num_ctx=2048,
    )
    router = LLMRouter(settings=settings)
    assert router.is_agentic_available() is False

    captured = {}

    class FakeClient:
        def __init__(self, host=None, timeout=None):
            captured["host"] = host

        def chat(self, **kwargs):
            captured["kwargs"] = kwargs
            return {
                "prompt_eval_count": 30,
                "eval_count": 15,
                "message": {"content": '{"question":"q","answer":"ok","sentiment":"Positive","polarity_score":0.6,"adoption_score":80}'},
            }

    import ollama

    monkeypatch.setattr(ollama, "Client", FakeClient)

    res = router.generate(
        system_prompt="sys",
        user_prompt="usr",
        response_model=InterviewTurn,
        max_tokens=180,
        forced_provider="ollama",
    )

    assert res.mode == "single_task"
    assert captured["kwargs"]["options"]["num_ctx"] == 2048
    assert captured["kwargs"]["options"]["num_predict"] == 180
    assert captured["kwargs"]["model"] == "gemma3:4b"
