import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, get_args, get_origin

import httpx
from pydantic import BaseModel, ValidationError

from .config import DEFAULT_PRICING_PER_1M, Settings, get_settings
from .security import install_secret_log_filter, redact_secrets

install_secret_log_filter()
logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite",)
GROQ_FALLBACK_MODELS = ("qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b")


def _compact_type_hint(annotation: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return {k: _compact_type_hint(v.annotation) for k, v in annotation.model_fields.items()}
    if origin is list and args:
        return [_compact_type_hint(args[0])]
    if origin is Literal and args:
        return " | ".join(str(a) for a in args)
    if args:
        return " | ".join(str(_compact_type_hint(a)) for a in args if a is not type(None))
    return getattr(annotation, "__name__", str(annotation))


def _compact_schema_hint(model_cls: type[BaseModel]) -> str:
    """Build a recursive compact JSON example/schema hint (~75% smaller than full JSON Schema)."""
    spec = {fname: _compact_type_hint(finfo.annotation) for fname, finfo in model_cls.model_fields.items()}
    return json.dumps(spec, separators=(",", ":"))


def _provider_error_types() -> tuple[type[BaseException], ...]:
    """Return explicit SDK, HTTP, and validation error types to avoid blind catches."""
    err_types: list[type[BaseException]] = [
        OSError,
        TimeoutError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        ValidationError,
        httpx.HTTPError,
    ]
    try:
        from google.genai.errors import APIError

        err_types.append(APIError)
    except ImportError:
        pass
    try:
        from groq import GroqError

        err_types.append(GroqError)
    except ImportError:
        pass
    try:
        from ollama import RequestError, ResponseError

        err_types.extend([RequestError, ResponseError])
    except ImportError:
        pass
    return tuple(err_types)


@dataclass
class LLMCallResult:
    """Captured response plus token/latency telemetry for real benchmarking."""

    text: str
    parsed: Any | None
    provider: str
    model: str
    mode: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    retries: int = 0
    schema_valid_first_try: bool = True


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    obj_start, arr_start = cleaned.find("{"), cleaned.find("[")
    if arr_start != -1 and (obj_start == -1 or arr_start < obj_start):
        arr_end = cleaned.rfind("]")
        if arr_end > arr_start:
            return cleaned[arr_start : arr_end + 1]
    elif obj_start != -1:
        obj_end = cleaned.rfind("}")
        if obj_end > obj_start:
            return cleaned[obj_start : obj_end + 1]
    return cleaned


def _parse_with_repair[M: BaseModel](raw_text: str, response_model: type[M]) -> M:
    """Validate JSON against response_model, using local json_repair before spending extra tokens."""
    stripped = _strip_json_fences(raw_text)
    try:
        return response_model.model_validate_json(stripped)
    except (ValidationError, ValueError):
        from json_repair import repair_json

        repaired = repair_json(stripped, return_objects=True)
        # Handle cases where an LLM outputs a bare list for a single-list wrapper model
        if isinstance(repaired, list) and len(response_model.model_fields) == 1:
            only_field = next(iter(response_model.model_fields))
            repaired = {only_field: repaired}
        return response_model.model_validate(repaired)


def _strip_provider_prefix(model_name: str) -> str:
    return model_name.split("/", 1)[1] if "/" in model_name else model_name


def _is_hard_quota_or_auth_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    # Temporary per-minute TPM bursts ("try again in 5s") should trigger model rotation/fallback,
    # not permanently blacklist the whole provider for the session.
    if "try again in" in msg:
        return False
    markers = (
        "429",
        "quota",
        "rate limit",
        "resource_exhausted",
        "insufficient",
        "404",
        "not_found",
        "not found",
        "api key",
        "unauthorized",
        "401",
    )
    return any(m in msg for m in markers)


def _is_quota_or_transient_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return _is_hard_quota_or_auth_error(exc) or any(
        m in msg
        for m in ("token", "timeout", "timed out", "overloaded", "503", "unavailable", "connection")
    )


class LLMRouter:
    """Tiered router: Gemini (AI Studio) -> Groq Console -> Ollama (<6 GB single-task mode)."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.exhausted_providers: set[str] = set()
        self._consecutive_failures: dict[str, int] = {}
        self.last_provider_used: str | None = None
        self.last_mode: str = "single_task"
        self.telemetry: list[LLMCallResult] = []

    def reset_telemetry(self) -> None:
        self.telemetry = []

    def mark_exhausted(self, provider: str) -> None:
        self.exhausted_providers.add(provider)

    def available_cloud_provider(self) -> str | None:
        """Return active cloud provider ('gemini' or 'groq') if key exists and not exhausted."""
        if self.settings.gemini_api_key and "gemini" not in self.exhausted_providers:
            return "gemini"
        if self.settings.groq_api_key and "groq" not in self.exhausted_providers:
            return "groq"
        return None

    def is_agentic_available(self) -> bool:
        """Agentic CrewAI orchestration runs only on cloud tiers, never on <6 GB local models."""
        return self.available_cloud_provider() is not None

    def check_ollama_available(self) -> bool:
        """Return True if local Ollama server responds."""
        try:
            import ollama

            client = ollama.Client(host=self.settings.ollama_base_url, timeout=2.0)
            client.list()
            return True
        except (OSError, TimeoutError, httpx.HTTPError, RuntimeError, ValueError) as exc:
            logger.debug("Ollama availability check failed: %s", exc)
            return False

    def provider_status(self) -> dict[str, str]:
        """Snapshot of provider readiness for UI status indicators."""
        return {
            "gemini": (
                "Exhausted"
                if "gemini" in self.exhausted_providers
                else ("Configured" if self.settings.gemini_api_key else "No Key")
            ),
            "groq": (
                "Exhausted"
                if "groq" in self.exhausted_providers
                else ("Configured" if self.settings.groq_api_key else "No Key")
            ),
            "ollama": "Online" if self.check_ollama_available() else "Offline",
            "mode": "Agentic (CrewAI)" if self.is_agentic_available() else "Single-Task Local Fallback",
        }

    def get_crewai_llm(self):
        """Return a lean CrewAI BaseLLM backed directly by LLMRouter."""
        provider = self.available_cloud_provider()
        if provider is None:
            return None

        from crewai.llms.base_llm import BaseLLM

        router_ref = self
        active_provider = provider
        model_name = (
            self.settings.gemini_model if active_provider == "gemini" else self.settings.groq_model
        )

        class _RouterCrewLLM(BaseLLM):
            model: str = model_name
            provider: str = active_provider

            def supports_function_calling(self) -> bool:
                return False

            def call(
                self,
                messages,
                tools=None,
                callbacks=None,
                available_functions=None,
                from_task=None,
                from_agent=None,
                response_model=None,
            ):
                if isinstance(messages, str):
                    sys_msg, usr_msg = "You are a helpful research coordinator.", messages
                else:
                    sys_parts = [
                        str(m.get("content", ""))
                        for m in messages
                        if m.get("role") == "system"
                    ]
                    usr_parts = [
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in messages
                        if m.get("role") != "system"
                    ]
                    sys_msg = "\n".join(sys_parts) or "You are a helpful research coordinator."
                    usr_msg = "\n".join(usr_parts)

                res = router_ref.generate(
                    system_prompt=sys_msg[:800],
                    user_prompt=usr_msg[:1500],
                    response_model=response_model,
                    prefer_fast=False,
                    max_tokens=600,
                    temperature=0.35,
                    forced_provider=active_provider,
                )
                if res.parsed is not None:
                    return res.parsed.model_dump_json()
                return res.text

        return _RouterCrewLLM(model=model_name, provider=active_provider)

    def provider_order(self, prefer_fast: bool = False) -> list[str]:
        """Build ordered provider chain respecting exhausted providers."""
        cloud_order = ["groq", "gemini"] if prefer_fast else ["gemini", "groq"]
        order: list[str] = []
        for p in cloud_order:
            if p in self.exhausted_providers:
                continue
            has_key = (
                (p == "gemini" and bool(self.settings.gemini_api_key))
                or (p == "groq" and bool(self.settings.groq_api_key))
            )
            if has_key:
                order.append(p)
        if "ollama" not in self.exhausted_providers:
            order.append("ollama")
        return order

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T] | None = None,
        prefer_fast: bool = False,
        max_tokens: int = 450,
        temperature: float = 0.4,
        forced_provider: str | None = None,
    ) -> LLMCallResult:
        """Execute an LLM call with KV-friendly prefix ordering and automatic tier fallback."""
        providers = (
            [forced_provider]
            if forced_provider
            else self.provider_order(prefer_fast=prefer_fast)
        )
        if not providers:
            raise RuntimeError("No LLM providers configured or available.")

        errors: list[str] = []
        err_types = _provider_error_types()
        for provider in providers:
            try:
                res = self._call_with_schema_retry(
                    provider=provider,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                self._consecutive_failures[res.provider] = 0
                self.last_provider_used = res.provider
                self.last_mode = res.mode
                self.telemetry.append(res)
                return res
            except err_types as exc:
                safe_err = redact_secrets(str(exc))
                errors.append(f"{provider}: {safe_err}")
                logger.warning("Provider %s failed: %s", provider, safe_err)
                if forced_provider is None:
                    fails = self._consecutive_failures.get(provider, 0) + 1
                    self._consecutive_failures[provider] = fails
                    if _is_hard_quota_or_auth_error(exc) or (
                        _is_quota_or_transient_error(exc) and fails >= 3
                    ):
                        self.mark_exhausted(provider)
                continue

        raise RuntimeError(redact_secrets("All LLM providers failed: " + " | ".join(errors)))

    def _call_with_schema_retry(
        self,
        provider: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T] | None,
        max_tokens: int,
        temperature: float,
    ) -> LLMCallResult:
        schema_prompt = user_prompt
        if response_model is not None:
            hint = _compact_schema_hint(response_model)
            schema_prompt = (
                f"{user_prompt}\n\nReturn ONLY valid JSON with keys/types: {hint}"
            )

        raw_text, prompt_tok, comp_tok, latency_ms, model_name = self._invoke_provider(
            provider=provider,
            system_prompt=system_prompt,
            user_prompt=schema_prompt,
            response_model=response_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        mode = "single_task" if provider == "ollama" else "agentic"
        if response_model is None:
            return LLMCallResult(
                text=raw_text,
                parsed=None,
                provider=provider,
                model=model_name,
                mode=mode,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=latency_ms,
            )

        try:
            parsed = _parse_with_repair(raw_text, response_model)
            return LLMCallResult(
                text=raw_text,
                parsed=parsed,
                provider=provider,
                model=model_name,
                mode=mode,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=latency_ms,
                retries=0,
                schema_valid_first_try=True,
            )
        except (ValidationError, ValueError) as first_err:
            if not raw_text.strip():
                raise RuntimeError(f"Empty response from {provider} ({model_name}).") from first_err
            repair_prompt = (
                f"Fix this JSON to strictly match keys/types {_compact_schema_hint(response_model)}. "
                f"Error: {first_err}\nBroken output:\n{raw_text[:1000]}"
            )
            r_text, r_pt, r_ct, r_lat, model_name = self._invoke_provider(
                provider=provider,
                system_prompt="Return ONLY valid JSON.",
                user_prompt=repair_prompt,
                response_model=response_model,
                max_tokens=max_tokens,
                temperature=0.1,
            )
            parsed = _parse_with_repair(r_text, response_model)
            return LLMCallResult(
                text=r_text,
                parsed=parsed,
                provider=provider,
                model=model_name,
                mode=mode,
                prompt_tokens=prompt_tok + r_pt,
                completion_tokens=comp_tok + r_ct,
                latency_ms=latency_ms + r_lat,
                retries=1,
                schema_valid_first_try=False,
            )

    def _invoke_provider(
        self,
        provider: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T] | None,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int, float, str]:
        t0 = time.perf_counter()

        if provider == "gemini":
            from google import genai
            from google.genai import types
            from google.genai.errors import APIError

            primary = _strip_provider_prefix(self.settings.gemini_model)
            candidates = list(dict.fromkeys([primary, *GEMINI_FALLBACK_MODELS]))
            client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=25000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            cfg = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            if response_model is not None:
                cfg.response_mime_type = "application/json"

            last_exc: BaseException | None = None
            for model_id in candidates:
                try:
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=user_prompt,
                        config=cfg,
                    )
                    self.settings.gemini_model = f"gemini/{model_id}"
                    usage = getattr(resp, "usage_metadata", None)
                    prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    comp_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                    text = resp.text or ""
                    return text, prompt_tok, comp_tok, (time.perf_counter() - t0) * 1000, model_id
                except (APIError, httpx.HTTPError, TimeoutError, OSError) as exc:
                    last_exc = exc
                    err_low = str(exc).lower()
                    if any(code in err_low for code in ("404", "not_found", "503", "unavailable")):
                        continue
                    raise
            raise last_exc or RuntimeError("Gemini invocation failed")

        if provider == "groq":
            from groq import Groq, GroqError

            primary = _strip_provider_prefix(self.settings.groq_model)
            candidates = list(dict.fromkeys([primary, *GROQ_FALLBACK_MODELS]))
            # Disable SDK sleep retries so 429 immediately rotates to the next Groq model/tier
            client = Groq(api_key=self.settings.groq_api_key, max_retries=0)
            # Reasoning models on Groq need room for thoughts before emitting JSON
            eff_tokens = max(max_tokens, 1600) if response_model is not None else max_tokens

            last_exc = None
            for model_id in candidates:
                try:
                    resp = client.chat.completions.create(
                        model=model_id,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temperature,
                        max_tokens=eff_tokens,
                    )
                    self.settings.groq_model = f"groq/{model_id}"
                    usage = getattr(resp, "usage", None)
                    prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    text = resp.choices[0].message.content or ""
                    return text, prompt_tok, comp_tok, (time.perf_counter() - t0) * 1000, model_id
                except (GroqError, httpx.HTTPError, TimeoutError, OSError) as exc:
                    last_exc = exc
                    err_low = str(exc).lower()
                    if any(
                        c in err_low
                        for c in ("404", "model_not_found", "not found", "503", "429", "rate_limit")
                    ):
                        continue
                    raise
            raise last_exc or RuntimeError("Groq invocation failed")

        if provider == "ollama":
            import ollama
            from ollama import RequestError, ResponseError

            model_id = self.settings.ollama_local_model
            client = ollama.Client(host=self.settings.ollama_base_url, timeout=45.0)

            def _chat_with_model(target_model: str):
                kwargs: dict[str, Any] = {
                    "model": target_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "options": {
                        "num_ctx": self.settings.ollama_num_ctx,
                        "num_predict": max_tokens,
                        "temperature": temperature,
                    },
                    "keep_alive": "5m",
                    "think": False,
                }
                if response_model is not None:
                    kwargs["format"] = response_model.model_json_schema()
                try:
                    return client.chat(**kwargs)
                except TypeError:
                    kwargs.pop("think", None)
                    return client.chat(**kwargs)

            try:
                resp = _chat_with_model(model_id)
            except (ResponseError, RequestError) as exc:
                if "404" in str(exc).lower() or "not found" in str(exc).lower():
                    listed = client.list()
                    models_list = getattr(listed, "models", None) or []
                    installed = [
                        getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None)
                        for m in models_list
                    ]
                    installed = [m for m in installed if m]
                    if not installed:
                        raise
                    model_id = installed[0]
                    self.settings.ollama_local_model = model_id
                    resp = _chat_with_model(model_id)
                else:
                    raise

            prompt_tok = int(resp.get("prompt_eval_count", 0) or 0)
            comp_tok = int(resp.get("eval_count", 0) or 0)
            text = resp["message"]["content"]
            return text, prompt_tok, comp_tok, (time.perf_counter() - t0) * 1000, model_id

        raise ValueError(f"Unsupported provider: {provider}")


def estimate_cost_usd(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = DEFAULT_PRICING_PER_1M.get(provider, (0.0, 0.0))
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000, 6)
