import itertools
import json
import logging
import math
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
from pydantic import ValidationError

from .agents import main_orchestrator
from .analytics import flatten_simulation_results, summarize_feature_statistics
from .calibration import (
    compute_real_world_validation,
    sample_calibrated_priors,
)
from .config import get_settings
from .llm_router import LLMRouter, estimate_cost_usd
from .persona_generator import (
    _baseline_persona_from_prior,
    generate_persona_panel,
    validate_persona_consistency,
)
from .schemas import BenchmarkRunResult

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK_PRODUCT = "AI Study & Productivity Planner"
DEFAULT_BENCHMARK_FEATURES = ["AI schedule builder", "student discount", "offline sync"]
DEFAULT_BENCHMARK_QUESTIONS = [
    "What do you expect from this product?",
    "Would you pay ₹499/month for a subscription?",
]


def compute_distinct_2(texts: list[str]) -> float:
    """Measure real bigram lexical diversity across generated responses (0.0 to 1.0)."""
    bigrams: list[tuple[str, str]] = []
    for t in texts:
        tokens = [w.strip(".,!?;:'\"()").lower() for w in t.split() if w.strip()]
        bigrams.extend(itertools.pairwise(tokens))
    if not bigrams:
        return 0.0
    return round(len(set(bigrams)) / len(bigrams), 3)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


def _compute_persona_consistency_score(personas: list[dict]) -> float:
    if not personas:
        return 0.0
    clean = sum(1 for p in personas if not validate_persona_consistency(p))
    return round(clean / len(personas), 3)


def _run_one_trial(
    provider: str | None,
    n_users: int,
    product_name: str,
    feat_list: list[str],
    q_list: list[str],
    fixed_personas: list[dict] | None,
) -> dict:
    t0 = time.perf_counter()
    attempt_failures = 0

    if provider == "baseline":
        priors = sample_calibrated_priors(n_users)
        personas = list(fixed_personas[:n_users]) if fixed_personas else [
            _baseline_persona_from_prior(i, priors[i]) for i in range(n_users)
        ]
        results = [
            main_orchestrator(
                questions=q_list,
                features=feat_list,
                memory=None,
                product_name=product_name,
                router=None,
                persona=p,
                allow_baseline=True,
            )
            for p in personas
        ]
        latency_sec = round(time.perf_counter() - t0, 3)
        return {
            "personas": personas,
            "results": results,
            "telemetry": [],
            "latency_sec": latency_sec,
            "call_latencies_ms": [],
            "attempt_failures": 0,
            "used_provider": "baseline",
            "mode": "rule_based",
            "model_name": "heuristic-v1",
            "is_baseline": True,
        }

    router = LLMRouter()
    router.reset_telemetry()
    if provider == "gemini":
        if not router.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        router.mark_exhausted("groq")
        router.mark_exhausted("ollama")
    elif provider == "groq":
        if not router.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")
        router.mark_exhausted("gemini")
        router.mark_exhausted("ollama")
    elif provider == "ollama":
        if not router.check_ollama_available():
            raise RuntimeError("Ollama server is offline.")
        router.mark_exhausted("gemini")
        router.mark_exhausted("groq")

    personas = (
        list(fixed_personas[:n_users])
        if fixed_personas
        else generate_persona_panel(
            product_name=product_name,
            features=feat_list,
            questions=q_list,
            num_users=n_users,
            router=router,
        )
    )
    results: list[dict] = []
    for p in personas:
        try:
            out = main_orchestrator(
                questions=q_list,
                features=feat_list,
                memory=None,
                product_name=product_name,
                router=router,
                persona=p,
            )
            results.append(out)
        except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
            attempt_failures += 1
            logger.warning("Benchmark persona execution failed for %s: %s", p.get("name"), exc)

    telemetry = list(router.telemetry)
    used_provider = telemetry[-1].provider if telemetry else (provider or "unknown")
    mode = telemetry[-1].mode if telemetry else "single_task"
    model_name = telemetry[-1].model if telemetry else "unknown"
    latency_sec = round(time.perf_counter() - t0, 3)

    return {
        "personas": personas,
        "results": results,
        "telemetry": telemetry,
        "latency_sec": latency_sec,
        "call_latencies_ms": [float(c.latency_ms) for c in telemetry],
        "attempt_failures": attempt_failures,
        "used_provider": used_provider,
        "mode": mode,
        "model_name": model_name,
        "is_baseline": False,
    }


def run_single_engine_benchmark(
    engine_label: str,
    provider: str | None,
    panel_size: int = 3,
    product_name: str = DEFAULT_BENCHMARK_PRODUCT,
    features: list[str] | None = None,
    questions: list[str] | None = None,
    human_survey_df: pd.DataFrame | None = None,
    fixed_personas: list[dict] | None = None,
    trials: int = 1,
) -> BenchmarkRunResult:
    """
    Execute a reproducible empirical benchmark across >= 1 repeated trial(s) for one engine.
    Computes Engineering Performance, Synthetic Quality (distinct from accuracy), and
    Real-World Validation metrics cleanly without fabricated fallback data.
    """
    n_users = min(max(int(panel_size), 1), 10)
    n_trials = min(max(int(trials), 1), 5)
    feat_list = features or list(DEFAULT_BENCHMARK_FEATURES)
    q_list = questions or list(DEFAULT_BENCHMARK_QUESTIONS)

    trial_runs = [
        _run_one_trial(
            provider=provider,
            n_users=n_users,
            product_name=product_name,
            feat_list=feat_list,
            q_list=q_list,
            fixed_personas=fixed_personas,
        )
        for _ in range(n_trials)
    ]

    first = trial_runs[0]
    all_telemetry = [c for run in trial_runs for c in run["telemetry"]]
    all_results = [item for run in trial_runs for item in run["results"]]
    all_call_ms = [ms for run in trial_runs for ms in run["call_latencies_ms"]]
    all_trial_latencies = [float(run["latency_sec"]) for run in trial_runs]
    total_failures = sum(int(run["attempt_failures"]) for run in trial_runs)

    prompt_toks = sum(int(c.prompt_tokens) for c in all_telemetry)
    comp_toks = sum(int(c.completion_tokens) for c in all_telemetry)
    total_toks = prompt_toks + comp_toks
    retry_count = sum(int(getattr(c, "retries", 0)) for c in all_telemetry)

    if first["is_baseline"]:
        schema_pass_rate = 100.0
    elif all_telemetry:
        valid_first = sum(1 for c in all_telemetry if c.schema_valid_first_try)
        schema_pass_rate = round((valid_first / len(all_telemetry)) * 100, 1)
    else:
        schema_pass_rate = 0.0

    expected_persona_runs = n_users * n_trials
    completed_persona_runs = len(all_results)
    completion_rate = (
        round((completed_persona_runs / expected_persona_runs) * 100, 1)
        if expected_persona_runs
        else 0.0
    )
    total_attempts = completed_persona_runs + total_failures
    provider_failure_rate = (
        round((total_failures / total_attempts) * 100, 1) if total_attempts else 0.0
    )

    avg_latency_sec = round(statistics.mean(all_trial_latencies), 2)
    avg_call_ms = round(statistics.mean(all_call_ms), 2) if all_call_ms else 0.0
    p50_ms = _percentile(all_call_ms, 50.0)
    p95_ms = _percentile(all_call_ms, 95.0)

    all_texts: list[str] = []
    ratings: list[float] = []
    answered_q = 0
    evaluated_f = 0
    for item in all_results:
        for turn in item.get("interview", []):
            ans = str(turn.get("answer", "")).strip()
            if ans:
                answered_q += 1
                all_texts.append(ans)
        for feat in item.get("testing", []):
            if feat.get("rating") is not None:
                evaluated_f += 1
                ratings.append(float(feat["rating"]))
            fb = str(feat.get("feedback", "")).strip()
            if fb:
                all_texts.append(fb)

    expected_q = n_users * len(q_list) * n_trials
    expected_f = n_users * len(feat_list) * n_trials
    q_coverage = round(min((answered_q / expected_q) * 100, 100.0), 1) if expected_q else 0.0
    f_completeness = round(min((evaluated_f / expected_f) * 100, 100.0), 1) if expected_f else 0.0

    distinct_2 = compute_distinct_2(all_texts)
    score_variance = round(statistics.pstdev(ratings), 3) if len(ratings) > 1 else 0.0
    used_provider = first["used_provider"]
    cost_usd = estimate_cost_usd(used_provider, prompt_toks, comp_toks)
    cost_per_persona = round(cost_usd / completed_persona_runs, 6) if completed_persona_runs else 0.0

    # Consistency & contradiction rate over combined trial outputs
    consistency_score = _compute_persona_consistency_score(first["personas"])
    _, features_df, interviews_df = (
        flatten_simulation_results(all_results) if all_results else (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    )
    feat_summaries = summarize_feature_statistics(features_df) if not features_df.empty else []
    contradiction_rate = (
        round(
            sum(1 for s in feat_summaries if s.opposing_sentiment_records) / len(feat_summaries),
            3,
        )
        if feat_summaries
        else 0.0
    )

    # Repeatability & trial variability when n_trials > 1
    repeatability_score: float | None = None
    trial_variability: dict = {}
    if n_trials > 1:
        trial_feat_means: dict[str, list[float]] = {}
        trial_mean_ratings: list[float] = []
        for run in trial_runs:
            run_ratings = [
                float(f["rating"])
                for res_item in run["results"]
                for f in res_item.get("testing", [])
                if f.get("rating") is not None
            ]
            if run_ratings:
                trial_mean_ratings.append(round(statistics.mean(run_ratings), 3))
            for res_item in run["results"]:
                for f in res_item.get("testing", []):
                    trial_feat_means.setdefault(str(f["feature"]), []).append(float(f["rating"]))
        stds = [
            statistics.pstdev(vals)
            for vals in trial_feat_means.values()
            if len(vals) > 1
        ]
        mean_feat_std = statistics.mean(stds) if stds else 0.0
        repeatability_score = round(max(0.0, 1.0 - min(mean_feat_std / 2.0, 1.0)), 3)
        trial_variability = {
            "trial_latencies_sec": all_trial_latencies,
            "latency_std_sec": round(statistics.pstdev(all_trial_latencies), 3),
            "trial_mean_ratings": trial_mean_ratings,
            "rating_std_across_trials": (
                round(statistics.pstdev(trial_mean_ratings), 3) if len(trial_mean_ratings) > 1 else 0.0
            ),
        }

    survey_mae = None
    real_val: dict | None = None
    note = f"Measured across {n_trials} trial(s)."
    if human_survey_df is not None and not human_survey_df.empty and not features_df.empty:
        real_val = compute_real_world_validation(
            synthetic_features_df=features_df,
            human_survey_df=human_survey_df,
            synthetic_interviews_df=interviews_df,
        )
        survey_mae = real_val["overall_mae"]
        note = str(real_val["note"])

    return BenchmarkRunResult(
        engine_name=engine_label,
        provider=used_provider,
        mode=first["mode"],
        model=first["model_name"],
        panel_size=n_users,
        latency_sec=avg_latency_sec,
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        estimated_cost_usd=cost_usd,
        schema_pass_rate=schema_pass_rate,
        distinct_2=distinct_2,
        score_variance=score_variance,
        survey_mae=survey_mae,
        notes=note,
        is_baseline=bool(first["is_baseline"]),
        avg_call_latency_ms=avg_call_ms,
        p50_latency_ms=p50_ms,
        p95_latency_ms=p95_ms,
        total_tokens=total_toks,
        estimated_cost_per_persona_usd=cost_per_persona,
        retry_count=retry_count,
        provider_failure_rate=provider_failure_rate,
        completion_rate=completion_rate,
        persona_consistency_score=consistency_score,
        contradiction_rate=contradiction_rate,
        research_question_coverage=q_coverage,
        feature_eval_completeness=f_completeness,
        repeatability_score=repeatability_score,
        trial_count=n_trials,
        trial_variability=trial_variability,
        real_world_validation=real_val,
    )


def run_fair_benchmark_suite(
    engines: list[tuple[str, str]],
    panel_size: int = 3,
    product_name: str = DEFAULT_BENCHMARK_PRODUCT,
    features: list[str] | None = None,
    questions: list[str] | None = None,
    human_survey_df: pd.DataFrame | None = None,
    trials: int = 1,
    shared_personas: list[dict] | None = None,
) -> dict:
    """
    Run standardized fair benchmarks across engines under identical questions, features,
    product context, and shared persona definitions, strictly separating baseline from LLM runs.
    """
    n_users = min(max(int(panel_size), 1), 10)
    feat_list = features or list(DEFAULT_BENCHMARK_FEATURES)
    q_list = questions or list(DEFAULT_BENCHMARK_QUESTIONS)
    if shared_personas is not None:
        canonical_panel = list(shared_personas[:n_users])
    else:
        priors = sample_calibrated_priors(n_users)
        canonical_panel = [_baseline_persona_from_prior(i, priors[i]) for i in range(n_users)]

    baseline_results: list[BenchmarkRunResult] = []
    llm_results: list[BenchmarkRunResult] = []
    skipped: list[dict] = []

    for label, prov in engines:
        try:
            res = run_single_engine_benchmark(
                engine_label=label,
                provider=prov,
                panel_size=n_users,
                product_name=product_name,
                features=feat_list,
                questions=q_list,
                human_survey_df=human_survey_df,
                fixed_personas=canonical_panel,
                trials=trials,
            )
            if res.is_baseline:
                baseline_results.append(res)
            else:
                llm_results.append(res)
        except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
            skipped.append({"engine": label, "provider": prov, "reason": str(exc)})

    return {
        "fairness_conditions": {
            "product_name": product_name,
            "features": feat_list,
            "questions": q_list,
            "panel_size": n_users,
            "persona_ids": [p.get("persona_id") for p in canonical_panel],
            "trials": trials,
            "shared_fixed_panel": True,
        },
        "baseline_results": baseline_results,
        "llm_results": llm_results,
        "skipped": skipped,
    }


def save_benchmark_suite(results: list[BenchmarkRunResult], output_dir: Path | None = None) -> Path:
    b_dir = output_dir or get_settings().benchmarks_dir
    b_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fp = b_dir / f"benchmark_{ts}.json"
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "results": [r.model_dump() for r in results],
    }
    fp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return fp


def load_benchmark_history(output_dir: Path | None = None) -> list[dict]:
    b_dir = output_dir or get_settings().benchmarks_dir
    if not b_dir.exists():
        return []
    rows: list[dict] = []
    for fp in sorted(b_dir.glob("benchmark_*.json"), reverse=True)[:10]:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            ts = data.get("timestamp", "")
            for r in data.get("results", []):
                r["timestamp"] = ts
                rows.append(r)
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning("Skipping invalid benchmark file %s: %s", fp.name, exc)
    return rows
