"""Experiment runner supporting parallel Mode A execution, dual LLMs, and Bench2/Bandit logging."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

from contextual_bandit_dataset.simulation.personas import Persona, generate_personas
from contextual_bandit_dataset.simulation.quote_generator import generate_quotes

from .assistant_service import HarnessAssistantService
from .bandit_harness import HarnessBanditEngine, _P_NULL_PROBABILITIES
from .customer_brain import CustomerBrain, customer_utility
from .logger import JsonlTrajectoryLogger
from .offer_adapter import adapt_catalog
from .semantic_env import CustomerAction, SemanticUIEnv
from .server import create_harness_app

DEFAULT_SELLER_TEMPERATURE = 0.35
DEFAULT_CUSTOMER_TEMPERATURE = 0.70
DEFAULT_COOLDOWN_TURNS = 2
DEFAULT_NUM_HYPOTHESES = 64
DEFAULT_ENTROPY_THRESHOLD = 0.70
DEFAULT_TOP_PROB_THRESHOLD = 0.55
DEFAULT_KAPPA_LIST = 0.28
DEFAULT_KAPPA_LEAVE = 0.24


def _normalize_policy_mode(policy: str) -> Literal["delayed_bandit", "random"]:
    normalized = (policy or "").strip().lower()
    if normalized in {"random", "bench2_random"}:
        return "random"
    if normalized in {"delayed_bandit", "bandit"}:
        return "delayed_bandit"
    raise ValueError(
        f"Unsupported policy {policy!r}. Expected one of: 'random', 'bench2_random', 'delayed_bandit', 'bandit'."
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ok(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=1.5)
            if r.status_code < 500:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Timed out waiting for server at {url}")


def _terminate_process_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _pre_browse_actions(persona: Persona, quotes: list[dict[str, Any]]) -> list[CustomerAction]:
    canonical = adapt_catalog(quotes)
    actions: list[CustomerAction] = []
    if persona.traits["price_focus"] >= 0.55:
        actions.append(CustomerAction(action_type="sort_offers", sort_by="price_asc"))
        actions.append(CustomerAction(action_type="expand_card", offer_id=canonical[0].offer_id))
    else:
        actions.append(CustomerAction(action_type="expand_card", offer_id=canonical[-1].offer_id))
        if len(canonical) >= 2:
            actions.append(CustomerAction(action_type="toggle_compare", offer_id=canonical[-1].offer_id))
    return actions


def _run_one_session(
    p_idx: int,
    persona: Persona,
    quotes: list[dict[str, Any]],
    *,
    run_id: str,
    mode: Literal["mode_a", "mode_b"],
    policy_mode: Literal["delayed_bandit", "random"],
    policy_label: str,
    suppress_rec_prob: float,
    seed: int,
    fake_mode: bool,
    seller_model: str,
    customer_model: str,
    seller_base_url: str | None,
    customer_base_url: str | None,
    seller_temperature: float,
    customer_temperature: float,
    max_turns: int,
    max_proactive_turns: int,
    backend_url: str | None,
    logger: JsonlTrajectoryLogger,
    shared_engine: HarnessBanditEngine | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run a single isolated persona session with its own SemanticUIEnv, FastAPI app, and RNG."""
    session_id = f"{mode}-{persona.persona_id}-s{seed}"
    if stop_event is not None and stop_event.is_set():
        return {"session_id": session_id, "skipped": True, "cost_usd": 0.0}

    llm_seed = int(seed + p_idx)
    session_rng = np.random.default_rng(seed + p_idx)

    engine = shared_engine or HarnessBanditEngine(
        policy_mode=policy_mode,
        suppress_rec_prob=suppress_rec_prob,
        cooldown_turns=DEFAULT_COOLDOWN_TURNS,
        seed=seed * 10_000 + p_idx,
    )
    assistant = HarnessAssistantService(
        model_name=seller_model,
        base_url=seller_base_url,
        fake_mode=fake_mode,
        seed=llm_seed,
        temperature=seller_temperature,
    )
    brain = CustomerBrain(
        model_name=customer_model,
        base_url=customer_base_url,
        fake_mode=fake_mode,
        seed=llm_seed,
        temperature=customer_temperature,
    )

    env: SemanticUIEnv | None = None
    app = None
    try:
        if mode == "mode_a":
            if backend_url:
                env = SemanticUIEnv(base_url=backend_url)
            else:
                app = create_harness_app(
                    bandit_engine=engine,
                    assistant_service=assistant,
                    max_proactive_turns=max_proactive_turns,
                )
                env = SemanticUIEnv(app=app)
        elif mode == "mode_b":
            raise NotImplementedError(
                "mode_b is not yet implemented in this harness. (Playwright integration is pending.)"
            )
        else:
            raise ValueError(f"Unsupported mode: {mode!r}")

        canonical = adapt_catalog(quotes)
        state = env.reset(persona, quotes, seed=seed + p_idx, session_id=session_id)
        patience = float(persona.traits["patience"])

        session_cost = 0.0
        q_asked = 0
        q_answered = 0
        q_ignored = 0
        session_p_null_level: float | None = (
            engine._get_session_p_null(session_id)
            if (app is not None and policy_mode == "random")
            else None
        )
        session_rec_suppressed = False
        session_turns: list[dict[str, Any]] = []

        for t in range(max_turns):
            ent_before = state.entropy
            was_pending = bool(state.pending_proactive_question)
            pending_scen = state.pending_scenario_id
            patience_before = patience

            action, hazard, brain_meta = brain.step_policy(
                persona, state, session_rng, patience_before, catalog=canonical
            )
            patience = float(hazard.patience_after)
            cust_usage = brain_meta.get("usage") or {}
            session_cost += float(cust_usage.get("cost_usd", 0.0))

            next_state = env.step(action)
            backend_snap = env.inspect_backend_state()

            chat_meta = (
                getattr(env, "last_chat_response", None)
                or (
                    backend_snap.get("last_chat_response")
                    if action.action_type == "chat_reply"
                    else None
                )
                or {}
            )
            asst_usage = chat_meta.get("usage") or {}
            session_cost += float(asst_usage.get("cost_usd", 0.0))

            if action.action_type == "ignore_proactive_and_browse" and was_pending:
                q_ignored += 1
                reaction_type = "ignored"
            elif action.action_type == "chat_reply" and action.refused:
                reaction_type = "refused"
            elif action.action_type == "chat_reply" and action.answered_slot:
                q_answered += 1
                reaction_type = "answered"
            elif action.action_type in {"buy_offer", "abandon"}:
                reaction_type = action.action_type
            else:
                reaction_type = "ui_browse"

            if chat_meta.get("proactive_question"):
                q_asked += 1

            ent_after = next_state.entropy
            raw_info_gain = ent_before - ent_after
            info_gain = max(0.0, raw_info_gain)

            decision_id = chat_meta.get("decision_id")
            phase = chat_meta.get("phase")
            chosen_arm = chat_meta.get("arm_id")
            propensity = float(chat_meta.get("propensity") or 1.0)
            all_propensities = chat_meta.get("all_propensities") or (
                {chosen_arm: propensity} if chosen_arm else {}
            )
            guardrail_triggered = bool(chat_meta.get("guardrail_triggered", False))
            premature_violated = bool(
                (not next_state.recommendation_ready)
                and bool(chat_meta.get("recommended_offer_id"))
            )

            ctx_vec: list[float] = list(chat_meta.get("context_vector") or [])
            inst_reward = 0.0
            if app is not None and decision_id:
                rec_obj = engine.get_buffered_decision(decision_id)
                if rec_obj is not None:
                    if not ctx_vec:
                        ctx_vec = list(rec_obj.context_vector)
                    inst_reward = float(rec_obj.instant_reward)

            p_null_level = chat_meta.get("p_null_level")
            if p_null_level is not None:
                session_p_null_level = float(p_null_level)
            else:
                p_null_level = session_p_null_level

            rec_suppressed = bool(
                chat_meta.get(
                    "recommendation_suppressed",
                    backend_snap.get("recommendation_suppressed", False),
                )
            )
            session_rec_suppressed = session_rec_suppressed or rec_suppressed

            llm_p_buy = float(brain_meta.get("llm_p_buy", 0.0))
            llm_p_leave = float(brain_meta.get("llm_p_leave", 0.0))
            decision_ent_before = chat_meta.get("decision_entropy_before")

            session_turns.append(
                {
                    "run_id": run_id,
                    "mode": mode,
                    "session_id": session_id,
                    "persona_id": persona.persona_id,
                    "turn_idx": t,
                    "decision_id": decision_id,
                    "timestamp_ms": int(time.time() * 1000),
                    "context_vector": ctx_vec,
                    "behavior_snapshot": backend_snap.get("behavior", {}),
                    "offer_belief_probs": backend_snap.get("belief", {}).get("offer_probs", {}),
                    "offer_entropy_before": round(
                        float(decision_ent_before if decision_ent_before is not None else ent_before),
                        6,
                    ),
                    "step_entropy_before": round(ent_before, 6),
                    "step_entropy_after": round(ent_after, 6),
                    "eligible_actions_mask": list(all_propensities.keys()),
                    "policy_name": policy_label,
                    "policy_mode": policy_mode,
                    "chosen_arm": chosen_arm,
                    "phase": phase,
                    "propensity": round(propensity, 6),
                    "logging_propensity": round(propensity, 6),
                    "all_propensities": {
                        k: round(float(v), 6) for k, v in all_propensities.items()
                    },
                    "evpi": float(chat_meta.get("evpi") or 0.0),
                    "eig_by_arm": chat_meta.get("eig_by_arm") or {},
                    "p_null_level": p_null_level,
                    "llm_p_buy": round(llm_p_buy, 6),
                    "llm_p_leave": round(llm_p_leave, 6),
                    "patience_before": round(float(patience_before), 6),
                    "patience_after": round(float(patience), 6),
                    "recommendation_suppressed": rec_suppressed,
                    "recommendation_triggered": next_state.recommendation_ready,
                    "recommended_offer_id": next_state.recommended_offer_id,
                    "seller_model": seller_model,
                    "customer_model": customer_model,
                    "llm_seed": llm_seed,
                    "customer_json_parse_error": bool(cust_usage.get("json_parse_error", False)),
                    "ui_actions_taken": [action.action_type],
                    "assistant_utterance": chat_meta.get("message") or "",
                    "user_reaction_type": reaction_type,
                    "user_utterance": action.chat_text or "",
                    "extracted_slots": chat_meta.get("extracted_slots") or (
                        {action.answered_slot: action.answer_value}
                        if action.answered_slot and action.answer_value
                        else {}
                    ),
                    "offer_entropy_after": round(ent_after, 6),
                    "info_gain": round(info_gain, 6),
                    "raw_info_gain": round(raw_info_gain, 6),
                    "instant_reward": round(inst_reward, 6),
                    "return_to_go": None,
                    "decision_answered": None,
                    "decision_refused": None,
                    "decision_ignored": None,
                    "pending_scenario_answered_or_ignored": pending_scen,
                    "guardrail_triggered": guardrail_triggered,
                    "guardrail_premature_rec_violated": premature_violated,
                    "token_usage": {
                        "assistant": asst_usage,
                        "customer": cust_usage,
                        "total_cost_usd": round(
                            float(asst_usage.get("cost_usd", 0.0))
                            + float(cust_usage.get("cost_usd", 0.0)),
                            9,
                        ),
                    },
                    "simulator_hidden_meta": {
                        "archetype": persona.archetype,
                        "traits": persona.traits,
                        "patience_before": round(float(patience_before), 6),
                        "patience_after": round(float(patience), 6),
                    },
                }
            )

            state = next_state
            if state.terminal:
                break

        settle_results: list[dict[str, Any]] = []
        if not state.terminal:
            if mode == "mode_a" and isinstance(env, SemanticUIEnv):
                settle_resp = env._client.post(
                    "/bandit/session/settle",
                    json={"session_id": session_id, "outcome": "max_turns"},
                )
                settle_resp.raise_for_status()
                settle_results = list(settle_resp.json().get("results") or [])
        else:
            final_snap = env.inspect_backend_state()
            settle_results = list(final_snap.get("settle_results") or [])

        settled_by_id = {
            str(item["decision_id"]): item
            for item in settle_results
            if item.get("decision_id")
        }
        for turn_row in session_turns:
            did = turn_row.get("decision_id")
            if did and did in settled_by_id:
                s_item = settled_by_id[did]
                ent_b = float(s_item["entropy_before"])
                ent_a = (
                    float(s_item["entropy_after"])
                    if s_item.get("entropy_after") is not None
                    else ent_b
                )
                raw_ig = ent_b - ent_a
                turn_row["offer_entropy_before"] = round(ent_b, 6)
                turn_row["offer_entropy_after"] = round(ent_a, 6)
                turn_row["raw_info_gain"] = round(raw_ig, 6)
                turn_row["info_gain"] = round(max(0.0, raw_ig), 6)
                turn_row["instant_reward"] = float(s_item["instant_reward"])
                turn_row["return_to_go"] = float(s_item["return_to_go"])
                turn_row["decision_answered"] = bool(s_item.get("answered", False))
                turn_row["decision_refused"] = bool(s_item.get("refused", False))
                turn_row["decision_ignored"] = bool(s_item.get("ignored", False))

        if state.outcome == "buy":
            term_outcome = (
                "buy_recommended"
                if state.recommended_offer_id and state.bought_offer_id == state.recommended_offer_id
                else "buy_listing"
            )
            bought_obj = next(
                (o for o in canonical if o.offer_id == state.bought_offer_id), None
            )
            true_u = (
                round(customer_utility(persona, bought_obj, canonical), 6)
                if bought_obj is not None
                else None
            )
        elif state.outcome == "abandon":
            term_outcome = "abandon"
            true_u = None
        else:
            term_outcome = "timeout_censored"
            true_u = None

        session_record = {
            "session_id": session_id,
            "persona_id": persona.persona_id,
            "mode": mode,
            "policy": policy_label,
            "policy_mode": policy_mode,
            "p_null_level": session_p_null_level,
            "recommendation_suppressed": session_rec_suppressed,
            "seller_model": seller_model,
            "customer_model": customer_model,
            "llm_seed": llm_seed,
            "terminal_outcome": term_outcome,
            "bought_offer_id": state.bought_offer_id,
            "true_utility_of_bought": true_u,
            "total_turns": state.turn_idx,
            "questions_asked": q_asked,
            "questions_answered": q_answered,
            "questions_ignored": q_ignored,
            "total_cost_usd": round(session_cost, 9),
        }
        logger.log_session_atomic(session_turns, session_record)
        return {"session_id": session_id, "skipped": False, "cost_usd": session_cost}
    finally:
        if env is not None:
            env.close()


def run_experiment(
    *,
    mode: Literal["mode_a", "mode_b"],
    policy_mode: str = "delayed_bandit",
    suppress_rec_prob: float = 0.0,
    n_personas: int = 10,
    seed: int = 42,
    fake_mode: bool = True,
    model_name: str = "gemini-3.5-flash-lite",
    seller_model: str | None = None,
    customer_model: str | None = None,
    seller_base_url: str | None = None,
    customer_base_url: str | None = None,
    seller_temperature: float = DEFAULT_SELLER_TEMPERATURE,
    customer_temperature: float = DEFAULT_CUSTOMER_TEMPERATURE,
    concurrency: int = 16,
    out_dir: str | Path = "simulation/datasets/harness_run",
    max_turns: int = 8,
    max_proactive_turns: int = 3,
    max_cost_usd: float | None = None,
    resume: bool = False,
    headless: bool = True,
    frontend_url: str | None = None,
    backend_url: str | None = None,
) -> dict[str, Any]:
    if mode == "mode_b":
        raise NotImplementedError(
            "mode_b is not yet implemented in this harness. (Playwright integration is pending.)"
        )

    canonical_policy_mode = _normalize_policy_mode(policy_mode)
    resolved_seller_model = seller_model or model_name
    resolved_customer_model = customer_model or model_name
    workers = max(1, int(concurrency))

    run_id = Path(out_dir).name
    logger = JsonlTrajectoryLogger(out_dir)
    personas = generate_personas(n_personas, seed=seed)
    rng_quotes = np.random.default_rng(seed + 999)
    quotes_by_persona = [generate_quotes(rng_quotes, p) for p in personas]

    logger.save_manifest(
        {
            "run_id": run_id,
            "mode": mode,
            "n_personas": n_personas,
            "seed": seed,
            "policy": policy_mode,
            "policy_mode": canonical_policy_mode,
            "p_null_levels": list(_P_NULL_PROBABILITIES),
            "max_turns": max_turns,
            "max_proactive_turns": max_proactive_turns,
            "cooldown_turns": DEFAULT_COOLDOWN_TURNS,
            "S": DEFAULT_NUM_HYPOTHESES,
            "entropy_threshold": DEFAULT_ENTROPY_THRESHOLD,
            "top_prob_threshold": DEFAULT_TOP_PROB_THRESHOLD,
            "kappa_list": DEFAULT_KAPPA_LIST,
            "kappa_leave": DEFAULT_KAPPA_LEAVE,
            "seller_model": resolved_seller_model,
            "customer_model": resolved_customer_model,
            "seller_base_url": seller_base_url,
            "customer_base_url": customer_base_url,
            "temperatures": {
                "seller": float(seller_temperature),
                "customer": float(customer_temperature),
            },
            "suppress_rec_prob": float(suppress_rec_prob),
            "concurrency": workers,
            "fake_mode": fake_mode,
        }
    )

    completed_sids = logger.completed_session_ids() if resume else set()

    # In delayed_bandit mode, share a thread-safe engine so online updates persist across sessions.
    # In random mode, each session creates its own isolated engine with deterministic seed.
    shared_engine: HarnessBanditEngine | None = (
        HarnessBanditEngine(
            policy_mode=canonical_policy_mode,
            suppress_rec_prob=suppress_rec_prob,
            cooldown_turns=DEFAULT_COOLDOWN_TURNS,
            seed=seed,
        )
        if canonical_policy_mode == "delayed_bandit"
        else None
    )

    pending_tasks: list[tuple[int, Persona, list[dict[str, Any]]]] = []
    sessions_skipped = 0
    for p_idx, (persona, quotes) in enumerate(zip(personas, quotes_by_persona, strict=True)):
        session_id = f"{mode}-{persona.persona_id}-s{seed}"
        if session_id in completed_sids:
            sessions_skipped += 1
            continue
        pending_tasks.append((p_idx, persona, quotes))

    total_cost = 0.0
    sessions_completed = 0
    sessions_failed = 0
    interrupted = False
    stop_event = threading.Event()

    def _record_session_error(p_idx: int, persona_id: str, exc: Exception) -> None:
        logger.log_error(
            {
                "session_id": f"{mode}-{persona_id}-s{seed}",
                "persona_id": persona_id,
                "p_idx": p_idx,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timestamp_ms": int(time.time() * 1000),
            }
        )

    def _dispatch(p_idx: int, persona: Persona, quotes: list[dict[str, Any]]) -> dict[str, Any]:
        return _run_one_session(
            p_idx,
            persona,
            quotes,
            run_id=run_id,
            mode=mode,
            policy_mode=canonical_policy_mode,
            policy_label=policy_mode,
            suppress_rec_prob=suppress_rec_prob,
            seed=seed,
            fake_mode=fake_mode,
            seller_model=resolved_seller_model,
            customer_model=resolved_customer_model,
            seller_base_url=seller_base_url,
            customer_base_url=customer_base_url,
            seller_temperature=seller_temperature,
            customer_temperature=customer_temperature,
            max_turns=max_turns,
            max_proactive_turns=max_proactive_turns,
            backend_url=backend_url,
            logger=logger,
            shared_engine=shared_engine,
            stop_event=stop_event,
        )

    if workers == 1 or len(pending_tasks) <= 1:
        try:
            for p_idx, persona, quotes in pending_tasks:
                if max_cost_usd is not None and total_cost >= max_cost_usd:
                    stop_event.set()
                    break
                try:
                    res = _dispatch(p_idx, persona, quotes)
                    if not res.get("skipped"):
                        total_cost += float(res.get("cost_usd", 0.0))
                        sessions_completed += 1
                except Exception as exc:
                    sessions_failed += 1
                    _record_session_error(p_idx, persona.persona_id, exc)
        except KeyboardInterrupt:
            stop_event.set()
            interrupted = True
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        future_to_meta = {
            executor.submit(_dispatch, p_idx, persona, quotes): (p_idx, persona.persona_id)
            for p_idx, persona, quotes in pending_tasks
        }
        try:
            for fut in as_completed(future_to_meta):
                p_idx, pid = future_to_meta[fut]
                try:
                    res = fut.result()
                    if not res.get("skipped"):
                        total_cost += float(res.get("cost_usd", 0.0))
                        sessions_completed += 1
                        if max_cost_usd is not None and total_cost >= max_cost_usd:
                            stop_event.set()
                except Exception as exc:
                    sessions_failed += 1
                    _record_session_error(p_idx, pid, exc)
        except KeyboardInterrupt:
            stop_event.set()
            interrupted = True
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)

    if backend_url is None:
        state_engine = shared_engine or HarnessBanditEngine(
            policy_mode=canonical_policy_mode,
            suppress_rec_prob=suppress_rec_prob,
            cooldown_turns=DEFAULT_COOLDOWN_TURNS,
            seed=seed,
        )
        logger.save_bandit_state(state_engine.to_dict())

    return {
        "mode": mode,
        "policy": policy_mode,
        "policy_mode": canonical_policy_mode,
        "sessions_completed": sessions_completed,
        "sessions_skipped": sessions_skipped,
        "sessions_failed": sessions_failed,
        "interrupted": interrupted,
        "concurrency": workers,
        "cost_usd": round(total_cost, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run LangChain + Bandit harness experiments with parallel session execution."
    )
    parser.add_argument("--mode", choices=["mode_a", "mode_b"], default="mode_a")
    parser.add_argument(
        "--policy",
        "--policy-mode",
        dest="policy",
        choices=["bench2_random", "bandit", "random", "delayed_bandit"],
        default="delayed_bandit",
    )
    parser.add_argument("--n-personas", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, required=True)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--fake", action="store_true", default=True)
    mode_grp.add_argument("--live", action="store_true")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--seller-base-url", type=str, default=None)
    parser.add_argument("--seller-model", type=str, default=None)
    parser.add_argument("--customer-base-url", type=str, default=None)
    parser.add_argument("--customer-model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--suppress-rec-prob", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-proactive-turns", type=int, default=3)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Show Chromium window in mode_b instead of headless.",
    )
    parser.add_argument("--frontend-url", type=str, default=None)
    parser.add_argument("--backend-url", type=str, default=None)
    args = parser.parse_args()

    res = run_experiment(
        mode=args.mode,
        policy_mode=args.policy,
        suppress_rec_prob=args.suppress_rec_prob,
        n_personas=args.n_personas,
        seed=args.seed,
        fake_mode=not args.live,
        model_name=args.model,
        seller_model=args.seller_model,
        customer_model=args.customer_model,
        seller_base_url=args.seller_base_url,
        customer_base_url=args.customer_base_url,
        concurrency=args.concurrency,
        out_dir=args.out,
        max_turns=args.max_turns,
        max_proactive_turns=args.max_proactive_turns,
        max_cost_usd=args.max_cost_usd,
        resume=args.resume,
        headless=not args.headed,
        frontend_url=args.frontend_url,
        backend_url=args.backend_url,
    )
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
