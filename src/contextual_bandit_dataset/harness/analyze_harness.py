"""R1 ANOVA reliability, arm rates, clipped IPS / Doubly-Robust OPE, and cost analyzer."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from contextual_bandit_dataset.simulation.bandit_core import ARM_IDS
from contextual_bandit_dataset.simulation.reliability import anova_components, samples_needed


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _session_reward(outcome: str | None) -> float:
    if outcome in {"buy_recommended", "buy_listing"}:
        return 1.0
    if outcome == "abandon":
        return -0.35
    return 0.0


def _fit_ridge_q_model(
    records: list[dict[str, Any]],
    returns: np.ndarray,
    *,
    lam: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Fit linear outcome model q(x, a) via Ridge regression on context + arm one-hot."""
    arm_to_idx = {aid: i for i, aid in enumerate(ARM_IDS)}
    ctx_dim = max((len(r.get("context_vector") or []) for r in records), default=0)
    feat_dim = ctx_dim + len(ARM_IDS) + 1

    X = np.zeros((len(records), feat_dim), dtype=float)
    for i, r in enumerate(records):
        vec = r.get("context_vector") or []
        if ctx_dim > 0 and len(vec) == ctx_dim:
            X[i, :ctx_dim] = np.asarray(vec, dtype=float)
        aid = str(r.get("chosen_arm") or "")
        if aid in arm_to_idx:
            X[i, ctx_dim + arm_to_idx[aid]] = 1.0
        X[i, -1] = 1.0

    A = X.T @ X + lam * np.identity(feat_dim, dtype=float)
    b = X.T @ returns
    w = np.linalg.solve(A, b)
    return w, ctx_dim


def _predict_q(
    w: np.ndarray,
    ctx_dim: int,
    record: dict[str, Any],
    arm_id: str,
) -> float:
    arm_to_idx = {aid: i for i, aid in enumerate(ARM_IDS)}
    x = np.zeros(ctx_dim + len(ARM_IDS) + 1, dtype=float)
    vec = record.get("context_vector") or []
    if ctx_dim > 0 and len(vec) == ctx_dim:
        x[:ctx_dim] = np.asarray(vec, dtype=float)
    if arm_id in arm_to_idx:
        x[ctx_dim + arm_to_idx[arm_id]] = 1.0
    x[-1] = 1.0
    return float(x @ w)


def _crossfit_linear_policies(
    decision_turns: list[dict[str, Any]],
    returns: np.ndarray,
    *,
    ctx_dim: int,
    alpha: float = 0.8,
    ts_v: float = 0.4,
    lam: float = 1.0,
    n_folds: int = 5,
    ts_mc_samples: int = 256,
    seed: int = 42,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Out-of-fold session-grouped disjoint LinUCB and LinTS action distributions for leak-free OPE."""
    n = len(decision_turns)
    if n == 0:
        return [], []

    feat_dim = ctx_dim + 1
    X = np.zeros((n, feat_dim), dtype=float)
    for i, r in enumerate(decision_turns):
        vec = r.get("context_vector") or []
        if ctx_dim > 0 and len(vec) == ctx_dim:
            X[i, :ctx_dim] = np.asarray(vec, dtype=float)
        X[i, -1] = 1.0

    # Assign each unique session_id deterministically to a fold so no session leaks across train/eval.
    unique_sessions = sorted({str(r.get("session_id") or f"row-{i}") for i, r in enumerate(decision_turns)})
    k_folds = min(n_folds, len(unique_sessions))
    sess_to_fold = {sid: idx % max(k_folds, 1) for idx, sid in enumerate(unique_sessions)}
    row_folds = [
        sess_to_fold[str(r.get("session_id") or f"row-{i}")]
        for i, r in enumerate(decision_turns)
    ]

    all_arms = sorted(
        set(ARM_IDS)
        | {str(r.get("chosen_arm") or "") for r in decision_turns if r.get("chosen_arm")}
    )
    linucb_probs: list[dict[str, float]] = [{} for _ in range(n)]
    lints_probs: list[dict[str, float]] = [{} for _ in range(n)]
    rng = np.random.default_rng(seed)

    for fold in range(max(k_folds, 1)):
        A_map = {aid: lam * np.identity(feat_dim, dtype=float) for aid in all_arms}
        b_map = {aid: np.zeros(feat_dim, dtype=float) for aid in all_arms}

        if k_folds >= 2:
            for i, (r, g_i) in enumerate(zip(decision_turns, returns, strict=True)):
                if row_folds[i] == fold:
                    continue
                aid = str(r.get("chosen_arm") or "")
                if aid in A_map:
                    x_i = X[i]
                    A_map[aid] += np.outer(x_i, x_i)
                    b_map[aid] += float(g_i) * x_i

        A_inv_map = {aid: np.linalg.inv(A_map[aid]) for aid in all_arms}
        theta_map = {aid: A_inv_map[aid] @ b_map[aid] for aid in all_arms}

        for i, r in enumerate(decision_turns):
            if row_folds[i] != fold:
                continue
            chosen = str(r.get("chosen_arm") or "")
            eligible = list(r.get("eligible_actions_mask") or [chosen])
            if chosen and chosen not in eligible:
                eligible.append(chosen)
            x_i = X[i]

            means = np.zeros(len(eligible), dtype=float)
            stds = np.zeros(len(eligible), dtype=float)
            ucb_scores = np.zeros(len(eligible), dtype=float)
            for j, aid in enumerate(eligible):
                A_inv = A_inv_map.get(aid)
                theta = theta_map.get(aid)
                if A_inv is not None and theta is not None:
                    mu = float(x_i @ theta)
                    sd = float(np.sqrt(max(float(x_i @ A_inv @ x_i), 0.0)))
                    means[j] = mu
                    stds[j] = sd
                    ucb_scores[j] = mu + alpha * sd

            best_idx = int(np.argmax(ucb_scores))
            best_arm = eligible[best_idx]
            linucb_probs[i] = {a: (1.0 if a == best_arm else 0.0) for a in eligible}

            # Rao-Blackwellized LinTS action probabilities:
            # For disjoint linear arms, x^T theta_a ~ N(x^T theta_hat_a, (v * sd_a)^2) independently.
            if len(eligible) == 1:
                lints_probs[i] = {eligible[0]: 1.0}
            else:
                draws = rng.normal(
                    loc=means[:, None],
                    scale=np.maximum(ts_v * stds[:, None], 1e-12),
                    size=(len(eligible), ts_mc_samples),
                )
                winners = np.argmax(draws, axis=0)
                counts = np.bincount(winners, minlength=len(eligible))
                probs = counts / float(ts_mc_samples)
                lints_probs[i] = {a: float(probs[j]) for j, a in enumerate(eligible)}

    return linucb_probs, lints_probs


def _ope_estimates(
    decision_turns: list[dict[str, Any]],
    session_rewards: dict[str, float],
    *,
    clip: float = 10.0,
) -> dict[str, dict[str, float]]:
    if not decision_turns:
        zero = {"ips": 0.0, "dr": 0.0, "n_decisions": 0}
        return {
            "logged": dict(zero),
            "uniform": dict(zero),
            "evpi_greedy": dict(zero),
            "linucb": dict(zero),
            "lints": dict(zero),
        }

    returns = np.array(
        [
            session_rewards.get(str(t.get("session_id")), float(t.get("instant_reward") or 0.0))
            for t in decision_turns
        ],
        dtype=float,
    )
    w, ctx_dim = _fit_ridge_q_model(decision_turns, returns)
    linucb_probs, lints_probs = _crossfit_linear_policies(
        decision_turns, returns, ctx_dim=ctx_dim
    )

    out: dict[str, dict[str, float]] = {}
    for policy_name in ("logged", "uniform", "evpi_greedy", "linucb", "lints"):
        ips_vals: list[float] = []
        dr_vals: list[float] = []

        for idx, (r, g_i) in enumerate(zip(decision_turns, returns, strict=True)):
            chosen = str(r.get("chosen_arm") or "")
            p_log = max(float(r.get("logging_propensity") or 1.0), 1e-6)
            eligible = list(r.get("eligible_actions_mask") or [chosen])
            if chosen not in eligible:
                eligible.append(chosen)

            if policy_name == "logged":
                pi_probs = dict(r.get("all_propensities") or {chosen: p_log})
                if chosen not in pi_probs:
                    pi_probs[chosen] = p_log
                pi_a = float(pi_probs.get(chosen, p_log))
            elif policy_name == "uniform":
                u_p = 1.0 / max(len(eligible), 1)
                pi_probs = {a: u_p for a in eligible}
                pi_a = u_p
            elif policy_name == "linucb":
                pi_probs = linucb_probs[idx]
                pi_a = float(pi_probs.get(chosen, 0.0))
            elif policy_name == "lints":
                pi_probs = lints_probs[idx]
                pi_a = float(pi_probs.get(chosen, 0.0))
            else:
                # EVPI greedy proxy: favor informative non-null arms if EVPI > 0 or non-null
                best_arm = next((a for a in eligible if a != "q_null"), eligible[0])
                if len(eligible) == 1:
                    pi_probs = {eligible[0]: 1.0}
                else:
                    other_p = 0.10 / (len(eligible) - 1)
                    pi_probs = {a: (0.90 if a == best_arm else other_p) for a in eligible}
                pi_a = float(pi_probs.get(chosen, 0.0))

            w_imp = min(pi_a / p_log, clip)
            ips_vals.append(w_imp * float(g_i))

            q_hat_chosen = _predict_q(w, ctx_dim, r, chosen)
            v_dm = sum(
                float(prob) * _predict_q(w, ctx_dim, r, aid)
                for aid, prob in pi_probs.items()
            )
            dr_vals.append(v_dm + w_imp * (float(g_i) - q_hat_chosen))

        out[policy_name] = {
            "ips": round(float(np.mean(ips_vals)), 6),
            "dr": round(float(np.mean(dr_vals)), 6),
            "n_decisions": len(decision_turns),
        }
    return out


def analyze_directory(run_dir: str | Path) -> dict[str, Any]:
    out_dir = Path(run_dir)
    turns = _read_jsonl(out_dir / "turns.jsonl")
    sessions = _read_jsonl(out_dir / "sessions.jsonl")
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    session_rewards: dict[str, float] = {}
    session_outcomes: dict[str, str] = {}
    total_cost = 0.0
    for s in sessions:
        sid = str(s.get("session_id") or "")
        outc = str(s.get("terminal_outcome") or "")
        session_outcomes[sid] = outc
        session_rewards[sid] = _session_reward(outc)
        total_cost += float(s.get("total_cost_usd") or 0.0)

    if not sessions:
        for t in turns:
            tu = t.get("token_usage") or {}
            if isinstance(tu, dict):
                total_cost += float(tu.get("total_cost_usd") or tu.get("cost_usd") or 0.0)

    arm_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "pulls": 0,
            "answered": 0,
            "refused": 0,
            "ignored": 0,
            "buy_sessions": 0,
            "info_gains": [],
            "raw_info_gains": [],
        }
    )
    guardrail_violations = 0
    decision_turns: list[dict[str, Any]] = []

    for t in turns:
        if t.get("guardrail_premature_rec_violated"):
            guardrail_violations += 1
        if t.get("phase") == "ask_or_null" and t.get("chosen_arm"):
            decision_turns.append(t)
            aid = str(t["chosen_arm"])
            st = arm_stats[aid]
            st["pulls"] += 1
            react = t.get("user_reaction_type")
            if react == "answered":
                st["answered"] += 1
            elif react == "refused":
                st["refused"] += 1
            elif react == "ignored":
                st["ignored"] += 1
            st["info_gains"].append(float(t.get("info_gain") or 0.0))
            raw_ig = t.get("raw_info_gain")
            st["raw_info_gains"].append(float(raw_ig if raw_ig is not None else (t.get("info_gain") or 0.0)))
            sid = str(t.get("session_id") or "")
            if session_outcomes.get(sid) in {"buy_recommended", "buy_listing"}:
                st["buy_sessions"] += 1

    per_arm_summary = {
        aid: {
            "pulls": st["pulls"],
            "answer_rate": round(st["answered"] / max(st["pulls"], 1), 4),
            "refuse_rate": round(st["refused"] / max(st["pulls"], 1), 4),
            "ignore_rate": round(st["ignored"] / max(st["pulls"], 1), 4),
            "conversion_rate": round(st["buy_sessions"] / max(st["pulls"], 1), 4),
            "mean_info_gain": round(float(np.mean(st["info_gains"])) if st["info_gains"] else 0.0, 6),
            "mean_raw_info_gain": round(float(np.mean(st["raw_info_gains"])) if st["raw_info_gains"] else 0.0, 6),
        }
        for aid, st in sorted(arm_stats.items())
    }

    report: dict[str, Any] = {
        "mode": manifest.get("mode") or ("snapshot_branch" if any("snapshot_id" in t for t in turns) else "closed_loop"),
        "n_sessions": len(sessions),
        "n_turns": len(turns),
        "cost_usd": round(float(total_cost), 6),
        "guardrail_violations": guardrail_violations,
        "per_arm": per_arm_summary,
        "ope": _ope_estimates(decision_turns, session_rewards),
    }

    # ANOVA R1 when snapshot_branch cells exist
    branch_rows = [t for t in turns if t.get("snapshot_id") and t.get("chosen_arm")]
    if branch_rows:
        cells: dict[tuple[str, str], list[float]] = defaultdict(list)
        personas = sorted({str(t["persona_id"]) for t in branch_rows})
        actions = sorted({str(t["chosen_arm"]) for t in branch_rows})
        for t in branch_rows:
            v_raw = t.get("V")
            if v_raw is None:
                v_raw = t.get("instant_reward")
            v_val = float(v_raw) if v_raw is not None else 0.0
            cells[(str(t["persona_id"]), str(t["chosen_arm"]))].append(v_val)
        complete_p = [p for p in personas if all(len(cells.get((p, a), [])) >= 2 for a in actions)]
        if len(complete_p) >= 2 and len(actions) >= 2:
            n_rep = min(len(cells[(p, a)]) for p in complete_p for a in actions)
            y = np.array(
                [[cells[(p, a)][:n_rep] for a in actions] for p in complete_p],
                dtype=float,
            )
            comp = anova_components(y)
            denom = comp["persona × action"] + comp["residual"]
            r1 = float(comp["persona × action"] / denom) if denom > 0 else 0.0
            total_v = sum(comp.values()) or 1.0
            k80 = samples_needed(r1, 0.80) if r1 > 0 else None
            report["anova_components"] = {k: round(float(v), 6) for k, v in comp.items()}
            report["variance_shares"] = {
                k: round(float(v / total_v), 4) for k, v in comp.items()
            }
            report["r1"] = round(r1, 4)
            report["samples_needed_0_80"] = round(float(k80), 2) if k80 is not None and np.isfinite(k80) else None
            if denom == 0:
                report["warning"] = "Zero interaction and residual variance in sample."
        else:
            report["anova_components"] = {}
            report["r1"] = 0.0
            report["samples_needed_0_80"] = None
            report["warning"] = "Insufficient balanced cells for two-way ANOVA."

    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze harness JSONL trajectories (R1 + OPE + cost).")
    parser.add_argument("--dir", required=True, help="Run output directory containing turns.jsonl / sessions.jsonl")
    args = parser.parse_args()
    report = analyze_directory(args.dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
