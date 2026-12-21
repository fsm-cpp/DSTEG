"""Verified frozen-feature head replay and offline counterfactual diagnostics.

Supports:
  - Fast policy replay from a saved Full-R0 `replay_bundle.pt` (PF, History-weight,
    History-anchor, Full-R0, PF-LR, Weight-R, Weight-rho, O1, O2, O3, PF+).
  - Offline diagnostic controls from Section 3.3:
      * C4 `pf_mass`: scales PF weights by c = sum(eta_full) / sum(s) (offline, label-free).
      * C5-C7 `shuffle_a`: permutes A_i = R_i * rho_i within same source_state and
        fixed 100-event blocks across s_i > 0 positions using pre-registered perm_seed.
  - Built-in `--verify_against <run_dir>` equivalence check (Section 5.2 Reuse Gate).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_dsteg import (
    _classification_summary,
    _clone_params,
    _params_l2_diff,
    _project_params_ball,
    compute_feedback_policy,
)
from utils.adaptation_trace import AdaptationTraceWriter


def _build_linear_head_from_state(state_dict: dict[str, torch.Tensor]) -> nn.Module:
    """Reconstruct the exact gate classifier module matching saved state_dict keys."""
    # MomentLinearGate classifier is typically nn.Sequential(LayerNorm, Linear) or nn.Linear.
    keys = sorted(state_dict.keys())
    if keys == ["bias", "weight"]:
        out_dim, in_dim = state_dict["weight"].shape
        head = nn.Linear(in_dim, out_dim)
    else:
        # Infer Sequential modules from numeric prefixes (e.g. '0.weight', '2.weight')
        groups: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
        for k, v in state_dict.items():
            idx_str, sub = k.split(".", 1)
            groups[int(idx_str)][sub] = v
        max_idx = max(groups.keys())
        layers: list[nn.Module] = []
        for idx in range(max_idx + 1):
            if idx not in groups:
                layers.append(nn.Identity())
                continue
            sub = groups[idx]
            w = sub["weight"]
            if w.ndim == 1:
                layers.append(nn.LayerNorm(w.shape[0]))
            elif w.ndim == 2:
                layers.append(nn.Linear(w.shape[1], w.shape[0], bias=("bias" in sub)))
            else:
                raise ValueError(f"Unsupported classifier parameter shape at {idx}: {w.shape}")
        head = nn.Sequential(*layers)
    head.load_state_dict(state_dict, strict=True)
    return head


def permute_a_within_blocks(
    *,
    a_values: list[float],
    instant_support: list[float],
    source_states: list[int],
    perm_seed: int,
    block_size: int = 100,
) -> tuple[list[float], dict]:
    """Permute A_i within same source_state and 100-event blocks on s_i > 0 positions."""
    rng = random.Random(int(perm_seed))
    permuted = list(a_values)
    n = len(a_values)
    eligible_total = 0
    permuted_groups = 0
    moved_count = 0

    for block_start in range(0, n, int(block_size)):
        block_end = min(block_start + int(block_size), n)
        by_state: dict[int, list[int]] = defaultdict(list)
        for i in range(block_start, block_end):
            if float(instant_support[i]) > 0.0:
                by_state[int(source_states[i])].append(i)
        for state, indices in sorted(by_state.items()):
            eligible_total += len(indices)
            if len(indices) <= 1:
                continue
            permuted_groups += 1
            vals = [a_values[i] for i in indices]
            shuffled = list(vals)
            rng.shuffle(shuffled)
            for idx, new_val, old_val in zip(indices, shuffled, vals):
                permuted[idx] = new_val
                if abs(new_val - old_val) > 1e-12:
                    moved_count += 1

    info = {
        "perm_seed": int(perm_seed),
        "block_size": int(block_size),
        "eligible_s_pos_events": int(eligible_total),
        "multi_item_groups": int(permuted_groups),
        "moved_events": int(moved_count),
        "moved_fraction": float(moved_count / max(eligible_total, 1)),
    }
    return permuted, info


def replay_from_bundle(
    bundle_path: Path,
    *,
    output_dir: Path,
    method: str,
    replay_mode: str = "standard",
    target_gate_lr: float = 1e-4,
    target_optimizer: str = "adam",
    anchor_mode: str = "default",
    reliability_step_scaling: bool = False,
    head_anchor_lambda: float = 0.0,
    head_anchor_radius: float = 0.0,
    state_balanced_feedback: bool = False,
    perm_seed: int | None = None,
    block_size: int = 100,
    respect_guard: bool = True,
    device_str: str = "cpu",
) -> dict:
    device = torch.device(device_str)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_experts = int(bundle["num_experts"])
    head = _build_linear_head_from_state(bundle["classifier_init_state"]).to(device).float()
    test_features = bundle["test_gate_features"].to(device=device, dtype=torch.float32)
    test_labels = [int(v) for v in bundle["test_labels"].tolist()]

    # Evaluate exact pre-adaptation metrics
    head.eval()
    with torch.no_grad():
        before_preds = torch.softmax(head(test_features), dim=1).argmax(dim=1).cpu().tolist()
    before_metrics = _classification_summary(test_labels, before_preds, num_experts)

    guard = bundle.get("corroboration_guard")
    guard_fired = bool(respect_guard and guard is not None and guard.get("fired"))

    gate_features = bundle["gate_features"]
    p_source_all = bundle["p_source"]
    q_exp_all = bundle["q_exp"]
    s_all = [float(v) for v in bundle["instant_support"].tolist()]
    r_all = [float(v) for v in bundle["reliability"].tolist()]
    rho_all = [float(v) for v in bundle["sufficiency"].tolist()]
    h_all = [int(v) for v in bundle["hypothesis_top"].tolist()]
    be_all = [int(v) for v in bundle["best_expert"].tolist()]
    sample_ids = [int(v) for v in bundle["sample_ids"]]
    n_events = len(sample_ids)

    diagnostic_meta: dict = {"replay_mode": replay_mode, "source_bundle": str(bundle_path)}
    feedback_weight_scale = 1.0
    a_override: list[float] | None = None

    if replay_mode == "pf_mass":
        sum_s = sum(s for s in s_all if s > 0.0)
        sum_full = sum(min(max(s * r * rho, 0.0), 1.0) for s, r, rho in zip(s_all, r_all, rho_all) if s > 0.0)
        if sum_s <= 1e-12:
            diagnostic_meta["pf_mass_scale_c"] = None
            diagnostic_meta["status"] = "N/A_zero_support"
        else:
            feedback_weight_scale = float(sum_full / sum_s)
            diagnostic_meta["pf_mass_scale_c"] = feedback_weight_scale
            diagnostic_meta["sum_s"] = sum_s
            diagnostic_meta["sum_eta_full"] = sum_full
        method = "protected_feedback"
    elif replay_mode == "shuffle_a":
        if perm_seed is None:
            raise ValueError("shuffle_a requires perm_seed")
        a_orig = [r * rho for r, rho in zip(r_all, rho_all)]
        a_override, perm_info = permute_a_within_blocks(
            a_values=a_orig,
            instant_support=s_all,
            source_states=h_all,
            perm_seed=int(perm_seed),
            block_size=int(block_size),
        )
        diagnostic_meta["shuffle_a"] = perm_info

    trace_writer = AdaptationTraceWriter(output_dir / "adaptation_trace.jsonl", method)
    params = list(head.parameters())
    init_params = _clone_params(params)
    if target_optimizer == "sgd":
        optimizer = torch.optim.SGD(params, lr=float(target_gate_lr))
    else:
        optimizer = torch.optim.Adam(params, lr=float(target_gate_lr))

    eta_sum = 0.0
    accepted_events = 0
    update_steps = 0
    param_delta_norms: list[float] = []
    effective_lr_sum = 0.0
    policy_counts = Counter()
    state_mass: dict[int, float] = {}
    total_mass = 0.0
    class_eta_mass: dict[int, float] = defaultdict(float)

    if guard_fired:
        policy_counts["guarded"] = n_events
    else:
        head.train()
        for i in range(n_events):
            feat = gate_features[i : i + 1].to(device=device, dtype=torch.float32)
            src_vec = p_source_all[i].to(device=device, dtype=torch.float32)
            exp_vec = q_exp_all[i].to(device=device, dtype=torch.float32)
            s_i = s_all[i]
            h_i = h_all[i]
            p_top = float(src_vec[h_i].item())
            if a_override is not None:
                # For Shuffle-A, pass permuted A directly via reliability=A_perm, sufficiency=1.0
                r_i = float(a_override[i])
                rho_i = 1.0
            else:
                r_i = r_all[i]
                rho_i = rho_all[i]

            pol = compute_feedback_policy(
                method=method,
                instant_support=s_i,
                source_prob_top=p_top,
                reliability=r_i,
                sufficiency=rho_i,
                anchor_mode=anchor_mode,
                reliability_step_scaling=reliability_step_scaling,
                feedback_weight_scale=feedback_weight_scale,
            )
            anchor = pol["anchor"]
            loss_weight = pol["loss_weight"]
            lr_scale = pol["lr_scale"]
            eta = pol["nominal_eta"]
            raw_eta = eta

            q_base = (1.0 - anchor) * exp_vec + anchor * src_vec
            q_base = q_base / q_base.sum().clamp_min(1e-8)

            if state_balanced_feedback and eta > 0.0:
                state_mass[h_i] = state_mass.get(h_i, 0.0) + eta
                total_mass += eta
                factor = total_mass / (len(state_mass) * state_mass[h_i])
                eta = min(eta * factor, 1.0)
                loss_weight = min(loss_weight * factor, 1.0)

            gate_probs = torch.softmax(head(feat), dim=1)[0]
            pre_top = int(gate_probs.detach().argmax().item())
            will_update = bool(loss_weight > 0.0 and lr_scale > 0.0)

            if eta >= 0.20:
                policy_counts["strong"] += 1
            elif eta > 0.0:
                policy_counts["weakened"] += 1
            else:
                policy_counts["suppressed"] += 1

            step_delta_norm = 0.0
            eff_lr = 0.0
            if will_update:
                accepted_events += 1
                loss = -loss_weight * (q_base.detach() * torch.log(gate_probs.clamp_min(1e-8))).sum()
                if head_anchor_lambda > 0.0:
                    pen = sum(torch.sum((p - ref) ** 2) for p, ref in zip(params, init_params))
                    loss = loss + 0.5 * head_anchor_lambda * pen
                prev_params = _clone_params(params)
                eff_lr = float(target_gate_lr) * lr_scale
                for g in optimizer.param_groups:
                    g["lr"] = eff_lr
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                for g in optimizer.param_groups:
                    g["lr"] = float(target_gate_lr)
                if head_anchor_radius > 0.0:
                    _project_params_ball(params, init_params, head_anchor_radius)
                step_delta_norm = _params_l2_diff(params, prev_params)
                param_delta_norms.append(step_delta_norm)
                effective_lr_sum += eff_lr
                update_steps += 1

            with torch.no_grad():
                post_top = int(torch.softmax(head(feat), dim=1)[0].argmax().item())
            eta_sum += eta
            class_eta_mass[h_i] += eta
            trace_writer.record(
                sample_id=sample_ids[i],
                source_state=h_i,
                best_expert=be_all[i],
                q_base_top=int(q_base.argmax().item()),
                prediction_top=int(q_base.argmax().item()),
                pre_update_top=pre_top,
                post_update_top=post_top,
                eta=eta,
                raw_eta=raw_eta,
                instant_support=s_i,
                anchor=anchor,
                source_prob_top=p_top,
                effective_lr=eff_lr,
                param_delta_norm=step_delta_norm,
                reliability=r_i,
                sufficiency=rho_i,
                updated=will_update,
            )

    trace_writer.close()
    head.eval()
    with torch.no_grad():
        after_preds = torch.softmax(head(test_features), dim=1).argmax(dim=1).cpu().tolist()
    after_metrics = _classification_summary(test_labels, after_preds, num_experts)
    net_disp = _params_l2_diff(params, init_params)

    result = {
        "protocol": "dsteg_v8_head_replay",
        "method": method,
        "seed": int(bundle["seed"]),
        "diagnostic": diagnostic_meta,
        "source_cache": bundle.get("source_cache"),
        "target_before_adaptation": before_metrics,
        "target": after_metrics,
        "adaptation": {
            "events": n_events,
            "accepted_events": accepted_events,
            "update_steps": update_steps,
            "policy_counts": dict(policy_counts),
            "feedback_mass": float(eta_sum),
            "class_feedback_mass": {str(k): float(v) for k, v in sorted(class_eta_mass.items())},
            "effective_lr_sum": float(effective_lr_sum),
            "param_delta_norm_sum": float(sum(param_delta_norms)),
            "param_delta_norm_mean": (
                float(sum(param_delta_norms) / len(param_delta_norms)) if param_delta_norms else 0.0
            ),
            "param_delta_norm_max": float(max(param_delta_norms)) if param_delta_norms else 0.0,
            "net_param_displacement": float(net_disp),
            "stream_order_sha256": bundle.get("stream_order_sha256"),
            "stream_index_order_sha256": bundle.get("stream_index_order_sha256"),
            "corroboration_guard": guard,
        },
        "adaptation_trace": {
            "path": str(output_dir / "adaptation_trace.jsonl"),
            "events": trace_writer.count,
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def verify_against_standard_run(replay_result: dict, reference_run_dir: Path, tol: float = 1e-4) -> dict:
    ref = json.loads((reference_run_dir / "metrics.json").read_text(encoding="utf-8"))
    ref_preds = ref["target"]["predictions"]
    rep_preds = replay_result["target"]["predictions"]
    exact_match = (ref_preds == rep_preds)
    acc_diff = abs(float(ref["target"]["accuracy"]) - float(replay_result["target"]["accuracy"]))
    eta_diff = abs(
        float(ref["adaptation"]["feedback_mass"])
        - float(replay_result["adaptation"]["feedback_mass"])
    )
    disp_ref = ref["adaptation"].get("net_param_displacement")
    disp_rep = replay_result["adaptation"].get("net_param_displacement")
    disp_diff = abs(float(disp_ref) - float(disp_rep)) if disp_ref is not None else None
    passed = exact_match and acc_diff <= tol and eta_diff <= 1e-3 and (disp_diff is None or disp_diff <= 1e-3)
    return {
        "passed": passed,
        "predictions_exact_match": exact_match,
        "accuracy_abs_diff": acc_diff,
        "feedback_mass_abs_diff": eta_diff,
        "net_param_displacement_abs_diff": disp_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="Verified frozen-feature head replay.")
    parser.add_argument("--bundle", required=True, help="Path to replay_bundle.pt")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", default="dsteg")
    parser.add_argument("--replay_mode", choices=["standard", "pf_mass", "shuffle_a"], default="standard")
    parser.add_argument("--target_gate_lr", type=float, default=1e-4)
    parser.add_argument("--target_optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--anchor_mode", choices=["default", "source_only", "product", "distinguished"], default="default")
    parser.add_argument("--reliability_step_scaling", type=int, default=0)
    parser.add_argument("--head_anchor_lambda", type=float, default=0.0)
    parser.add_argument("--head_anchor_radius", type=float, default=0.0)
    parser.add_argument("--state_balanced_feedback", type=int, default=0)
    parser.add_argument("--perm_seed", type=int, default=None)
    parser.add_argument("--block_size", type=int, default=100)
    parser.add_argument("--respect_guard", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verify_against", default="", help="Optional standard run_dir for equivalence verification")
    args = parser.parse_args()

    res = replay_from_bundle(
        Path(args.bundle),
        output_dir=Path(args.output_dir),
        method=args.method,
        replay_mode=args.replay_mode,
        target_gate_lr=args.target_gate_lr,
        target_optimizer=args.target_optimizer,
        anchor_mode=args.anchor_mode,
        reliability_step_scaling=bool(args.reliability_step_scaling),
        head_anchor_lambda=args.head_anchor_lambda,
        head_anchor_radius=args.head_anchor_radius,
        state_balanced_feedback=bool(args.state_balanced_feedback),
        perm_seed=args.perm_seed,
        block_size=args.block_size,
        respect_guard=bool(args.respect_guard),
        device_str=args.device,
    )
    print(
        f"[Replay] mode={args.replay_mode} method={args.method} "
        f"before_acc={res['target_before_adaptation']['accuracy']:.4f} "
        f"after_acc={res['target']['accuracy']:.4f} "
        f"updates={res['adaptation']['update_steps']} "
        f"net_disp={res['adaptation']['net_param_displacement']:.6f}"
    )
    if args.verify_against:
        check = verify_against_standard_run(res, Path(args.verify_against))
        (Path(args.output_dir) / "equivalence_check.json").write_text(
            json.dumps(check, indent=2), encoding="utf-8"
        )
        print(f"[Equivalence Check] {check}")
        if not check["passed"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
