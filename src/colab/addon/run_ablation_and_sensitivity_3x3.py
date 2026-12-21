"""3x3 representative-task fine-grained ablations, sensitivity configs, and steady-state benchmark."""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_dsteg
from colab.addon.addon_config import (
    ABLATION_SPECS,
    BENCHMARK_VARIANTS,
    SENSITIVITY_SPECS,
    atomic_write_json,
    classification_summary,
    compute_wfr_and_efa,
    seed_everything_deterministic,
)
from colab.addon.source_loader import (
    clone_event_for_cpu,
    extract_effective_classifier_state,
    load_v5_dsteg_source_cache,
    load_v5_sdalr_checkpoint,
)
from colab.protocol_config import SDALR_BATCH_SIZE, dataset_protocol
from colab.run_sdalr import adapt as adapt_sdalr, load_windows
from colab.target_orders import extract_dataset_indices_from_sample_ids
from data_provider.data_factory import data_provider
from utils.dynamic_note_evidence_memory import DynamicNoteEvidenceMemory
from utils.shared_resnet_head import (
    BASE_RATE,
    graph_balanced_target,
    parameter_distance,
    require_aligned,
    soft_coverage,
    verified_relative_anchor,
)
from utils.source_component_cache import restore_rng_state


def _clone_events_list(events) -> list:
    return [clone_event_for_cpu(ev) for ev in events]


def _fit_head_configurable(
    init_state: dict,
    features: torch.Tensor,
    feedback: list[dict],
    *,
    graph: bool,
    marginal: bool,
    target_interp: bool = True,
    balance_ratio: bool = True,
    trust_weight: bool = True,
    lr: float = BASE_RATE,
    train_labels_map: dict[int, int] | None = None,
) -> tuple[dict, dict]:
    """Configurable mirror of utils/shared_resnet_head.py fit_head for exact ablations."""
    classes, dims = init_state["weight"].shape
    head = nn.Linear(dims, classes)
    head.load_state_dict(init_state)
    optimizer = torch.optim.Adam(head.parameters(), lr=float(lr))
    source_logits = F.linear(features, init_state["weight"], init_state["bias"])
    source_prob = source_logits.softmax(dim=1).double()
    source_classes = source_logits.argmax(dim=1)
    source_wins = torch.zeros(classes, dtype=torch.int64)
    corroboration = torch.zeros_like(source_wins)
    evidence_mass = torch.zeros(classes, dtype=torch.float64)
    support_mass = torch.zeros_like(evidence_mass)
    source_mass = torch.ones_like(evidence_mass)
    feature_sum = torch.zeros(dims, dtype=torch.float64)
    weights = []
    trace_rows = []

    def offset(n):
        return (-0.5 * (classes * source_mass / (classes + n)).log()).float()

    for i, (x, event) in enumerate(zip(features, feedback, strict=True)):
        h = int(event["source_state"])
        s_t = event["instant_support"]
        s = float(s_t)
        anchor_t = event["anchor"]
        source = event["p_source"]
        expert = event["q_exp"]
        ratio = event["positive_ratio"]

        if not graph:
            target = source / source.sum().clamp_min(1e-8)
        elif target_interp and balance_ratio:
            target = graph_balanced_target(source, expert, anchor_t, ratio)
        elif (not target_interp) and balance_ratio:
            t = source / source.sum().clamp_min(1e-8)
            t = t / ratio.clamp_min(1).pow(0.5)
            target = t / t.sum().clamp_min(1e-8)
        elif target_interp and (not balance_ratio):
            t = torch.lerp(expert, source, anchor_t)
            target = t / t.sum().clamp_min(1e-8)
        else:
            target = source / source.sum().clamp_min(1e-8)

        correction = offset(i) if marginal else 0.0
        logits = head(x[None, :])[0] + correction
        effective_anchor = 1.0
        weight = 0.0
        if s > 0:
            if graph and trust_weight:
                effective_anchor = verified_relative_anchor(
                    anchor_t,
                    evidence_mass[h],
                    support_mass[h],
                    event["positive_admission"],
                )
            weight = s_t * effective_anchor
            rate = float(lr) * float(0.5 + 0.5 * effective_anchor)
            p = logits.softmax(dim=0)
            loss = -weight * (target * p.clamp_min(1e-8).log()).sum()
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            corroboration[h] += 1
            evidence_mass[h] += (s_t * anchor_t).clamp(0, 1)
            support_mass[h] += s_t
            weights.append(float(weight))

        if train_labels_map is not None:
            with torch.no_grad():
                after_top = int((head(x[None, :])[0] + correction).argmax())
            trace_rows.append(
                {
                    "sample_id": int(event["sample_id"]),
                    "q_base_top": int(target.argmax()),
                    "post_update_top": after_top,
                    "eta": float(weight),
                    "true_label": int(train_labels_map[int(event["sample_id"])]),
                }
            )
        feature_sum += x.double()
        source_mass += source_prob[i]
        source_wins[source_classes[i]] += 1

    n = len(features)
    blend, missing = soft_coverage(source_wins, corroboration, evidence_mass, n)
    weight_out = head.weight.detach().clone()
    bias_out = head.bias.detach().clone()
    if marginal:
        bias_out = torch.lerp(bias_out + offset(n), bias_out - weight_out @ (feature_sum / n).float(), blend)

    wfr_info = compute_wfr_and_efa(trace_rows) if train_labels_map is not None else {
        "accepted_events": sum(w > 0 for w in weights),
        "feedback_mass": float(sum(weights)),
        "wfr_weighted": None,
        "efa": None,
    }
    return {"weight": weight_out, "bias": bias_out}, {
        **wfr_info,
        "missing_states": missing,
        "center_fraction": float(blend if marginal else 0.0),
    }


def _evaluate_linear_state(state: dict, test_features: torch.Tensor, test_labels: list[int], classes: int) -> dict:
    with torch.no_grad():
        logits = F.linear(test_features, state["weight"], state["bias"])
        preds = logits.argmax(dim=1).tolist()
    return classification_summary(test_labels, preds, classes)


def _stream_events_into_memory(
    memory: DynamicNoteEvidenceMemory | None,
    events: list,
    num_experts: int,
) -> list[dict]:
    feedback = []
    for event in events:
        hypothesis = int(event.hypothesis_top)
        best = int(event.best_expert)
        top = float(event.p_source[hypothesis])
        support = (
            top * float(event.relative_gap) * math.exp(-max(float(event.e_robust[hypothesis]), 0.0))
            if hypothesis == best
            else 0.0
        )
        expert = torch.softmax(-event.e_robust, dim=0).detach().cpu().float()
        note_event = event.clone_for_cpu()
        source = note_event.p_source.float()
        reliability = sufficiency = 1.0
        ratio = torch.ones_like(source)
        verified = False
        if memory is not None:
            note_event.p_gate = torch.full_like(source, 1.0 / num_experts)
            result = memory.query_event(note_event)
            reliability = result["final_reliability"]
            sufficiency = result["final_confidence"]
            ratio = result["positive_ratio"]
            verified = result["positive_admission"]
            memory.commit_event(note_event, result)
        anchor = torch.tensor(reliability, dtype=torch.float32) * torch.tensor(sufficiency, dtype=torch.float32)
        feedback.append(
            {
                "sample_id": int(event.sample_id),
                "source_state": hypothesis,
                "best_expert": best,
                "instant_support": torch.tensor(support, dtype=torch.float32),
                "source_prob_top": top,
                "reliability": reliability,
                "sufficiency": sufficiency,
                "anchor": anchor,
                "positive_ratio": ratio,
                "positive_admission": verified,
                "p_source": source,
                "q_exp": expert,
            }
        )
    return feedback


def _build_configured_memory(
    *,
    num_experts: int,
    source_train_events: list,
    source_val_events: list,
    source_val_labels: list,
    seed: int,
    relation_mode: str = "learned",
    context_evolution: bool = True,
    cache_mode: str = "three",
    reflection: bool = True,
    ablate_contradiction: bool = False,
    ablate_confusion: bool = False,
    top_k: int = 10,
    link_top_l: int = 3,
    cache_capacity: int = 10,
    low_q: float = 0.30,
    high_q: float = 0.70,
) -> DynamicNoteEvidenceMemory:
    mem = DynamicNoteEvidenceMemory(
        num_states=int(num_experts),
        top_k=int(top_k),
        link_top_l=int(link_top_l),
        cache_capacity=int(cache_capacity),
        target_calibration_size=500,
        entropy_low_quantile=float(low_q),
        entropy_high_quantile=float(high_q),
        relation_threshold=0.5,
        relation_hidden_dim=128,
        relation_dropout=0.1,
        relation_mode=relation_mode,
        context_evolution=context_evolution,
        cache_mode=cache_mode,
        reflection=reflection,
        ablate_contradiction=ablate_contradiction,
        ablate_confusion=ablate_confusion,
        disable_reliability=False,
        event_log_max=0,
        memory_policy="m1_v5",
        source_only_calibration=True,
    )
    mem.fit_source_descriptor_transforms(_clone_events_list(source_train_events))
    mem.bootstrap_source(
        _clone_events_list(source_val_events),
        list(source_val_labels),
        relation_pairs=20000,
        relation_epochs=4,
        relation_lr=1e-3,
        seed=int(seed),
    )
    mem.freeze_target_calibration()
    return mem


def _memory_config_from_spec(spec: dict) -> dict:
    method = spec["method"]
    cfg = {
        "relation_mode": "learned",
        "context_evolution": True,
        "cache_mode": "three",
        "reflection": True,
        "ablate_contradiction": False,
        "ablate_confusion": False,
        "link_top_l": 3,
    }
    if method == "flat_event_memory" or method == "mcp_direct":
        cfg.update(relation_mode="similarity_only", context_evolution=False, link_top_l=0)
    elif method == "entropy_cache_only":
        cfg.update(cache_mode="entropy_only")
    elif method == "entropy_align_caches":
        cfg.update(cache_mode="entropy_align")
    elif method == "three_caches_no_reflection":
        cfg.update(cache_mode="three_no_reflection", reflection=False)
    elif method == "no_contradiction":
        cfg.update(ablate_contradiction=True)
    elif method == "no_confusion":
        cfg.update(ablate_confusion=True)
    elif method == "no_contradiction_and_confusion":
        cfg.update(ablate_contradiction=True, ablate_confusion=True)
    elif method == "rule_only_links":
        cfg.update(relation_mode="rule_only")
    elif method == "similarity_only_links":
        cfg.update(relation_mode="similarity_only")
    elif method == "learned_links_no_evolution":
        cfg.update(relation_mode="learned_no_evolution", context_evolution=False)
    elif method == "link_aware_direct_output":
        pass
    else:
        raise ValueError(f"Unknown memory method: {method}")
    return cfg


def extract_bundle_for_task(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    work_dir: Path,
    device_str: str = "auto",
    allow_cross_torch_sdalr_cache: bool = False,
) -> dict:
    """Extract frozen ResNet + MOMENT + RF events once on GPU/CPU for a 3x3 (task, seed)."""
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    seed_everything_deterministic(seed)

    args, payload, dsteg_digest, provider = load_v5_dsteg_source_cache(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        out_dir=work_dir,
        require_cache_hit=True,
    )
    accelerator = SimpleNamespace(device=device, print=print)
    generator = run_dsteg.MomentHierarchicalGenerator(args).to(accelerator.device).float()
    generator.load_state_dict(payload["generator_state"], strict=True)
    restore_rng_state(payload["rng_after_training"])
    run_dsteg.freeze_generator_for_target(generator)
    generator.eval()

    cached_events = payload["source_events"]
    if cached_events is None:
        raise RuntimeError(f"Missing source_events in v5 dsteg cache for {dataset}/{source}/s{seed}")
    source_train_events = cached_events["train"]["events"]
    source_val_events = cached_events["validation"]["events"]
    source_val_labels = cached_events["validation"]["labels"]
    restore_rng_state(cached_events["rng_after_events"])

    # Load shared ResNet strictly from cached v5 sdalr checkpoint
    sdalr_model, sdalr_payload, sdalr_digest, sdalr_hit = load_v5_sdalr_checkpoint(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        device=accelerator.device,
        require_cache_hit=True,
        allow_cross_torch_sdalr_cache=allow_cross_torch_sdalr_cache,
    )
    sdalr_model.eval().requires_grad_(False)
    init_state = extract_effective_classifier_state(sdalr_model)

    def _resnet_features(split: str):
        adapt = split == "train"
        loader = load_windows(
            dataset, target, split, data_root, seed, SDALR_BATCH_SIZE,
            labeled=not adapt, ordered=adapt, with_ids=not adapt,
        )
        feats, ids, lbls = [], [], []
        with torch.no_grad():
            for windows, *fields in loader:
                feats.append(sdalr_model(windows.to(accelerator.device))[0].cpu().float())
                ids.extend(int(v) for v in fields[-1].tolist())
                if not adapt:
                    lbls.extend(int(v) for v in fields[0].tolist())
        return torch.cat(feats, dim=0), ids, lbls

    train_feats, resnet_train_ids, _ = _resnet_features("train")
    test_feats, resnet_test_ids, test_labels = _resnet_features("test")

    # Target MOMENT+RF events in exact causal order (train + test)
    target_train_args = run_dsteg.make_target_args(args)
    target_train_args.batch_size = 1
    target_test_args = run_dsteg.make_target_args(args)
    target_test_args.batch_size = int(args.batch_size)
    _, target_train_loader = data_provider(target_train_args, "train")
    _, target_test_loader = data_provider(target_test_args, "test")

    train_events, train_ids = [], []
    with torch.no_grad():
        for batch in target_train_loader:
            batch_x, batch_y, _, ids = run_dsteg.unpack_batch(batch)
            events = run_dsteg.expert_events(
                generator, provider, batch_x.to(accelerator.device, dtype=torch.float32),
                batch_y.to(accelerator.device, dtype=torch.float32), None, ids, accelerator,
                model_comment=args.model_comment,
            )
            if len(events) != 1:
                raise RuntimeError("Expected 1 MOMENT event per batch")
            ev = events[0].clone_for_cpu()
            train_events.append(ev)
            train_ids.append(int(ev.sample_id))
    require_aligned(resnet_train_ids, train_ids, "train")

    test_events, moment_test_ids, moment_test_labels = [], [], []
    with torch.no_grad():
        for batch in target_test_loader:
            batch_x, batch_y, batch_labels, ids = run_dsteg.unpack_batch(batch)
            events = run_dsteg.expert_events(
                generator, provider, batch_x.to(accelerator.device, dtype=torch.float32),
                batch_y.to(accelerator.device, dtype=torch.float32), None, ids, accelerator,
                model_comment=args.model_comment,
            )
            for ev in events:
                test_events.append(ev.clone_for_cpu())
            moment_test_ids.extend(run_dsteg.sample_id_list(ids, len(batch_labels)))
            moment_test_labels.extend(int(v) for v in batch_labels.tolist())
    require_aligned(resnet_test_ids, moment_test_ids, "test")
    if test_labels != moment_test_labels:
        raise RuntimeError("ResNet and MOMENT test labels differ")

    # Offline train labels STRICTLY for post-adaptation WFR/EFA audit only
    lbl_loader = load_windows(
        dataset, target, "train", data_root, seed, SDALR_BATCH_SIZE,
        labeled=True, ordered=True, with_ids=True,
    )
    train_labels_map = {}
    for _, lbls, sids in lbl_loader:
        for sid, lbl in zip(sids.tolist(), lbls.tolist()):
            train_labels_map[int(sid)] = int(lbl)

    return {
        "dataset": dataset,
        "source": source,
        "target": target,
        "seed": int(seed),
        "num_experts": int(args.num_experts),
        "dsteg_digest": dsteg_digest,
        "sdalr_digest": sdalr_digest,
        "init_state": init_state,
        "train_feats": train_feats,
        "test_feats": test_feats,
        "test_labels": test_labels,
        "train_events": train_events,
        "test_events": test_events,
        "train_labels_map": train_labels_map,
        "source_train_events": source_train_events,
        "source_val_events": source_val_events,
        "source_val_labels": source_val_labels,
        "rng_after_events": cached_events["rng_after_events"],
    }


def verify_0_sample_equivalence(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    full_preds: list[int],
    pf_preds: list[int],
    pf_plus_preds: list[int],
    test_labels: list[int],
    v5_completed_dir: Path | None,
) -> dict:
    if v5_completed_dir is None or not v5_completed_dir.is_dir():
        return {"verified": False, "reason": "v5_completed_dir_not_provided"}
    safe_src = source.replace("/", "_")
    safe_tgt = target.replace("/", "_")
    prefix_full = f"A_{dataset}_{safe_src}_to_{safe_tgt}_full_r0_s{seed}_"
    prefix_pf = f"A_{dataset}_{safe_src}_to_{safe_tgt}_pf_s{seed}_"
    full_dirs = [d for d in v5_completed_dir.iterdir() if d.is_dir() and d.name.startswith(prefix_full)]
    pf_dirs = [d for d in v5_completed_dir.iterdir() if d.is_dir() and d.name.startswith(prefix_pf)]
    if len(full_dirs) != 1 or len(pf_dirs) != 1:
        raise FileNotFoundError(f"Expected 1 full_r0 & 1 pf dir in {v5_completed_dir} for {dataset} {source}->{target} s{seed}")

    v5_full = json.loads((full_dirs[0] / "metrics.json").read_text(encoding="utf-8"))
    v5_pf = json.loads((pf_dirs[0] / "metrics.json").read_text(encoding="utf-8"))

    checks = {}
    for label, got, expected, exp_labels in (
        ("full_dsteg", full_preds, v5_full["target"]["predictions"], v5_full["target"]["labels"]),
        ("pf_instantaneous", pf_preds, v5_pf["target"]["predictions"], v5_pf["target"]["labels"]),
        ("wo_graph_pf_plus", pf_plus_preds, v5_pf["matched_pf_plus"]["predictions"], v5_pf["matched_pf_plus"]["labels"]),
    ):
        if test_labels != exp_labels:
            raise AssertionError(f"Test label mismatch vs v5 for {label} ({dataset} {source}->{target} s{seed})")
        diffs = sum(int(a != b) for a, b in zip(got, expected))
        if diffs != 0:
            raise AssertionError(
                f"0-sample equivalence FAILED for {label} ({dataset} {source}->{target} s{seed}): "
                f"{diffs}/{len(got)} prediction differences vs v5 ({full_dirs[0].name})"
            )
        checks[label] = {"diff_samples": 0, "total_samples": len(got)}
    return {"verified": True, "v5_full_run": full_dirs[0].name, "v5_pf_run": pf_dirs[0].name, "checks": checks}


def run_ablation_sensitivity_bundle(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    work_dir: Path,
    v5_completed_dir: Path | None = None,
    device_str: str = "auto",
    allow_cross_torch_sdalr_cache: bool = False,
) -> tuple[dict, dict, dict]:
    started = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    bundle = extract_bundle_for_task(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        work_dir=work_dir,
        device_str=device_str,
        allow_cross_torch_sdalr_cache=allow_cross_torch_sdalr_cache,
    )
    print(
        f"  [3x3 Extract] {dataset} {source}->{target} s{seed} device={device_str} "
        f"train={len(bundle['train_events'])} test={len(bundle['test_events'])} "
        f"extract_sec={time.monotonic() - started:.1f}s",
        flush=True,
    )
    classes = bundle["num_experts"]
    init_state = bundle["init_state"]
    train_feats = bundle["train_feats"]
    test_feats = bundle["test_feats"]
    test_labels = bundle["test_labels"]
    train_labels_map = bundle["train_labels_map"]

    # Build nominal memory & feedback once using exact v5 post-source-events RNG state
    restore_rng_state(bundle["rng_after_events"])
    nominal_mem = _build_configured_memory(
        num_experts=classes,
        source_train_events=bundle["source_train_events"],
        source_val_events=bundle["source_val_events"],
        source_val_labels=bundle["source_val_labels"],
        seed=seed,
    )
    nominal_feedback = _stream_events_into_memory(nominal_mem, bundle["train_events"], classes)
    pf_feedback = _stream_events_into_memory(None, bundle["train_events"], classes)

    ablation_results = {}
    for spec in ABLATION_SPECS:
        name = spec["name"]
        kind = spec["kind"]
        if kind == "head":
            state, audit = _fit_head_configurable(
                init_state,
                train_feats,
                nominal_feedback if spec["graph"] else pf_feedback,
                graph=spec["graph"],
                marginal=spec["marginal"],
                target_interp=spec.get("target_interp", True),
                balance_ratio=spec.get("balance_ratio", True),
                trust_weight=spec.get("trust_weight", True),
                lr=spec.get("lr", BASE_RATE),
                train_labels_map=train_labels_map,
            )
            ev = _evaluate_linear_state(state, test_feats, test_labels, classes)
            mem_active = len(nominal_mem.active_notes) if spec["graph"] else 0
            ablation_results[name] = {**ev, **audit, "active_notes": mem_active}
        elif kind == "memory":
            cfg = _memory_config_from_spec(spec)
            restore_rng_state(bundle["rng_after_events"])
            mem = _build_configured_memory(
                num_experts=classes,
                source_train_events=bundle["source_train_events"],
                source_val_events=bundle["source_val_events"],
                source_val_labels=bundle["source_val_labels"],
                seed=seed,
                **cfg,
            )
            fb = _stream_events_into_memory(mem, bundle["train_events"], classes)
            state, audit = _fit_head_configurable(
                init_state, train_feats, fb, graph=True, marginal=True, train_labels_map=train_labels_map,
            )
            ev = _evaluate_linear_state(state, test_feats, test_labels, classes)
            ablation_results[name] = {**ev, **audit, "active_notes": len(mem.active_notes)}
        elif kind == "direct":
            cfg = _memory_config_from_spec(spec)
            restore_rng_state(bundle["rng_after_events"])
            mem = _build_configured_memory(
                num_experts=classes,
                source_train_events=bundle["source_train_events"],
                source_val_events=bundle["source_val_events"],
                source_val_labels=bundle["source_val_labels"],
                seed=seed,
                **cfg,
            )
            _stream_events_into_memory(mem, bundle["train_events"], classes)
            gate_probs_all = F.linear(test_feats, init_state["weight"], init_state["bias"]).softmax(dim=1)
            preds = []
            for idx, ev_test in enumerate(bundle["test_events"]):
                ev_copy = ev_test.clone_for_cpu()
                ev_copy.metadata["refine_domain"] = "target_test"
                ev_copy.p_gate = gate_probs_all[idx].detach().cpu().float()
                q_res = mem.query_event(ev_copy)
                pred_dist = run_dsteg.direct_prediction(gate_probs_all[idx], q_res, spec["method"])
                preds.append(int(pred_dist.argmax()))
            ev = classification_summary(test_labels, preds, classes)
            ablation_results[name] = {
                **ev,
                "accepted_events": 0,
                "feedback_mass": 0.0,
                "wfr_weighted": None,
                "efa": None,
                "active_notes": len(mem.active_notes),
            }
        else:
            raise ValueError(kind)

    equiv = verify_0_sample_equivalence(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        full_preds=ablation_results["full_dsteg"]["predictions"],
        pf_preds=ablation_results["pf_instantaneous"]["predictions"],
        pf_plus_preds=ablation_results["wo_graph_pf_plus"]["predictions"],
        test_labels=test_labels,
        v5_completed_dir=v5_completed_dir,
    )
    print(
        f"  [3x3 Equiv] verified={equiv.get('verified')} checks={equiv.get('checks')}",
        flush=True,
    )

    sensitivity_results = {
        "nominal_k10_m10_q30_70": {
            "top_k": 10,
            "cache_capacity": 10,
            "low_q": 0.30,
            "high_q": 0.70,
            **{k: ablation_results["full_dsteg"][k] for k in ("accuracy", "macro_f1", "wfr_weighted", "efa", "active_notes")},
        }
    }
    for spec in SENSITIVITY_SPECS:
        restore_rng_state(bundle["rng_after_events"])
        mem = _build_configured_memory(
            num_experts=classes,
            source_train_events=bundle["source_train_events"],
            source_val_events=bundle["source_val_events"],
            source_val_labels=bundle["source_val_labels"],
            seed=seed,
            top_k=spec["top_k"],
            cache_capacity=spec["cache_capacity"],
            low_q=spec["low_q"],
            high_q=spec["high_q"],
        )
        fb = _stream_events_into_memory(mem, bundle["train_events"], classes)
        state, audit = _fit_head_configurable(
            init_state, train_feats, fb, graph=True, marginal=True, train_labels_map=train_labels_map,
        )
        ev = _evaluate_linear_state(state, test_feats, test_labels, classes)
        sensitivity_results[spec["name"]] = {
            "top_k": spec["top_k"],
            "cache_capacity": spec["cache_capacity"],
            "low_q": spec["low_q"],
            "high_q": spec["high_q"],
            **ev,
            **audit,
            "active_notes": len(mem.active_notes),
        }

    elapsed = round(time.monotonic() - started, 3)
    meta = {
        "dataset": dataset,
        "source": source,
        "target_domain": target,
        "seed": int(seed),
        "target_evaluation_split": "test",
        "dsteg_source_digest": bundle["dsteg_digest"],
        "sdalr_source_digest": bundle["sdalr_digest"],
        "equivalence_check": equiv,
        "elapsed_sec": elapsed,
    }
    ablation_payload = {**meta, "results": ablation_results}
    sensitivity_payload = {**meta, "results": sensitivity_results}
    return ablation_payload, sensitivity_payload, equiv


def run_steady_state_benchmark(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    work_dir: Path,
    warmup_windows: int = 100,
    device_str: str = "auto",
    allow_cross_torch_sdalr_cache: bool = False,
) -> dict:
    """Measure steady-state per-event latency (mean, p50, p95 ms), peak VRAM, and active memory size."""
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    seed_everything_deterministic(seed)

    args, payload, dsteg_digest, provider = load_v5_dsteg_source_cache(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        out_dir=work_dir,
        require_cache_hit=True,
    )
    accelerator = SimpleNamespace(device=device, print=print)
    generator = run_dsteg.MomentHierarchicalGenerator(args).to(accelerator.device).float()
    generator.load_state_dict(payload["generator_state"], strict=True)
    run_dsteg.freeze_generator_for_target(generator)
    generator.eval()

    cached_events = payload["source_events"]
    target_train_args = run_dsteg.make_target_args(args)
    target_train_args.batch_size = 1
    _, target_train_loader = data_provider(target_train_args, "train")
    raw_batches = [batch for batch in target_train_loader]

    sdalr_model, _, sdalr_digest, _ = load_v5_sdalr_checkpoint(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        device=accelerator.device,
        require_cache_hit=True,
        allow_cross_torch_sdalr_cache=allow_cross_torch_sdalr_cache,
    )
    sdalr_model.eval().requires_grad_(False)
    init_state = extract_effective_classifier_state(sdalr_model)
    classes = int(args.num_experts)

    def _sync():
        if accelerator.device.type == "cuda":
            torch.cuda.synchronize(accelerator.device)

    results = {}
    for variant in BENCHMARK_VARIANTS:
        if accelerator.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(accelerator.device)
        if variant == "sdalr_stream":
            target_ordered = load_windows(
                dataset, target, "train", data_root, seed, SDALR_BATCH_SIZE, labeled=False, ordered=True,
            )
            m_clone = copy.deepcopy(sdalr_model).to(accelerator.device)
            m_clone.requires_grad_(True)
            _sync()
            t0 = time.perf_counter()
            adapt_sdalr(
                m_clone,
                target_ordered,
                mode="stream",
                epochs=1,
                batch_size=SDALR_BATCH_SIZE,
                device=accelerator.device,
                rng=torch.Generator().manual_seed(int(seed) + 1),
            )
            _sync()
            total_s = time.perf_counter() - t0
            n_win = len(target_ordered.dataset)
            peak_mib = float(torch.cuda.max_memory_allocated(accelerator.device) / (1024**2)) if accelerator.device.type == "cuda" else 0.0
            mean_ms = total_s * 1000.0 / max(n_win, 1)
            results[variant] = {
                "windows": n_win,
                "total_sec": total_s,
                "mean_ms_per_window": mean_ms,
                "p50_ms_per_window": None,
                "p95_ms_per_window": None,
                "throughput_wps": n_win / max(total_s, 1e-9),
                "peak_vram_mib": peak_mib,
                "active_notes": 0,
                "active_index_cap": 0,
                "active_memory_mib": 0.0,
            }
            print(
                f"  [Bench] {dataset} {source}->{target} s{seed} {variant}: "
                f"mean={mean_ms:.2f}ms/win total={total_s:.2f}s vram={peak_mib:.1f}MiB mem=0.000MiB",
                flush=True,
            )
            continue

        mem = None
        if variant == "flat_event_memory":
            restore_rng_state(cached_events["rng_after_events"])
            mem = _build_configured_memory(
                num_experts=classes,
                source_train_events=cached_events["train"]["events"],
                source_val_events=cached_events["validation"]["events"],
                source_val_labels=cached_events["validation"]["labels"],
                seed=seed,
                relation_mode="similarity_only",
                context_evolution=False,
                link_top_l=0,
            )
        elif variant == "full_dsteg":
            restore_rng_state(cached_events["rng_after_events"])
            mem = _build_configured_memory(
                num_experts=classes,
                source_train_events=cached_events["train"]["events"],
                source_val_events=cached_events["validation"]["events"],
                source_val_labels=cached_events["validation"]["labels"],
                seed=seed,
            )

        head = nn.Linear(init_state["weight"].shape[1], classes)
        head.load_state_dict(init_state)
        optimizer = torch.optim.Adam(head.parameters(), lr=BASE_RATE)
        latencies_ms = []
        total_t0 = time.perf_counter()
        for step_idx, batch in enumerate(raw_batches):
            batch_x, batch_y, _, ids = run_dsteg.unpack_batch(batch)
            _sync()
            t_start = time.perf_counter()
            bx = batch_x.to(accelerator.device, dtype=torch.float32)
            by = batch_y.to(accelerator.device, dtype=torch.float32)
            with torch.no_grad():
                feat = sdalr_model(bx.transpose(1, 2).contiguous())[0].cpu().float()[0]
                ev = run_dsteg.expert_events(
                    generator, provider, bx, by, None, ids, accelerator, model_comment=args.model_comment,
                )[0]
            h = int(ev.hypothesis_top)
            b = int(ev.best_expert)
            top = float(ev.p_source[h])
            s = top * float(ev.relative_gap) * math.exp(-max(float(ev.e_robust[h]), 0.0)) if h == b else 0.0
            exp = torch.softmax(-ev.e_robust, dim=0).detach().cpu().float()
            note_ev = ev.clone_for_cpu()
            src = note_ev.p_source.float()
            rel = suf = 1.0
            ratio = torch.ones_like(src)
            if mem is not None:
                note_ev.p_gate = torch.full_like(src, 1.0 / classes)
                res = mem.query_event(note_ev)
                rel = res["final_reliability"]
                suf = res["final_confidence"]
                ratio = res["positive_ratio"]
                mem.commit_event(note_ev, res)
            anchor = float(rel) * float(suf)
            target_prob = graph_balanced_target(src, exp, anchor, ratio) if mem is not None else src / src.sum().clamp_min(1e-8)
            if s > 0:
                eff_a = anchor if mem is not None else 1.0
                w = s * eff_a
                logits = head(feat[None, :])[0]
                p = logits.softmax(dim=0)
                loss = -w * (target_prob * p.clamp_min(1e-8).log()).sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            _sync()
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            if step_idx >= int(warmup_windows):
                latencies_ms.append(dt_ms)
        _sync()
        total_s = time.perf_counter() - total_t0
        peak_mib = float(torch.cuda.max_memory_allocated(accelerator.device) / (1024**2)) if accelerator.device.type == "cuda" else 0.0

        active_mib = 0.0
        active_notes = 0
        active_cap = 0
        if mem is not None:
            active_notes = len(mem.active_notes)
            active_cap = int(mem.active_index_cap)
            active_ids = set(mem.active_notes.keys())
            compact = {
                "active_notes": {nid: mem.active_notes[nid].state_dict() for nid in active_ids},
                "caches": mem.state_dict()["caches"],
                "edges": {lid: dict(nbrs) for lid, nbrs in mem.edges.items() if lid in active_ids},
                "source_prototypes": mem.state_dict()["source_prototypes"],
                "target_prototypes": mem.state_dict()["target_prototypes"],
            }
            active_mib = len(json.dumps(compact, separators=(",", ":")).encode("utf-8")) / (1024**2)

        arr = np.asarray(latencies_ms if latencies_ms else [total_s * 1000.0 / max(len(raw_batches), 1)], dtype=np.float64)
        mean_ms = float(arr.mean())
        results[variant] = {
            "windows": len(raw_batches),
            "post_warmup_windows": len(latencies_ms),
            "total_sec": total_s,
            "mean_ms_per_window": mean_ms,
            "p50_ms_per_window": float(np.percentile(arr, 50)),
            "p95_ms_per_window": float(np.percentile(arr, 95)),
            "throughput_wps": 1000.0 / max(mean_ms, 1e-9),
            "peak_vram_mib": peak_mib,
            "active_notes": int(active_notes),
            "active_index_cap": int(active_cap),
            "active_memory_mib": float(active_mib),
        }
        print(
            f"  [Bench] {dataset} {source}->{target} s{seed} {variant}: "
            f"mean={mean_ms:.2f}ms/win p50={results[variant]['p50_ms_per_window']:.2f}ms "
            f"p95={results[variant]['p95_ms_per_window']:.2f}ms vram={peak_mib:.1f}MiB mem={active_mib:.3f}MiB",
            flush=True,
        )

    return {
        "dataset": dataset,
        "source": source,
        "target_domain": target,
        "seed": int(seed),
        "device": str(accelerator.device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "warmup_windows": int(warmup_windows),
        "dsteg_source_digest": dsteg_digest,
        "sdalr_source_digest": sdalr_digest,
        "results": results,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("bundle_3x3", "benchmark"), required=True)
    p.add_argument("--dataset", choices=("cwru", "pu", "kaist"), required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--source_cache_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--v5_completed_dir", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--allow_cross_torch_sdalr_cache", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "bundle_3x3":
        abl, sens, equiv = run_ablation_sensitivity_bundle(
            dataset=args.dataset,
            source=args.source,
            target=args.target,
            seed=args.seed,
            data_root=args.data_root,
            source_cache_dir=args.source_cache_dir,
            work_dir=args.output_dir,
            v5_completed_dir=args.v5_completed_dir,
            device_str=args.device,
            allow_cross_torch_sdalr_cache=args.allow_cross_torch_sdalr_cache,
        )
        atomic_write_json(args.output_dir / "ablation_3x3_metrics.json", abl)
        atomic_write_json(args.output_dir / "sensitivity_3x3_metrics.json", sens)
        atomic_write_json(args.output_dir / "equivalence_check.json", equiv)
        print(
            f"[3x3 Bundle] {args.dataset} {args.source}->{args.target} s{args.seed} "
            f"full={abl['results']['full_dsteg']['accuracy']:.4f} equiv={equiv.get('verified')}"
        )
    else:
        bench = run_steady_state_benchmark(
            dataset=args.dataset,
            source=args.source,
            target=args.target,
            seed=args.seed,
            data_root=args.data_root,
            source_cache_dir=args.source_cache_dir,
            work_dir=args.output_dir,
            device_str=args.device,
            allow_cross_torch_sdalr_cache=args.allow_cross_torch_sdalr_cache,
        )
        atomic_write_json(args.output_dir / "benchmark_metrics.json", bench)
        print(f"[Benchmark] {args.dataset} {args.source}->{args.target} s{args.seed} done")


if __name__ == "__main__":
    main()
