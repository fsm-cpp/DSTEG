"""Unified 1D-ResNet-18 external baselines on v5 frozen source checkpoints (Conf-only, ACP, Tent, SHOT, DANN, CDAN)."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.addon.addon_config import (
    BASELINE_VARIANTS,
    atomic_write_json,
    classification_summary,
    compute_wfr_and_efa,
    seed_everything_deterministic,
)
from colab.addon.source_loader import extract_effective_classifier_state, load_v5_sdalr_checkpoint
from colab.protocol_config import SDALR_BATCH_SIZE, dataset_protocol
from colab.run_sdalr import evaluate as evaluate_sdalr, load_windows
from colab.target_orders import extract_dataset_indices_from_sample_ids, sha256_lines


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weight: float):
        ctx.weight = float(weight)
        return values.view_as(values)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.weight * grad_output, None


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


@contextmanager
def safe_batchnorm_for_single_sample(bn_modules: list[nn.Module], batch_len: int):
    """Switch trainable BatchNorm1d layers to eval() on tail batches of size 1 so variance doesn't NaN/crash."""
    if int(batch_len) > 1 or not bn_modules:
        yield
        return
    prev = [m.training for m in bn_modules]
    for m in bn_modules:
        m.eval()
    try:
        yield
    finally:
        for m, was_training in zip(bn_modules, prev):
            m.train(was_training)


def _cycle_loader(loader):
    while True:
        yield from loader


@torch.no_grad()
def _extract_frozen_sdalr_features(model, loader, device, *, with_labels: bool):
    model.eval()
    feats, ids, labels = [], [], []
    for batch in loader:
        windows = batch[0]
        feat, _ = model(windows.to(device))
        feats.append(feat.detach().cpu().float())
        ids.extend(int(v) for v in batch[-1].tolist())
        if with_labels:
            labels.extend(int(v) for v in batch[1].tolist())
    return torch.cat(feats, dim=0), ids, labels


@torch.no_grad()
def _compute_source_prototypes(model, source_loader, classes: int, device: torch.device) -> torch.Tensor:
    model.eval()
    sums = None
    counts = torch.zeros(classes, dtype=torch.float32, device=device)
    for windows, labels in source_loader:
        feat, _ = model(windows.to(device))
        if sums is None:
            sums = torch.zeros(classes, feat.shape[1], dtype=torch.float32, device=device)
        lbl = labels.to(device=device, dtype=torch.long)
        sums.index_add_(0, lbl, feat)
        counts.index_add_(0, lbl, torch.ones_like(lbl, dtype=torch.float32))
    return F.normalize(sums / counts.unsqueeze(1).clamp_min(1.0), dim=1)


def _offline_label_map(dataset: str, target: str, data_root: Path, seed: int) -> dict[int, int]:
    """Read target train labels strictly AFTER adaptation finishes for offline WFR_w/EFA_w audit only."""
    loader = load_windows(
        dataset, target, "train", data_root, seed, SDALR_BATCH_SIZE,
        labeled=True, ordered=True, with_ids=True,
    )
    mapping = {}
    for _, labels, sids in loader:
        for sid, lbl in zip(sids.tolist(), labels.tolist()):
            mapping[int(sid)] = int(lbl)
    return mapping


def _adapt_conf_only(init_state: dict, train_feats: torch.Tensor, train_ids: list[int], num_classes: int):
    w0, b0 = init_state["weight"], init_state["bias"]
    head = nn.Linear(w0.shape[1], num_classes)
    head.load_state_dict(init_state, strict=True)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
    head.train()
    trace = []
    for feat, sid in zip(train_feats, train_ids, strict=True):
        with torch.no_grad():
            p0 = F.linear(feat[None, :], w0, b0)[0].softmax(dim=0)
            h = int(p0.argmax())
            eta = float(p0[h])
        p_head = head(feat[None, :])[0].softmax(dim=0)
        loss = -eta * (p0 * p_head.clamp_min(1e-8).log()).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            post_top = int(head(feat[None, :])[0].argmax())
        trace.append({"sample_id": int(sid), "q_base_top": h, "post_update_top": post_top, "eta": eta})
    state = {"weight": head.weight.detach().clone(), "bias": head.bias.detach().clone()}
    return state, trace


def _adapt_acp_style(
    init_state: dict,
    source_protos: torch.Tensor,
    train_feats: torch.Tensor,
    train_ids: list[int],
    num_classes: int,
    *,
    warmup_size: int = 500,
    temperature: float = 0.1,
    threshold: float = 0.70,
    momentum: float = 0.90,
):
    w0, b0 = init_state["weight"], init_state["bias"]
    protos = source_protos.cpu().clone()
    norm_feats = F.normalize(train_feats, dim=1)

    # Phase 1: ACP warmup on first min(500, N) unlabeled events (prototype-only update, 0 head updates)
    for idx in range(min(int(warmup_size), len(norm_feats))):
        f = norm_feats[idx]
        proto_probs = torch.softmax((f @ protos.T) / temperature, dim=0)
        p_conf, p_lbl = proto_probs.max(dim=0)
        gate_probs = F.linear(train_feats[idx : idx + 1], w0, b0)[0].softmax(dim=0)
        g_conf, g_lbl = gate_probs.max(dim=0)
        if int(p_lbl) == int(g_lbl) and min(float(p_conf), float(g_conf)) >= threshold:
            c = int(p_lbl)
            protos[c] = F.normalize(momentum * protos[c] + (1.0 - momentum) * f, dim=0)

    # Phase 2: 1-pass streaming head adaptation
    head = nn.Linear(w0.shape[1], num_classes)
    head.load_state_dict(init_state, strict=True)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
    head.train()
    trace = []
    for feat, nf, sid in zip(train_feats, norm_feats, train_ids, strict=True):
        with torch.no_grad():
            proto_probs = torch.softmax((nf @ protos.T) / temperature, dim=0)
            conf, pseudo = proto_probs.max(dim=0)
            pseudo_i = int(pseudo)
            conf_f = float(conf)
        logits = head(feat[None, :])[0]
        probs = logits.softmax(dim=0)
        head_lbl = int(probs.detach().argmax())
        eta = 0.0
        if head_lbl == pseudo_i and conf_f >= threshold:
            eta = conf_f
            loss = -eta * probs[pseudo_i].clamp_min(1e-8).log()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                protos[pseudo_i] = F.normalize(momentum * protos[pseudo_i] + (1.0 - momentum) * nf, dim=0)
        with torch.no_grad():
            post_top = int(head(feat[None, :])[0].argmax())
        trace.append({"sample_id": int(sid), "q_base_top": pseudo_i, "post_update_top": post_top, "eta": eta})

    state = {"weight": head.weight.detach().clone(), "bias": head.bias.detach().clone()}
    return state, trace


def run_single_baseline(
    *,
    variant: str,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    device_str: str = "auto",
    require_cache_hit: bool = True,
    allow_cross_torch_sdalr_cache: bool = False,
) -> tuple[dict, list[int]]:
    if variant not in BASELINE_VARIANTS:
        raise ValueError(f"Unknown baseline variant: {variant}")
    started = time.monotonic()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    seed_everything_deterministic(seed)

    spec = dataset_protocol(dataset)
    classes = int(spec["num_experts"])
    minibatch_size = int(spec["batch_size"])

    model, payload, digest, hit = load_v5_sdalr_checkpoint(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        device=device,
        require_cache_hit=require_cache_hit,
        allow_cross_torch_sdalr_cache=allow_cross_torch_sdalr_cache,
    )

    test_loader = load_windows(dataset, target, "test", data_root, seed, SDALR_BATCH_SIZE, labeled=True)
    adapt_batch_size = SDALR_BATCH_SIZE if variant in ("conf_only", "acp_style") else minibatch_size
    target_train_ordered = load_windows(
        dataset, target, "train", data_root, seed, adapt_batch_size, labeled=False, ordered=True,
    )

    if variant in ("conf_only", "acp_style"):
        init_state = extract_effective_classifier_state(model)
        # Ensure exact stream consumption order before feature extraction
        train_feats, train_ids, _ = _extract_frozen_sdalr_features(model, target_train_ordered, device, with_labels=False)
        test_loader_ids = load_windows(
            dataset, target, "test", data_root, seed, SDALR_BATCH_SIZE, labeled=True, with_ids=True,
        )
        test_feats, _, test_labels = _extract_frozen_sdalr_features(model, test_loader_ids, device, with_labels=True)
        with torch.no_grad():
            before_preds = F.linear(test_feats, init_state["weight"], init_state["bias"]).argmax(dim=1).tolist()
        before = classification_summary(test_labels, before_preds, classes)

        if variant == "conf_only":
            adapted_state, trace = _adapt_conf_only(init_state, train_feats, train_ids, classes)
            meta = {"accesses_source_batches": False, "trainable_module": "linear_head_only", "batch_size": 1, "lr": 1e-4}
        else:
            src_loader = load_windows(dataset, source, "train", data_root, seed, SDALR_BATCH_SIZE, labeled=True)
            src_protos = _compute_source_prototypes(model, src_loader, classes, device)
            adapted_state, trace = _adapt_acp_style(init_state, src_protos, train_feats, train_ids, classes)
            meta = {"accesses_source_batches": False, "trainable_module": "linear_head_only", "batch_size": 1, "lr": 1e-4, "warmup_events": min(500, len(train_ids))}

        with torch.no_grad():
            after_preds = F.linear(test_feats, adapted_state["weight"], adapted_state["bias"]).argmax(dim=1).tolist()
        after = classification_summary(test_labels, after_preds, classes)

        # Offline post-adaptation feedback audit ONLY
        lbl_map = _offline_label_map(dataset, target, data_root, seed)
        for row in trace:
            row["true_label"] = lbl_map[int(row["sample_id"])]
        audit = compute_wfr_and_efa(trace)
        order = train_ids
        adaptation = {
            "events": len(order),
            "accepted_events": audit["accepted_events"],
            "update_steps": audit["accepted_events"],
            "feedback_mass": audit["feedback_mass"],
            "wfr_weighted": audit["wfr_weighted"],
            "efa": audit["efa"],
            **meta,
        }
    else:
        # Match run_sdalr.py deterministic dropout/loader RNG (+1 after source)
        torch.manual_seed(int(seed) + 1)
        before = evaluate_sdalr(model, test_loader, classes, device)
        order = []
        torch.manual_seed(int(seed) + 1)
        if variant == "tent_style":
            for p in model.parameters():
                p.requires_grad = False
            bn_modules, bn_params = [], []
            for m in model.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.train()
                    if m.weight is not None:
                        m.weight.requires_grad = True
                        bn_params.append(m.weight)
                    if m.bias is not None:
                        m.bias.requires_grad = True
                        bn_params.append(m.bias)
                    bn_modules.append(m)
            optimizer = torch.optim.Adam(bn_params, lr=1e-3)
            model.eval()
            for m in bn_modules:
                m.train()
            steps = 0
            for windows, sids in target_train_ordered:
                order.extend(int(v) for v in sids.tolist())
                with safe_batchnorm_for_single_sample(bn_modules, len(windows)):
                    _, logits = model(windows.to(device))
                probs = torch.softmax(logits, dim=1)
                loss = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                steps += 1
            meta = {"accesses_source_batches": False, "trainable_module": "batch_norm_affine", "batch_size": minibatch_size, "lr": 1e-3}
        elif variant == "shot_style":
            src_loader = load_windows(dataset, source, "train", data_root, seed, SDALR_BATCH_SIZE, labeled=True)
            protos = _compute_source_prototypes(model, src_loader, classes, device)
            for p in model.parameters():
                p.requires_grad = False
            model.encoder.eval()
            for mod in (model.project, model.project_norm):
                mod.train()
                for p in mod.parameters():
                    p.requires_grad = True
            optimizer = torch.optim.Adam(list(model.project.parameters()) + list(model.project_norm.parameters()), lr=1e-3)
            bn_modules = [model.project_norm]
            steps = 0
            for windows, sids in target_train_ordered:
                order.extend(int(v) for v in sids.tolist())
                with safe_batchnorm_for_single_sample(bn_modules, len(windows)):
                    features, logits = model(windows.to(device))
                probs = torch.softmax(logits, dim=1)
                ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean()
                mean_p = probs.mean(dim=0)
                div = (mean_p * torch.log(mean_p.clamp_min(1e-8))).sum()
                pseudo = (F.normalize(features, dim=1) @ protos.T).argmax(dim=1)
                loss = ent + div + 0.3 * F.cross_entropy(logits, pseudo)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                steps += 1
            meta = {"accesses_source_batches": False, "trainable_module": "projection_adapter", "batch_size": minibatch_size, "lr": 1e-3}
        elif variant in ("dann_style", "cdan_style"):
            src_loader = load_windows(dataset, source, "train", data_root, seed, minibatch_size, labeled=True)
            for p in model.encoder.parameters():
                p.requires_grad = False
            model.encoder.eval()
            for mod in (model.project, model.project_norm, model.classify):
                mod.train()
                for p in mod.parameters():
                    p.requires_grad = True
            dom_in = 256 * classes if variant == "cdan_style" else 256
            dom_head = DomainDiscriminator(dom_in).to(device)
            dom_head.train()
            optimizer = torch.optim.Adam(
                list(model.project.parameters())
                + list(model.project_norm.parameters())
                + list(model.classify.parameters())
                + list(dom_head.parameters()),
                lr=1e-3,
            )
            bn_modules = [model.project_norm]
            src_stream = _cycle_loader(src_loader)
            steps = 0
            for tgt_windows, sids in target_train_ordered:
                order.extend(int(v) for v in sids.tolist())
                src_windows, src_labels = next(src_stream)
                tgt_windows = tgt_windows.to(device)
                src_windows = src_windows.to(device)
                src_labels = src_labels.to(device=device, dtype=torch.long)
                with safe_batchnorm_for_single_sample(bn_modules, len(src_windows)):
                    src_feat, src_logits = model(src_windows)
                with safe_batchnorm_for_single_sample(bn_modules, len(tgt_windows)):
                    tgt_feat, tgt_logits = model(tgt_windows)
                src_loss = F.cross_entropy(src_logits, src_labels)
                feats_cat = torch.cat((src_feat, tgt_feat), dim=0)
                if variant == "cdan_style":
                    probs_cat = torch.softmax(torch.cat((src_logits, tgt_logits), dim=0), dim=1)
                    dom_feat = torch.bmm(probs_cat.unsqueeze(2), feats_cat.unsqueeze(1)).flatten(1)
                else:
                    dom_feat = feats_cat
                dom_logits = dom_head(GradientReverse.apply(dom_feat, 0.3))
                dom_labels = torch.cat((
                    torch.zeros(len(src_windows), dtype=torch.long, device=device),
                    torch.ones(len(tgt_windows), dtype=torch.long, device=device),
                ))
                loss = src_loss + F.cross_entropy(dom_logits, dom_labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                steps += 1
            meta = {"accesses_source_batches": True, "trainable_module": "projection_adapter_and_head", "batch_size": minibatch_size, "lr": 1e-3}
        else:
            raise ValueError(variant)

        after = evaluate_sdalr(model, test_loader, classes, device)
        adaptation = {
            "events": len(order),
            "accepted_events": None,
            "update_steps": steps,
            "feedback_mass": None,
            "wfr_weighted": None,
            "efa": None,
            **meta,
        }

    expected_indices = list(range(len(target_train_ordered.dataset)))
    if sorted(extract_dataset_indices_from_sample_ids(order)) != expected_indices:
        raise RuntimeError(f"{variant} did not consume all target windows cleanly")
    adaptation["stream_order_sha256"] = sha256_lines(order)
    adaptation["stream_index_order_sha256"] = sha256_lines(extract_dataset_indices_from_sample_ids(order))

    metrics = {
        "method": variant,
        "protocol": "addon_v5_resnet_baselines",
        "dataset": dataset,
        "source": source,
        "target_domain": target,
        "target_evaluation_split": "test",
        "seed": int(seed),
        "target_epochs": 1,
        "source_cache": {"digest": digest, "hit": hit, "source_epoch": int(payload["source_epoch"])},
        "target_before_adaptation": before,
        "target": after,
        "adaptation": adaptation,
        "elapsed_sec": round(time.monotonic() - started, 3),
    }
    return metrics, order


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=BASELINE_VARIANTS, required=True)
    p.add_argument("--dataset", choices=("cwru", "pu", "kaist"), required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--source_cache_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--allow_cross_torch_sdalr_cache", action="store_true")
    p.add_argument("--allow_cache_miss", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics, order = run_single_baseline(
        variant=args.variant,
        dataset=args.dataset,
        source=args.source,
        target=args.target,
        seed=args.seed,
        data_root=args.data_root,
        source_cache_dir=args.source_cache_dir,
        device_str=args.device,
        require_cache_hit=not args.allow_cache_miss,
        allow_cross_torch_sdalr_cache=args.allow_cross_torch_sdalr_cache,
    )
    atomic_write_json(args.output_dir / "target_input_order.json", order)
    atomic_write_json(args.output_dir / "metrics.json", metrics)
    b_acc = metrics["target_before_adaptation"]["accuracy"]
    a_acc = metrics["target"]["accuracy"]
    print(f"[{args.variant}] {args.dataset} {args.source}->{args.target} s{args.seed} before={b_acc:.4f} after={a_acc:.4f}")


if __name__ == "__main__":
    main()
