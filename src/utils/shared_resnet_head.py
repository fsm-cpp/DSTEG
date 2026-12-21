"""Frozen SDALR features and the causal CPU linear heads used in the v5 comparison."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from colab.protocol_config import SDALR_BATCH_SIZE, SDALR_SOURCE_EPOCHS, dataset_protocol
from colab.run_sdalr import load_source, load_windows
from colab.target_orders import extract_dataset_indices_from_sample_ids as window_indices
from utils.source_component_cache import capture_rng_state, restore_rng_state

BASE_RATE = 1e-4


class SharedResNet:
    def __init__(self, args, device):
        self.device = device
        self.args = SimpleNamespace(
            dataset=args.sdalr_dataset, source=args.sdalr_source_domain,
            target=args.sdalr_target_domain, data_root=args.sdalr_data_root,
            source_cache_dir=args.sdalr_source_cache_dir, seed=args.seed,
            batch_size=SDALR_BATCH_SIZE, source_epochs=SDALR_SOURCE_EPOCHS,
        )
        spec = dataset_protocol(self.args.dataset)
        if (spec["enc_in"], spec["num_experts"]) != (args.enc_in, args.num_experts):
            raise ValueError("MOMENT and SDALR dataset dimensions differ")
        rng_state = capture_rng_state()
        deterministic, benchmark = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
        try:
            self.model, payload, digest, hit = load_source(self.args, device)
        finally:
            restore_rng_state(rng_state)
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = deterministic, benchmark
        self.model.eval().requires_grad_(False)
        # Accessing classify.weight computes the effective weight-normalized matrix.
        self.state = {
            name: getattr(self.model.classify, name).detach().cpu().float().clone()
            for name in ("weight", "bias")
        }
        self.cache = {"digest": digest, "hit": hit, "source_epoch": payload["source_epoch"]}

    @torch.no_grad()
    def features(self, split):
        adapt = split == "train"
        args = self.args
        loader = load_windows(
            args.dataset, args.target, split, args.data_root, args.seed, args.batch_size,
            labeled=not adapt, ordered=adapt, with_ids=not adapt,
        )
        features, ids, labels = [], [], []
        for windows, *fields in loader:
            features.append(self.model(windows.to(self.device))[0].cpu().float())
            ids.extend(fields[-1].tolist())
            if not adapt:
                labels.extend(fields[0].tolist())
        return torch.cat(features), ids, labels


def require_aligned(observed, expected, split):
    indices = window_indices(observed)
    if indices != window_indices(expected) or sorted(indices) != list(range(len(indices))):
        raise RuntimeError(f"SDALR and MOMENT window order mismatch on {split}")


def graph_balanced_target(source, expert, anchor, ratio):
    target = torch.lerp(expert, source, anchor)
    target = target / target.sum().clamp_min(1e-8)
    target = target / ratio.clamp_min(1).pow(0.5)
    return target / target.sum().clamp_min(1e-8)


def verified_relative_anchor(anchor, trust_mass, support_mass, admitted):
    if admitted:
        return 1.0
    reference = (1 + trust_mass) / (1 + support_mass)
    return (anchor / reference).clamp(0, 1).float()


def soft_coverage(source_wins, corroboration, evidence_mass, events):
    missing = ((source_wins == 0) & (corroboration == 0)).nonzero(as_tuple=True)[0].tolist()
    classes = len(source_wins)
    if events < classes ** 2:
        return 0.0, missing
    source_deficit = (1 - classes * source_wins.double() / events).clamp(0, 1)
    # Round 6 uses all corroborated trust here. M1 admission mass controls the teacher.
    feedback_deficit = (1 - classes * evidence_mass / evidence_mass.sum().clamp_min(1e-12)).clamp(0, 1)
    return max(float(bool(missing)), float((source_deficit * feedback_deficit).max())), missing


def fit_head(state, features, feedback, *, graph, marginal, trace_writer=None):
    """Advance once per corroborated event, then freeze the readout."""
    if features.shape != (len(feedback), 256) or not len(features) or not features.isfinite().all():
        raise ValueError("Expected aligned, nonempty, finite 256-dimensional training features")
    classes, dims = state["weight"].shape
    head = nn.Linear(dims, classes)
    head.load_state_dict(state)
    optimizer = torch.optim.Adam(head.parameters(), lr=BASE_RATE)
    source_logits = F.linear(features, state["weight"], state["bias"])
    source_prob = source_logits.softmax(dim=1).double()
    source_classes = source_logits.argmax(dim=1)
    source_wins = torch.zeros(classes, dtype=torch.int64)
    corroboration = torch.zeros_like(source_wins)
    evidence_mass = torch.zeros(classes, dtype=torch.float64)
    support_mass = torch.zeros_like(evidence_mass)
    source_mass = torch.ones_like(evidence_mass)
    feature_sum = torch.zeros(dims, dtype=torch.float64)
    weights, rates, deltas = [], [], []

    def offset(n):
        return (-0.5 * (classes * source_mass / (classes + n)).log()).float()

    for i, (x, event) in enumerate(zip(features, feedback, strict=True)):
        h = event["source_state"]
        s = event["instant_support"]
        anchor = event["anchor"]
        target = event["teacher"]
        correction = offset(i) if marginal else 0.0
        logits = head(x[None, :])[0] + correction
        before = int(logits.detach().argmax())
        effective_anchor = 1.0
        weight = rate = delta = 0.0
        if s > 0:
            if graph:
                effective_anchor = verified_relative_anchor(
                    anchor, evidence_mass[h], support_mass[h], event["positive_admission"],
                )
            weight = s * effective_anchor
            rate = BASE_RATE * float(0.5 + 0.5 * effective_anchor)
            p = logits.softmax(dim=0)
            loss = -weight * (target * p.clamp_min(1e-8).log()).sum()
            previous = [param.detach().clone() for param in head.parameters()] if trace_writer else []
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if previous:
                delta = parameter_distance(head, previous)
            corroboration[h] += 1
            evidence_mass[h] += (s * anchor).clamp(0, 1)
            support_mass[h] += s
            weights.append(float(weight))
            rates.append(rate)
            deltas.append(delta)

        if trace_writer is not None:
            with torch.no_grad():
                after = int((head(x[None, :])[0] + correction).argmax())
            teacher_top = int(target.argmax())
            trace_writer.record(
                sample_id=event["sample_id"], source_state=h, best_expert=event["best_expert"],
                q_base_top=teacher_top, prediction_top=teacher_top, pre_update_top=before,
                post_update_top=after, eta=float(weight), raw_eta=float(weight),
                instant_support=float(s), anchor=float(anchor), effective_anchor=float(effective_anchor),
                source_prob_top=event["source_prob_top"], effective_lr=rate, param_delta_norm=delta,
                reliability=event["reliability"], sufficiency=event["sufficiency"],
                updated=bool(s > 0), positive_admission=event["positive_admission"],
                positive_ratio=event["positive_ratio"].tolist(),
            )
        feature_sum += x.double()
        source_mass += source_prob[i]
        source_wins[source_classes[i]] += 1

    n = len(features)
    blend, missing = soft_coverage(source_wins, corroboration, evidence_mass, n)
    displacement = parameter_distance(head, [state["weight"], state["bias"]])
    weight = head.weight.detach()
    bias = head.bias.detach()
    if marginal:
        bias = torch.lerp(bias + offset(n), bias - weight @ (feature_sum / n).float(), blend)
    return {"weight": weight, "bias": bias}, {
        "events": n, "accepted_events": len(rates), "update_steps": len(rates),
        "policy_counts": {"strong": sum(w >= 0.20 for w in weights),
                          "weakened": sum(0 < w < 0.20 for w in weights),
                          "suppressed": n - sum(w > 0 for w in weights)},
        "feedback_mass": sum(weights), "effective_lr_sum": sum(rates),
        "param_delta_norm_sum": sum(deltas), "param_delta_norm_mean": sum(deltas) / max(len(deltas), 1),
        "param_delta_norm_max": max(deltas, default=0.0), "net_param_displacement": displacement,
        "weighted_wrong_feedback_rate": None, "effective_feedback_accuracy": None,
        "latency_ms_after_100_warmup": None,
        "source_vote_counts": source_wins.tolist(), "corroboration_counts": corroboration.tolist(),
        "effective_evidence_mass": evidence_mass.tolist(), "missing_states": missing,
        "center_fraction": blend if marginal else 0.0,
    }


def parameter_distance(head, reference):
    return float(sum((p.detach() - q).square().sum() for p, q in zip(head.parameters(), reference, strict=True)).sqrt())

