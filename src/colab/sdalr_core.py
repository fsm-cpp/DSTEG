"""SDALR estimator and training objectives for the frozen bearing protocol.

Independent PyTorch implementation informed by Wu et al. (Neurocomputing,
doi:10.1016/j.neucom.2025.131661) and the authors' released PU configuration.
"""

from __future__ import annotations

import math
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock1D(nn.Module):
    def __init__(self, incoming: int, outgoing: int, stride: int):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Conv1d(incoming, outgoing, 3, stride, 1, bias=False),
            nn.BatchNorm1d(outgoing),
            nn.ReLU(inplace=True),
            nn.Conv1d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm1d(outgoing),
        )
        self.residual = (
            nn.Sequential(
                nn.Conv1d(incoming, outgoing, 1, stride, bias=False),
                nn.BatchNorm1d(outgoing),
            )
            if stride != 1 or incoming != outgoing else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.transform(x) + self.residual(x))


class SDALRNet(nn.Module):
    def __init__(self, channels: int, classes: int):
        super().__init__()
        stages = [nn.Conv1d(channels, 64, 7, 2, 3, bias=False), nn.BatchNorm1d(64), nn.ReLU(inplace=True)]
        previous = 64
        for level, width in enumerate((64, 128, 256, 512)):
            stages.append(ResidualBlock1D(previous, width, 2 if level else 1))
            stages.append(ResidualBlock1D(width, width, 1))
            previous = width
        stages += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.1)]
        self.encoder = nn.Sequential(*stages)
        self.project = nn.Linear(512, 256)
        self.project_norm = nn.BatchNorm1d(256)
        self.classify = nn.utils.parametrizations.weight_norm(nn.Linear(256, classes))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.project(self.encoder(x))
        if self.training and len(x) == 1:
            norm = self.project_norm
            features = F.batch_norm(features, norm.running_mean, norm.running_var, norm.weight, norm.bias)
        else:
            features = self.project_norm(features)
        return features, self.classify(features)


def augment(x: torch.Tensor, view: str, rng: torch.Generator) -> torch.Tensor:
    if view == "reverse":
        return x.flip(-1)
    if view == "mask":
        mask = torch.randperm(x.shape[-1], generator=rng)[: x.shape[-1] // 10]
        result = x.clone()
        result[..., mask.to(x.device)] = 0
        return result
    if view == "shift":
        direction = 1 if int(torch.randint(2, (), generator=rng)) else -1
        return x.roll(direction * (x.shape[-1] // 5), -1)
    if view == "identity":
        return x
    raise ValueError(f"Unknown SDALR view: {view}")


def prototype_labels(features: torch.Tensor, probabilities: torch.Tensor, cutoff: float) -> torch.Tensor:
    unit = F.normalize(features, dim=1)
    unit = F.normalize(torch.cat((unit, unit.new_ones((len(unit), 1))), dim=1), dim=1)
    assignments = probabilities
    for _ in range(2):
        centers = assignments.transpose(0, 1) @ unit
        distances = 1 - unit @ F.normalize(centers, dim=1).transpose(0, 1)
        nearest, labels = distances.min(dim=1)
        far = nearest > cutoff
        hard = F.one_hot(labels, probabilities.size(1)).to(probabilities.dtype)
        assignments = torch.where(far[:, None], probabilities, hard)
    return labels.masked_fill(far, -1)


def majority_label(votes: torch.Tensor, classes: int) -> torch.Tensor:
    # Abstentions (-1) count towards the majority denominator, never as a class.
    count = F.one_hot(votes + 1, classes + 1).sum(dim=0)[:, 1:]
    winners, labels = count.max(dim=1)
    return labels.masked_fill(2 * winners <= votes.shape[0], -1)


@torch.no_grad()
def vote_labels(model: SDALRNet, windows, batch_size: int, device, cutoff, rng):
    model.eval()
    votes = []
    for view in ("reverse", "mask", "shift", "identity"):
        all_features, all_scores = [], []
        for batch in windows.split(batch_size):
            features, logits = model(augment(batch.to(device), view, rng))
            all_features.append(features.cpu())
            all_scores.append(logits.softmax(dim=-1).cpu())
        votes.append(prototype_labels(torch.cat(all_features), torch.cat(all_scores), cutoff))
    return majority_label(torch.stack(votes), all_scores[0].shape[1])


def balanced_pool(windows, labels, rng):
    """Add transformed reliable samples without consulting any true labels."""
    counts = Counter(int(label) for label in labels.tolist() if label >= 0)
    if not counts:
        return windows, labels
    x_aug, y_aug = [windows], [labels]
    largest = max(counts.values())
    for label, count in sorted(counts.items()):
        want = min(count, largest - count)
        candidates = (labels == label).nonzero(as_tuple=True)[0]
        selected = candidates[torch.randperm(count, generator=rng)[:want]]
        if len(selected):
            view = "reverse" if int(torch.randint(2, (), generator=rng)) else "shift"
            x_aug.append(augment(windows[selected], view, rng))
            y_aug.append(labels[selected])
    return torch.cat(x_aug), torch.cat(y_aug)


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(1e-8).log()).sum(dim=-1)


def target_objective(features: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    reliable = labels >= 0
    p = logits.softmax(dim=1)
    if not reliable.any():
        # The native author loop skips all-unreliable batches. The stream
        # reference uses the paper's entropy term for such a visible batch.
        return -entropy(p).mean()

    y = labels[reliable]
    p_good = p[reliable]
    fit = F.cross_entropy(logits[reliable], y, label_smoothing=0.1)
    confidence_diversity = entropy(p_good).mean() - entropy(p_good.mean(dim=0))
    uncertain = -entropy(p[~reliable]).mean() if (~reliable).any() else logits.new_zeros(())

    unit = F.normalize(features[reliable], dim=1)
    similarity = unit @ unit.transpose(0, 1)
    same = y[:, None] == y[None, :]
    opposite = ~same
    same.fill_diagonal_(False)
    cohesion = (similarity * same).sum(dim=1)[same.any(dim=1)]
    repulsion = (similarity * opposite).sum(dim=1)[opposite.any(dim=1)]
    relation = logits.new_zeros(())
    if cohesion.numel():
        relation = relation - cohesion.mean()
    if repulsion.numel():
        relation = relation + 0.6 * repulsion.mean()
    return fit + confidence_diversity + uncertain + relation


def sgd(model: SDALRNet, rate: float, target: bool) -> torch.optim.SGD:
    groups = [
        {"params": model.encoder.parameters(), "lr": rate * (0.1 if target else 1)},
        {"params": list(model.project.parameters()) + list(model.project_norm.parameters()), "lr": rate * (0.1 if target else 1)},
        {"params": model.classify.parameters(), "lr": rate},
    ]
    optimizer = torch.optim.SGD(groups, momentum=0.9, weight_decay=1e-3, nesterov=True)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


def schedule(optimizer, step, total):
    decay = (1 + 10 * step / max(total, 1)) ** -0.75
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * decay


def adapt(model, ordered_loader, *, mode, epochs, batch_size, device, rng, cutoff=0.4):
    optimizer = sgd(model, 5e-4, target=True)
    budget = len(ordered_loader) * epochs
    seen = []
    reliable_count = reviewed = updates = skipped = augmented = 0

    def optimize(windows, labels, step):
        model.train()
        schedule(optimizer, step + 1, budget)
        optimizer.zero_grad(set_to_none=True)
        features, logits = model(windows.to(device))
        loss = target_objective(features, logits, labels.to(device))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite SDALR objective at step {step}")
        loss.backward()
        optimizer.step()

    if mode == "stream":
        if epochs != 1:
            raise ValueError("SDALR stream only supports one target pass")
        for step, (windows, sample_ids) in enumerate(ordered_loader):
            seen.extend(sample_ids.tolist())
            labels = vote_labels(model, windows, batch_size, device, cutoff, rng)
            reliable_count += int((labels >= 0).sum())
            reviewed += len(labels)
            optimize(windows, labels, step)
            updates += 1
        refreshes = len(ordered_loader)
    elif mode == "native":
        inputs = []
        for windows, sample_ids in ordered_loader:
            inputs.append(windows)
            seen.extend(sample_ids.tolist())
        target = torch.cat(inputs)
        interval = max(1, math.ceil(budget / 4))
        refreshes = 0
        cursor = 0
        for step in range(budget):
            if step % interval == 0:
                labels = vote_labels(model, target, batch_size, device, cutoff, rng)
                reliable_count += int((labels >= 0).sum())
                reviewed += len(labels)
                pool, pool_labels = balanced_pool(target, labels, rng)
                augmented += len(pool) - len(target)
                perm = torch.randperm(len(pool), generator=rng)
                cursor = 0
                refreshes += 1
            if cursor >= len(perm):
                perm = torch.randperm(len(pool), generator=rng)
                cursor = 0
            batch = perm[cursor : cursor + batch_size]
            cursor += len(batch)
            if not (pool_labels[batch] >= 0).any():
                skipped += 1
                continue
            optimize(pool[batch], pool_labels[batch], step)
            updates += 1
    else:
        raise ValueError(f"Unknown SDALR mode: {mode}")

    return {
        "events": len(seen), "update_steps": updates, "update_budget": budget,
        "all_unreliable_skipped_steps": skipped, "vote_refreshes": refreshes,
        "pseudo_label_decisions": reviewed, "reliable_pseudo_label_decisions": reliable_count,
        "unique_adaptation_windows": len(set(seen)), "augmented_training_windows": augmented,
    }, seen
