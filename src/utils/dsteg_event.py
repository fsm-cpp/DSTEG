import math
from dataclasses import dataclass, field

import torch

from utils.evidence_feature_encoder import encode_condition, encode_residual
from utils.reconstruction_objective import best_expert_residual


@dataclass
class DSTEGDiagnosticEvent:
    sample_id: int
    p_source: torch.Tensor
    p_gate: torch.Tensor
    e_all: torch.Tensor
    e_robust: torch.Tensor
    best_expert: int
    second_expert: int
    relative_gap: float
    hypothesis_top: int
    hypothesis_conf: float
    gate_top: int
    gate_conf: float
    best_error: float
    second_error: float
    condition_feature: torch.Tensor
    residual_feature: torch.Tensor
    current_evidence_type: str
    metadata: dict = field(default_factory=dict)

    def clone_for_cpu(self):
        return DSTEGDiagnosticEvent(
            sample_id=int(self.sample_id),
            p_source=self.p_source.detach().cpu(),
            p_gate=self.p_gate.detach().cpu(),
            e_all=self.e_all.detach().cpu(),
            e_robust=self.e_robust.detach().cpu(),
            best_expert=int(self.best_expert),
            second_expert=int(self.second_expert),
            relative_gap=float(self.relative_gap),
            hypothesis_top=int(self.hypothesis_top),
            hypothesis_conf=float(self.hypothesis_conf),
            gate_top=int(self.gate_top),
            gate_conf=float(self.gate_conf),
            best_error=float(self.best_error),
            second_error=float(self.second_error),
            condition_feature=self.condition_feature.detach().cpu(),
            residual_feature=self.residual_feature.detach().cpu(),
            current_evidence_type=str(self.current_evidence_type),
            metadata=dict(self.metadata),
        )


def robust_normalize_errors(errors, eps=1e-6):
    if errors.ndim == 1:
        errors = errors.unsqueeze(0)
    median = errors.median(dim=1, keepdim=True).values
    mad = (errors - median).abs().median(dim=1, keepdim=True).values
    return (errors - median) / (mad + float(eps))


def relative_gap(errors, eps=1e-6):
    if errors.ndim == 1:
        errors = errors.unsqueeze(0)
    sorted_errors, sorted_indices = torch.sort(errors, dim=1)
    best_error = sorted_errors[:, 0]
    best_index = sorted_indices[:, 0]
    if errors.shape[1] == 1:
        return (
            torch.ones_like(best_error),
            best_index,
            best_index,
            best_error,
            best_error,
        )
    second_error = sorted_errors[:, 1]
    second_index = sorted_indices[:, 1]
    gap = (second_error - best_error) / (second_error + float(eps))
    return gap.clamp(0.0, 1.0), best_index, second_index, best_error, second_error


def normalized_entropy(probabilities, eps=1e-8):
    probabilities = probabilities.clamp_min(float(eps))
    entropy = -(probabilities * torch.log(probabilities)).sum(dim=1)
    return entropy / max(math.log(max(probabilities.shape[1], 2)), float(eps))


def build_dsteg_events_from_fixed(
    condition_features,
    residual_features,
    gate_probs,
    source_probs,
    scores,
    sample_ids,
):
    """Assemble events from frozen evidence without rerunning the encoder.

    ``gate_probs`` remains intentionally dynamic: the caller supplies the
    current classifier output before each feedback update.  All other inputs
    are static tensors produced by ``flywheel_static_inference``.
    """

    robust_scores = robust_normalize_errors(scores)
    gaps, best_indices, second_indices, best_errors, second_errors = relative_gap(scores)
    source_confidence, source_top = source_probs.max(dim=1)
    gate_confidence, gate_top = gate_probs.max(dim=1)
    source_entropy = normalized_entropy(source_probs)
    if condition_features.shape[0] != scores.shape[0] or residual_features.shape[0] != scores.shape[0]:
        raise ValueError("Frozen event feature rows must match score rows")
    if len(sample_ids) != int(scores.shape[0]):
        raise ValueError("Frozen event sample IDs must match score rows")

    events = []
    for idx in range(scores.shape[0]):
        hypothesis = int(source_top[idx].item())
        best_expert = int(best_indices[idx].item())
        if hypothesis == best_expert:
            evidence_type = "support"
        elif float(gaps[idx].item()) > 0.0:
            evidence_type = "contradiction"
        else:
            evidence_type = "ambiguous"
        events.append(
            DSTEGDiagnosticEvent(
                sample_id=int(sample_ids[idx]),
                p_source=source_probs[idx].detach(),
                p_gate=gate_probs[idx].detach(),
                e_all=scores[idx].detach(),
                e_robust=robust_scores[idx].detach(),
                best_expert=best_expert,
                second_expert=int(second_indices[idx].item()),
                relative_gap=float(gaps[idx].item()),
                hypothesis_top=hypothesis,
                hypothesis_conf=float(source_confidence[idx].item()),
                gate_top=int(gate_top[idx].item()),
                gate_conf=float(gate_confidence[idx].item()),
                best_error=float(best_errors[idx].item()),
                second_error=float(second_errors[idx].item()),
                condition_feature=condition_features[idx].detach(),
                residual_feature=residual_features[idx].detach(),
                current_evidence_type=evidence_type,
                metadata={
                    "source_entropy": float(source_entropy[idx].item()),
                    "source_expert_agreement": bool(hypothesis == best_expert),
                },
            )
        )
    return events


def build_dsteg_events(
    condition_input,
    reconstruction_target,
    gate_probs,
    source_probs,
    scores,
    reconstructions,
    generator,
    sample_ids,
    feature_profile="vibration",
    model_comment=None,
):
    if str(model_comment).upper() == "FLYWHEEL":
        feature_profile = "flywheel"
    condition_features = encode_condition(
        condition_input,
        generator=generator,
        l2_normalize=False,
        profile=feature_profile,
    )
    # The legacy path still owns the reconstruction-to-expert assignment.
    # Keep this calculation local to the function so the non-frozen path does
    # not depend on any state produced by the frozen replay path.
    _, best_indices, _, _, _ = relative_gap(scores)
    rows = torch.arange(
        reconstruction_target.shape[0],
        device=reconstruction_target.device,
    )
    best_reconstructions = reconstructions[rows, best_indices]
    residual = best_expert_residual(
        reconstructions,
        reconstruction_target,
        best_indices,
        "FLYWHEEL" if feature_profile == "flywheel" else "vibration",
    )
    target_mask = reconstruction_target[..., 4:8] if feature_profile == "flywheel" else None
    residual_features = encode_residual(
        residual,
        generator=generator,
        l2_normalize=False,
        target_mask=target_mask,
        profile=feature_profile,
    )

    normalized_ids = (
        [int(value) for value in sample_ids]
        if sample_ids is not None
        else list(range(int(scores.shape[0])))
    )
    return build_dsteg_events_from_fixed(
        condition_features=condition_features,
        residual_features=residual_features,
        gate_probs=gate_probs,
        source_probs=source_probs,
        scores=scores,
        sample_ids=normalized_ids,
    )
