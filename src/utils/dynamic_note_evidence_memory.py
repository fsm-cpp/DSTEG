import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


RELATION_NAMES = ("support", "contradiction", "confusion", "condition", "residual")


def _normalize(vector, eps=1e-8):
    vector = vector.to(torch.float32).flatten()
    return vector / (torch.linalg.vector_norm(vector) + float(eps))


def _block_normalize(blocks):
    if not blocks:
        return torch.empty(0, dtype=torch.float32)
    scale = math.sqrt(float(len(blocks)))
    return torch.cat([_normalize(block) for block in blocks], dim=0) / scale


def _tensor_list(value):
    if torch.is_tensor(value):
        return value.detach().cpu().to(torch.float32).tolist()
    return value


def _as_tensor(value):
    return torch.as_tensor(value, dtype=torch.float32)


class RobustDescriptorTransform:
    def __init__(self):
        self.median = None
        self.mad = None

    @property
    def ready(self):
        return self.median is not None and self.mad is not None

    def fit(self, values):
        if not values:
            return
        matrix = torch.stack([_as_tensor(value).flatten() for value in values], dim=0)
        self.median = matrix.median(dim=0).values
        self.mad = (matrix - self.median).abs().median(dim=0).values.clamp_min(1e-6)

    def transform(self, value):
        value = _as_tensor(value).flatten()
        if not self.ready:
            return value
        return (value - self.median) / self.mad

    def state_dict(self):
        return {
            "median": None if self.median is None else _tensor_list(self.median),
            "mad": None if self.mad is None else _tensor_list(self.mad),
        }

    def load_state_dict(self, state):
        median = state.get("median")
        mad = state.get("mad")
        self.median = None if median is None else _as_tensor(median)
        self.mad = None if mad is None else _as_tensor(mad)


@dataclass
class AtomicDiagnosticNote:
    note_id: str
    sample_id: int
    timestamp: int
    domain: str
    source_probs: torch.Tensor
    gate_probs: torch.Tensor
    robust_errors: torch.Tensor
    source_state: int
    best_expert: int
    second_expert: int
    gap: float
    condition: torch.Tensor
    residual: torch.Tensor
    support: torch.Tensor
    contradiction: torch.Tensor
    confusion: torch.Tensor
    event_evidence: torch.Tensor
    retrieval_core: torch.Tensor
    phi_env: torch.Tensor
    phi_evd: torch.Tensor
    context_env: torch.Tensor
    context_evd: torch.Tensor
    context_env_mass: float = 1.0
    context_evd_mass: float = 1.0
    reflected_entropy: float = 1.0
    negative_utility: float = 0.0
    admission: str = "audit_only"
    metadata: dict = field(default_factory=dict)

    @property
    def dominant_pair(self):
        return tuple(sorted((int(self.best_expert), int(self.second_expert))))

    def query_representation(self, zero_context=False):
        context = torch.zeros_like(torch.cat([self.phi_env, self.phi_evd])) if zero_context else torch.cat(
            [self.phi_env, self.phi_evd]
        )
        return _block_normalize([self.retrieval_core, context])

    def historical_representation(self):
        return _block_normalize(
            [self.retrieval_core, torch.cat([self.context_env, self.context_evd])]
        )

    def state_dict(self):
        payload = dict(self.__dict__)
        for key in (
            "source_probs",
            "gate_probs",
            "robust_errors",
            "condition",
            "residual",
            "support",
            "contradiction",
            "confusion",
            "event_evidence",
            "retrieval_core",
            "phi_env",
            "phi_evd",
            "context_env",
            "context_evd",
        ):
            payload[key] = _tensor_list(payload[key])
        return payload

    @classmethod
    def from_state_dict(cls, state):
        payload = dict(state)
        for key in (
            "source_probs",
            "gate_probs",
            "robust_errors",
            "condition",
            "residual",
            "support",
            "contradiction",
            "confusion",
            "event_evidence",
            "retrieval_core",
            "phi_env",
            "phi_evd",
            "context_env",
            "context_evd",
        ):
            payload[key] = _as_tensor(payload[key])
        return cls(**payload)


class DiagnosticRelationScorer(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, len(RELATION_NAMES)),
        )

    @staticmethod
    def pair_features(left, right):
        return torch.cat(
            [
                left.retrieval_core + right.retrieval_core,
                torch.abs(left.retrieval_core - right.retrieval_core),
                left.event_evidence + right.event_evidence,
                torch.abs(left.event_evidence - right.event_evidence),
            ],
            dim=0,
        )

    def probabilities(self, left, right):
        self.eval()
        with torch.no_grad():
            features = self.pair_features(left, right).unsqueeze(0)
            return torch.sigmoid(self.network(features)).squeeze(0).cpu()

    def export_state(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "weights": {
                key: _tensor_list(value)
                for key, value in self.state_dict().items()
            },
        }

    @classmethod
    def from_export_state(cls, state):
        scorer = cls(
            input_dim=int(state["input_dim"]),
            hidden_dim=int(state.get("hidden_dim", 128)),
            dropout=float(state.get("dropout", 0.1)),
        )
        scorer.load_state_dict(
            {key: _as_tensor(value) for key, value in state.get("weights", {}).items()}
        )
        scorer.eval()
        for parameter in scorer.parameters():
            parameter.requires_grad = False
        return scorer


class DynamicNoteEvidenceMemory:
    version = "dsteg_v8"
    relation_training_objective = "class_balanced_multilabel_bce"
    learned_relation_semantic_bounding = True
    active_only_linking = True

    def __init__(
        self,
        num_states,
        top_k=10,
        link_top_l=3,
        cache_capacity=10,
        target_calibration_size=500,
        entropy_low_quantile=0.30,
        entropy_high_quantile=0.70,
        relation_threshold=0.5,
        relation_hidden_dim=128,
        relation_dropout=0.1,
        relation_mode="learned",
        context_evolution=True,
        cache_mode="three",
        reflection=True,
        ablate_contradiction=False,
        ablate_confusion=False,
        disable_reliability=False,
        event_log_max=0,
        positive_cache_contamination_rate=0.0,
        contamination_window=0,
        contamination_seed=2021,
        memory_policy="legacy",
        source_only_calibration=False,
    ):
        if memory_policy not in {"legacy", "m1_v5"}:
            raise ValueError(f"Unknown memory policy: {memory_policy}")
        self.memory_policy = memory_policy
        self.source_only_calibration = bool(source_only_calibration)
        self.committed_positive_mass = torch.zeros(int(num_states), dtype=torch.float64)
        self.num_states = int(num_states)
        self.num_experts = self.num_states
        self.top_k = max(int(top_k), 1)
        self.link_top_l = max(int(link_top_l), 0)
        self.cache_capacity = max(int(cache_capacity), 1)
        self.active_index_cap = 3 * self.num_states * self.cache_capacity
        self.target_calibration_size = 0 if self.source_only_calibration else max(int(target_calibration_size), 1)
        self.entropy_low_quantile = float(entropy_low_quantile)
        self.entropy_high_quantile = float(entropy_high_quantile)
        self.relation_threshold = float(relation_threshold)
        self.relation_hidden_dim = int(relation_hidden_dim)
        self.relation_dropout = float(relation_dropout)
        self.relation_mode = str(relation_mode).strip().lower()
        self.context_evolution = bool(context_evolution)
        self.cache_mode = str(cache_mode).strip().lower()
        self.reflection = bool(reflection)
        self.ablate_contradiction = bool(ablate_contradiction)
        self.ablate_confusion = bool(ablate_confusion)
        self.disable_reliability = bool(disable_reliability)
        self.event_log_max = max(int(event_log_max), 0)
        self.positive_cache_contamination_rate = min(
            max(float(positive_cache_contamination_rate), 0.0),
            1.0,
        )
        self.contamination_window = max(int(contamination_window), 0)
        self.contamination_seed = int(contamination_seed)
        self._contamination_rng = random.Random(self.contamination_seed)

        self.source_condition_transform = RobustDescriptorTransform()
        self.source_residual_transform = RobustDescriptorTransform()
        self.target_condition_transform = RobustDescriptorTransform()
        self.target_residual_transform = RobustDescriptorTransform()
        self._target_condition_calibration = []
        self._target_residual_calibration = []
        self._target_entropy_calibration = []
        self.target_calibration_frozen = False

        self.audit_archive = {}
        self.active_notes = {}
        self.caches = {
            "entropy": defaultdict(list),
            "align": defaultdict(list),
            "negative": defaultdict(list),
        }
        self.edges = defaultdict(dict)
        self.source_prototypes = {}
        self.target_prototypes = {}
        self.transferability_prototypes = {}
        self.relation_scorer = None
        self.relation_thresholds = {
            "condition": 0.0,
            "residual": 0.0,
            "confusion_gap": 0.0,
        }
        self.entropy_thresholds = {"low": 0.30, "high": 0.70}
        self.step = 0
        self.event_log = []
        self.relation_audit = []

    @property
    def calibration_count(self):
        return min(
            len(self._target_condition_calibration),
            len(self._target_residual_calibration),
        )

    def observe_target_calibration(self, events):
        if self.source_only_calibration:
            raise RuntimeError("Source-only calibration does not consume target events")
        if self.target_calibration_frozen:
            return
        for event in events:
            if self.calibration_count >= self.target_calibration_size:
                break
            self._target_condition_calibration.append(event.condition_feature.detach().cpu())
            self._target_residual_calibration.append(event.residual_feature.detach().cpu())
            source_probs = event.p_source.detach().cpu().to(torch.float32)
            robust_errors = event.e_robust.detach().cpu().to(torch.float32)
            distribution = torch.softmax(
                torch.log(source_probs.clamp_min(1e-8)) - robust_errors,
                dim=0,
            )
            entropy = -(
                distribution * torch.log(distribution.clamp_min(1e-8))
            ).sum() / max(math.log(max(self.num_states, 2)), 1e-8)
            self._target_entropy_calibration.append(float(entropy))
        if self.calibration_count >= self.target_calibration_size:
            self.freeze_target_calibration()

    def fit_source_descriptor_transforms(self, events):
        if not events:
            return
        self.source_condition_transform.fit(
            [event.condition_feature.detach().cpu() for event in events]
        )
        self.source_residual_transform.fit(
            [event.residual_feature.detach().cpu() for event in events]
        )

    def freeze_target_calibration(self):
        if self.target_calibration_frozen:
            return
        if self.source_only_calibration:
            if self.calibration_count or not (
                self.source_condition_transform.ready and self.source_residual_transform.ready
            ):
                raise RuntimeError("Source-only calibration requires fitted source transforms and zero target events")
            self.target_condition_transform.load_state_dict(self.source_condition_transform.state_dict())
            self.target_residual_transform.load_state_dict(self.source_residual_transform.state_dict())
            self.target_calibration_frozen = True
            return
        self.target_condition_transform.fit(self._target_condition_calibration)
        self.target_residual_transform.fit(self._target_residual_calibration)
        if self._target_entropy_calibration:
            entropy_values = torch.tensor(
                self._target_entropy_calibration,
                dtype=torch.float32,
            )
            self.entropy_thresholds = {
                "low": float(
                    torch.quantile(entropy_values, self.entropy_low_quantile)
                ),
                "high": float(
                    torch.quantile(entropy_values, self.entropy_high_quantile)
                ),
            }
        self.target_calibration_frozen = True

    def _descriptor_transforms(self, domain):
        if str(domain).startswith("source"):
            return self.source_condition_transform, self.source_residual_transform
        return self.target_condition_transform, self.target_residual_transform

    def _paper_event_evidence(self, event):
        source_probs = event.p_source.detach().cpu().to(torch.float32)
        robust_errors = event.e_robust.detach().cpu().to(torch.float32)
        h = int(event.hypothesis_top)
        b = int(event.best_expert)
        second = int(event.second_expert)
        gap = min(max(float(event.relative_gap), 0.0), 1.0)
        psi = torch.exp(-torch.clamp(robust_errors, min=0.0))

        support = torch.zeros(self.num_states, dtype=torch.float32)
        contradiction = torch.zeros(self.num_states, dtype=torch.float32)
        confusion = torch.zeros((self.num_states, self.num_states), dtype=torch.float32)
        if h == b:
            support[h] = source_probs[h] * gap * psi[h]
        else:
            contradiction[h] = source_probs[h] * gap * psi[b]

        pair = tuple(sorted((b, second)))
        if pair[0] != pair[1]:
            value = math.exp(-abs(float(robust_errors[pair[0]] - robust_errors[pair[1]]))) * (1.0 - gap)
            confusion[pair[0], pair[1]] = float(value)
            confusion[pair[1], pair[0]] = float(value)
        return support, contradiction, confusion

    def event_to_note(self, event, domain="target", timestamp=None):
        timestamp = self.step if timestamp is None else int(timestamp)
        domain = str(domain)
        condition_transform, residual_transform = self._descriptor_transforms(domain)
        condition = condition_transform.transform(event.condition_feature.detach().cpu())
        residual = residual_transform.transform(event.residual_feature.detach().cpu())
        source_probs = event.p_source.detach().cpu().to(torch.float32)
        gate_probs = event.p_gate.detach().cpu().to(torch.float32)
        robust_errors = event.e_robust.detach().cpu().to(torch.float32)
        support, contradiction, confusion = self._paper_event_evidence(event)
        event_evidence = torch.cat(
            [support, contradiction, confusion.flatten()],
            dim=0,
        )
        q_exp = torch.softmax(-robust_errors, dim=0)
        gap_pair = torch.tensor(
            [float(event.relative_gap), 1.0 - float(event.relative_gap)],
            dtype=torch.float32,
        )
        retrieval_core = _block_normalize(
            [condition, residual, source_probs, q_exp, robust_errors, gap_pair]
        )
        phi_env = _block_normalize([condition, residual])
        rival = torch.zeros(self.num_states, dtype=torch.float32)
        rival[int(event.best_expert)] = 1.0
        rival[int(event.second_expert)] = max(rival[int(event.second_expert)], 0.5)
        phi_evd = _block_normalize(
            [source_probs, q_exp, robust_errors, rival, support, contradiction, confusion.flatten()]
        )
        note_id = f"{domain}:{int(event.sample_id)}:{timestamp}"
        return AtomicDiagnosticNote(
            note_id=note_id,
            sample_id=int(event.sample_id),
            timestamp=timestamp,
            domain=domain,
            source_probs=source_probs,
            gate_probs=gate_probs,
            robust_errors=robust_errors,
            source_state=int(event.hypothesis_top),
            best_expert=int(event.best_expert),
            second_expert=int(event.second_expert),
            gap=float(event.relative_gap),
            condition=condition,
            residual=residual,
            support=support,
            contradiction=contradiction,
            confusion=confusion,
            event_evidence=event_evidence,
            retrieval_core=retrieval_core,
            phi_env=phi_env,
            phi_evd=phi_evd,
            context_env=phi_env.clone(),
            context_evd=phi_evd.clone(),
            metadata={
                "current_evidence_type": str(event.current_evidence_type),
                **(
                    {
                        "source_true_label": int(
                            event.metadata.get("source_true_label", -1)
                        )
                    }
                    if domain.startswith("source")
                    else {}
                ),
            },
        )

    def _cosine(self, left, right):
        return float(torch.dot(_normalize(left), _normalize(right)).item())

    def _active_seed_scores(self, candidate):
        query = candidate.query_representation(
            zero_context=self.relation_mode == "zero_candidate_context"
        )
        scores = [
            (note_id, self._cosine(query, note.historical_representation()))
            for note_id, note in self.active_notes.items()
        ]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[: self.top_k]

    def _edge_strength(self, source_id, target_id, positive):
        relation = self.edges.get(source_id, {}).get(target_id)
        if relation is None:
            return 0.0
        if positive:
            return max(
                float(relation.get("support", 0.0)),
                float(relation.get("condition", 0.0)),
                float(relation.get("residual", 0.0)),
            )
        return max(
            float(relation.get("contradiction", 0.0)),
            float(relation.get("confusion", 0.0)),
            float(relation.get("condition", 0.0)),
            float(relation.get("residual", 0.0)),
        )

    def _cache_members(self, cache_name, state):
        return set(self.caches[cache_name].get(int(state), []))

    def _retrieve_cache(self, candidate, seed_scores, cache_name, state, positive):
        members = self._cache_members(cache_name, state)
        if not members:
            return {}
        direct = {
            note_id: max(float(score), 0.0)
            for note_id, score in seed_scores
            if note_id in members and score > 0.0
        }
        propagated = {}
        if self.link_top_l > 0 and self.relation_mode != "similarity_only":
            for seed_id, seed_similarity in seed_scores:
                if seed_similarity <= 0.0:
                    continue
                linked = []
                for linked_id in members:
                    strength = self._edge_strength(seed_id, linked_id, positive=positive)
                    if strength > 0.0:
                        linked.append((linked_id, strength))
                linked.sort(key=lambda item: item[1], reverse=True)
                for linked_id, strength in linked[: self.link_top_l]:
                    propagated[linked_id] = max(
                        propagated.get(linked_id, 0.0),
                        max(float(seed_similarity), 0.0) * float(strength),
                    )
        return {
            note_id: max(direct.get(note_id, 0.0), propagated.get(note_id, 0.0))
            for note_id in set(direct) | set(propagated)
        }

    def _positive_distribution(self, candidate, seed_scores):
        masses = torch.zeros(self.num_states, dtype=torch.float32)
        for state in range(self.num_states):
            union = {}
            for cache_name in ("entropy", "align"):
                if self.cache_mode == "entropy_only" and cache_name == "align":
                    continue
                route = self._retrieve_cache(
                    candidate,
                    seed_scores,
                    cache_name,
                    state,
                    positive=True,
                )
                for note_id, weight in route.items():
                    union[note_id] = max(union.get(note_id, 0.0), weight)
            top = sorted(union.items(), key=lambda item: item[1], reverse=True)[: self.cache_capacity]
            masses[state] = sum(max(weight, 0.0) for _, weight in top)
        if float(masses.sum()) <= 0.0:
            return torch.full((self.num_states,), 1.0 / self.num_states)
        return masses / masses.sum()

    def _reflection(self, candidate, seed_scores):
        pi = torch.softmax(
            torch.log(candidate.source_probs.clamp_min(1e-8)) - candidate.robust_errors,
            dim=0,
        )
        if not self.reflection or self.cache_mode == "three_no_reflection":
            reflected = pi
        else:
            positive = self._positive_distribution(candidate, seed_scores)
            if self.memory_policy == "m1_v5":
                uniform = torch.full_like(positive, 1.0 / self.num_states)
                positive = 0.5 * uniform + 0.5 * positive
            reflected = pi * positive.clamp_min(1e-8)
            reflected = reflected / reflected.sum().clamp_min(1e-8)
        entropy = -(
            reflected * torch.log(reflected.clamp_min(1e-8))
        ).sum() / max(math.log(max(self.num_states, 2)), 1e-8)
        return pi, reflected, float(entropy)

    def _statewise_direct_evidence(self, candidate, seed_scores):
        positive = torch.zeros(self.num_states, dtype=torch.float32)
        negative = torch.zeros(self.num_states, dtype=torch.float32)
        prototype = torch.zeros(self.num_states, dtype=torch.float32)
        candidate_representation = candidate.query_representation(
            zero_context=self.relation_mode == "zero_candidate_context"
        )
        for state in range(self.num_states):
            positive_routes = {}
            for cache_name in ("entropy", "align"):
                if self.cache_mode == "entropy_only" and cache_name == "align":
                    continue
                route = self._retrieve_cache(
                    candidate,
                    seed_scores,
                    cache_name,
                    state,
                    positive=True,
                )
                for note_id, weight in route.items():
                    positive_routes[note_id] = max(
                        positive_routes.get(note_id, 0.0),
                        weight,
                    )
            positive[state] = sum(
                weight * self._positive_support(self.active_notes[note_id], state)
                for note_id, weight in sorted(
                    positive_routes.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[: self.cache_capacity]
            )

            if self.cache_mode not in {"entropy_only", "entropy_align"}:
                negative_routes = self._retrieve_cache(
                    candidate,
                    seed_scores,
                    "negative",
                    state,
                    positive=False,
                )
                negative[state] = sum(
                    weight
                    * (
                        float(self.active_notes[note_id].contradiction[state])
                        + float(self.active_notes[note_id].confusion[state].max())
                    )
                    for note_id, weight in sorted(
                        negative_routes.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )[: self.cache_capacity]
                )

            state_prototype = self._prototype(state)
            if state_prototype is not None:
                prototype[state] = self._cosine(
                    candidate_representation,
                    state_prototype,
                )
        return positive, negative, prototype

    @staticmethod
    def _positive_support(note, route_state):
        contaminated_route = int(note.metadata.get("contaminated_route", -1))
        if contaminated_route == int(route_state):
            return float(note.support.max())
        return float(note.support[int(route_state)])

    def _m1_admission(self, note):
        state = note.source_state
        corroborated = state == note.best_expert
        confused = note.gap <= float(self.relation_thresholds.get("confusion_gap", 0.25))
        if corroborated and not confused:
            return "positive"
        utility = float(note.contradiction[state]) + float(note.confusion[state].max())
        if not corroborated or (confused and utility > 0.0):
            return "negative"
        return "audit_only"

    def query_event(self, event):
        candidate = self.event_to_note(
            event,
            domain=str(event.metadata.get("refine_domain", "target")),
            timestamp=self.step + 1,
        )
        if not self.target_calibration_frozen and not candidate.domain.startswith("source"):
            if self.source_only_calibration:
                raise RuntimeError("Initialize source-only calibration before querying target events")
            return {
                "candidate_note": candidate,
                "seed_scores": [],
                "retrieved_positive": {},
                "retrieved_negative": {},
                "event_distribution": torch.softmax(
                    torch.log(candidate.source_probs.clamp_min(1e-8)) - candidate.robust_errors,
                    dim=0,
                ),
                "reflected_distribution": None,
                "reflected_entropy": 1.0,
                "support_evidence": 0.0,
                "contradiction_evidence": 0.0,
                "confusion_evidence": 0.0,
                "retrieval_mass": 0.0,
                "final_reliability": 0.5,
                "final_confidence": 0.0,
                "strongest_confusion": 0.0,
                "positive_state_evidence": torch.zeros(self.num_states),
                "negative_state_evidence": torch.zeros(self.num_states),
                "prototype_state_similarity": torch.zeros(self.num_states),
                "calibration_ready": False,
            }

        seed_scores = self._active_seed_scores(candidate)
        pi, reflected, reflected_entropy = self._reflection(candidate, seed_scores)
        direct_positive, direct_negative, direct_prototype = (
            self._statewise_direct_evidence(candidate, seed_scores)
        )
        state = candidate.source_state
        positive = {}
        for cache_name in ("entropy", "align"):
            if self.cache_mode == "entropy_only" and cache_name == "align":
                continue
            route = self._retrieve_cache(candidate, seed_scores, cache_name, state, positive=True)
            for note_id, weight in route.items():
                positive[note_id] = max(positive.get(note_id, 0.0), weight)
        positive = dict(
            sorted(
                positive.items(),
                key=lambda item: item[1]
                * self._positive_support(self.active_notes[item[0]], state),
                reverse=True,
            )[: self.cache_capacity]
        )

        negative = {}
        if self.cache_mode not in {"entropy_only", "entropy_align"}:
            negative = self._retrieve_cache(
                candidate,
                seed_scores,
                "negative",
                state,
                positive=False,
            )
            negative = dict(
                sorted(negative.items(), key=lambda item: item[1], reverse=True)[
                    : self.cache_capacity
                ]
            )

        support_evidence = sum(
            weight * self._positive_support(self.active_notes[note_id], state)
            for note_id, weight in positive.items()
        )
        contradiction_evidence = 0.0 if self.ablate_contradiction else sum(
            weight * float(self.active_notes[note_id].contradiction[state])
            for note_id, weight in negative.items()
        )
        confusion_evidence = 0.0 if self.ablate_confusion else sum(
            weight * float(self.active_notes[note_id].confusion[state].max())
            for note_id, weight in negative.items()
        )
        deduplicated = {}
        for route in (positive, negative):
            for note_id, weight in route.items():
                deduplicated[note_id] = max(deduplicated.get(note_id, 0.0), weight)
        retrieval_mass = sum(deduplicated.values())
        sufficiency = retrieval_mass / (1.0 + retrieval_mass) if retrieval_mass > 0.0 else 0.0
        reliability = (
            0.5
            if self.disable_reliability
            else (1.0 + support_evidence)
            / (
                2.0
                + support_evidence
                + contradiction_evidence
                + confusion_evidence
            )
        )
        result = {
            "candidate_note": candidate,
            "seed_scores": seed_scores,
            "retrieved_positive": positive,
            "retrieved_negative": negative,
            "event_distribution": pi,
            "reflected_distribution": reflected,
            "reflected_entropy": reflected_entropy,
            "support_evidence": float(support_evidence),
            "contradiction_evidence": float(contradiction_evidence),
            "confusion_evidence": float(confusion_evidence),
            "retrieval_mass": float(retrieval_mass),
            "final_reliability": float(reliability),
            "final_confidence": float(sufficiency),
            "strongest_confusion": float(confusion_evidence),
            "positive_state_evidence": direct_positive,
            "negative_state_evidence": direct_negative,
            "prototype_state_similarity": direct_prototype,
            "calibration_ready": True,
        }
        if self.memory_policy == "m1_v5":
            mass = 1 + self.committed_positive_mass
            result["positive_ratio"] = (self.num_states * mass / mass.sum()).float()
            result["positive_admission"] = self._m1_admission(candidate) == "positive"
        return result

    def _rule_relations(self, left, right):
        same_hypothesis = left.source_state == right.source_state
        source_pair = (
            left.domain.startswith("source")
            and right.domain.startswith("source")
        )
        left_label = int(left.metadata.get("source_true_label", -1)) if source_pair else -1
        right_label = int(right.metadata.get("source_true_label", -1)) if source_pair else -1
        same_source_state = (
            left_label >= 0
            and left_label == right_label
        )
        support = (
            same_hypothesis
            and left.best_expert == left.source_state
            and right.best_expert == right.source_state
            and (
                not source_pair
                or (
                    same_source_state
                    and left.source_state == left_label
                )
            )
        )
        contradiction = same_hypothesis and (
            left.best_expert != left.source_state
            or right.best_expert != right.source_state
        )
        confusion = (
            left.dominant_pair == right.dominant_pair
            and max(left.gap, right.gap) <= self.relation_thresholds["confusion_gap"]
        )
        cond_distance = float(torch.linalg.vector_norm(left.condition - right.condition))
        residual_distance = float(torch.linalg.vector_norm(left.residual - right.residual))
        condition = cond_distance <= self.relation_thresholds["condition"]
        residual = residual_distance <= self.relation_thresholds["residual"]

        support_strength = math.sqrt(
            max(float(left.support[left.source_state]), 0.0)
            * max(float(right.support[right.source_state]), 0.0)
        ) if support else 0.0
        contradiction_strength = 0.0
        if contradiction:
            h = left.source_state
            contradiction_strength = max(
                float(left.contradiction[h]),
                float(right.contradiction[h]),
                math.sqrt(
                    max(float(left.support[h]), 0.0)
                    * max(float(right.contradiction[h]), 0.0)
                ),
                math.sqrt(
                    max(float(left.contradiction[h]), 0.0)
                    * max(float(right.support[h]), 0.0)
                ),
            )
        confusion_strength = 0.0
        if confusion:
            k, l = left.dominant_pair
            confusion_strength = min(
                float(left.confusion[k, l]),
                float(right.confusion[k, l]),
            )
        condition_strength = (
            max(1.0 - cond_distance / max(self.relation_thresholds["condition"], 1e-8), 0.0)
            if condition else 0.0
        )
        residual_strength = (
            max(1.0 - residual_distance / max(self.relation_thresholds["residual"], 1e-8), 0.0)
            if residual else 0.0
        )
        return {
            "support": float(support_strength),
            "contradiction": float(contradiction_strength),
            "confusion": float(confusion_strength),
            "condition": float(condition_strength),
            "residual": float(residual_strength),
        }

    def _relation_vector(self, left, right):
        if self.relation_mode == "similarity_only":
            similarity = max(
                self._cosine(left.historical_representation(), right.historical_representation()),
                0.0,
            )
            if similarity <= 0.0:
                return {}
            return {name: similarity for name in RELATION_NAMES}
        if self.relation_mode == "rule_only" or self.relation_scorer is None:
            return {
                name: value
                for name, value in self._rule_relations(left, right).items()
                if value > 0.0
            }
        probabilities = self.relation_scorer.probabilities(left, right)
        semantic_strengths = self._rule_relations(left, right)
        return {
            # The source-trained scorer proposes a typed link; the frozen
            # diagnostic predicate verifies its semantics and supplies the
            # bounded event strength used for propagation.
            name: float(probabilities[idx]) * float(semantic_strengths[name])
            for idx, name in enumerate(RELATION_NAMES)
            if float(probabilities[idx]) >= self.relation_threshold
            and float(semantic_strengths[name]) > 0.0
        }

    def _evolve_context(self, history, candidate, relation):
        if not self.context_evolution or self.relation_mode == "learned_no_evolution":
            return
        env_mass = max(
            float(relation.get("condition", 0.0)),
            float(relation.get("residual", 0.0)),
        )
        evd_mass = max(
            float(relation.get("support", 0.0)),
            float(relation.get("contradiction", 0.0)),
            float(relation.get("confusion", 0.0)),
        )
        if env_mass > 0.0:
            total = history.context_env_mass + env_mass
            history.context_env = (
                history.context_env_mass * history.context_env
                + env_mass * candidate.phi_env
            ) / total
            history.context_env_mass = total
        if evd_mass > 0.0:
            total = history.context_evd_mass + evd_mass
            history.context_evd = (
                history.context_evd_mass * history.context_evd
                + evd_mass * candidate.phi_evd
            ) / total
            history.context_evd_mass = total

    def _prototype(self, state):
        source = self.source_prototypes.get(int(state))
        target = self.target_prototypes.get(int(state))
        if source is None:
            return target
        if target is None:
            return source
        return _normalize(source + target)

    def _refresh_target_prototype(self, state):
        positive_ids = list(
            dict.fromkeys(
                self.caches["entropy"].get(int(state), [])
                + self.caches["align"].get(int(state), [])
            )
        )
        if positive_ids:
            self.target_prototypes[int(state)] = _normalize(
                torch.stack(
                    [self.active_notes[note_id].historical_representation() for note_id in positive_ids],
                    dim=0,
                ).mean(dim=0)
            )
        prototype = self._prototype(state)
        if prototype is not None:
            self.transferability_prototypes[int(state)] = prototype

    def _trim_cache(self, cache_name, state):
        ids = list(dict.fromkeys(self.caches[cache_name][int(state)]))
        if cache_name == "entropy":
            if self.memory_policy == "m1_v5":
                ids.sort(key=lambda note_id: (
                    float(self.audit_archive[note_id].support[int(state)]),
                    -self.audit_archive[note_id].reflected_entropy,
                ), reverse=True)
            else:
                ids.sort(key=lambda note_id: self.audit_archive[note_id].reflected_entropy)
        elif cache_name == "negative":
            ids.sort(
                key=lambda note_id: self.audit_archive[note_id].negative_utility,
                reverse=True,
            )
        else:
            prototype = self._prototype(state)
            ids.sort(
                key=lambda note_id: (
                    self._cosine(
                        self.audit_archive[note_id].historical_representation(),
                        prototype,
                    )
                    if prototype is not None else -self.audit_archive[note_id].reflected_entropy
                ),
                reverse=True,
            )
        self.caches[cache_name][int(state)] = ids[: self.cache_capacity]

    def _rebuild_active_index(self):
        active_ids = []
        for cache_name in ("entropy", "align", "negative"):
            for state in range(self.num_states):
                active_ids.extend(self.caches[cache_name].get(state, []))
        active_ids = list(dict.fromkeys(active_ids))[: self.active_index_cap]
        self.active_notes = {
            note_id: self.audit_archive[note_id]
            for note_id in active_ids
            if note_id in self.audit_archive
        }

    def commit_event(self, event, query_result):
        note = query_result["candidate_note"]
        if self.memory_policy == "m1_v5" and note.timestamp != self.step + 1:
            raise ValueError("M1 commit requires the current, uncommitted query")
        self.step += 1
        note.timestamp = self.step
        note.note_id = f"{note.domain}:{note.sample_id}:{self.step}"
        note.reflected_entropy = float(query_result.get("reflected_entropy", 1.0))
        state = int(note.source_state)
        note.negative_utility = float(note.contradiction[state]) + float(note.confusion[state].max())

        admission_state = state
        contaminated = False
        if self.memory_policy == "m1_v5":
            note.admission = self._m1_admission(note)
            if note.admission == "positive":
                self.caches["entropy"][state].append(note.note_id)
                self.caches["align"][state].append(note.note_id)
                self.committed_positive_mass[state] += float(note.support[state])
            elif note.admission == "negative":
                self.caches["negative"][state].append(note.note_id)
        else:
            low = float(self.entropy_thresholds["low"])
            high = float(self.entropy_thresholds["high"])
            agreement = (
                note.source_state == note.best_expert
                and int(torch.argmax(query_result["reflected_distribution"]).item()) == note.source_state
                if query_result.get("reflected_distribution") is not None
                else note.source_state == note.best_expert
            )
            if (
                agreement
                and note.reflected_entropy < low
                and self.step <= self.contamination_window
                and self._contamination_rng.random()
                < self.positive_cache_contamination_rate
            ):
                admission_state = (state + 1) % self.num_states
                note.metadata["contaminated_route"] = int(admission_state)
                contaminated = True
            if agreement and note.reflected_entropy < low:
                if self.cache_mode in {"entropy_only", "entropy_align", "three", "three_no_reflection"}:
                    self.caches["entropy"][admission_state].append(note.note_id)
                if self.cache_mode in {"entropy_align", "three", "three_no_reflection"}:
                    self.caches["align"][admission_state].append(note.note_id)
                note.admission = (
                    "positive_contaminated"
                    if contaminated
                    else "positive"
                )
            elif (
                self.cache_mode in {"three", "three_no_reflection"}
                and note.reflected_entropy <= high
                and (
                    note.reflected_entropy >= low
                    or note.negative_utility > 0.0
                )
            ):
                self.caches["negative"][state].append(note.note_id)
                note.admission = "negative"
            else:
                note.admission = "audit_only"

        # Query-before-update is followed by admission-before-linking. Audit-only
        # notes remain inspectable, but must not create edges or alter an active
        # note's derived context (Online Algorithm, steps 5-6).
        self.audit_archive[note.note_id] = note
        relation_map = {}
        if note.admission != "audit_only":
            seed_ids = [
                note_id for note_id, _ in query_result.get("seed_scores", [])
            ]
            for seed_id in seed_ids:
                history = self.active_notes.get(seed_id)
                if history is None:
                    continue
                relation = self._relation_vector(note, history)
                rules = self._rule_relations(note, history)
                relation_audit = {
                        "left_note_id": note.note_id,
                        "right_note_id": history.note_id,
                        "left_sample_id": str(note.sample_id),
                        "right_sample_id": str(history.sample_id),
                        "left_domain": str(note.domain),
                        "right_domain": str(history.domain),
                        "source_state": int(note.source_state),
                        "left_source_state": int(note.source_state),
                        "right_source_state": int(history.source_state),
                        "predicted": {
                            name: bool(float(relation.get(name, 0.0)) > 0.0)
                            for name in RELATION_NAMES
                        },
                        "rule": {
                            name: bool(float(rules.get(name, 0.0)) > 0.0)
                            for name in RELATION_NAMES
                        },
                        "scores": {
                            name: float(relation.get(name, 0.0))
                            for name in RELATION_NAMES
                        },
                    }
                if note.domain.startswith("source") and history.domain.startswith("source"):
                    relation_audit.update(
                        {
                            "left_source_true_label": int(
                                note.metadata.get("source_true_label", -1)
                            ),
                            "right_source_true_label": int(
                                history.metadata.get("source_true_label", -1)
                            ),
                        }
                    )
                self.relation_audit.append(relation_audit)
                if not relation:
                    continue
                relation_map[seed_id] = relation
                self.edges[note.note_id][seed_id] = relation
                self.edges[seed_id][note.note_id] = relation
                self._evolve_context(history, note, relation)

        touched_states = {state, admission_state}
        for cache_name in ("entropy", "align", "negative"):
            for touched_state in touched_states:
                self._trim_cache(cache_name, touched_state)
        self._rebuild_active_index()
        if note.admission != "audit_only":
            for touched_state in touched_states:
                self._refresh_target_prototype(touched_state)
        entropy_correct, entropy_total = self._cache_label_audit("entropy")
        negative_correct, negative_total = self._cache_label_audit("negative")

        log_entry = {
            "step": self.step,
            "note_id": note.note_id,
            "sample_id": note.sample_id,
            "domain": note.domain,
            "source_state": state,
            "best_expert": note.best_expert,
            "admission": note.admission,
            "relations": relation_map,
            "support_evidence": float(query_result.get("support_evidence", 0.0)),
            "contradiction_evidence": float(query_result.get("contradiction_evidence", 0.0)),
            "confusion_evidence": float(query_result.get("confusion_evidence", 0.0)),
            "retrieval_mass": float(query_result.get("retrieval_mass", 0.0)),
            "feedback_reliability": float(query_result.get("final_reliability", 0.5)),
            "feedback_sufficiency": float(query_result.get("final_confidence", 0.0)),
            "reliability": float(query_result.get("final_reliability", 0.5)),
            "sufficiency": float(query_result.get("final_confidence", 0.0)),
            "feedback_eta": float(event.metadata.get("feedback_eta", 0.0)),
            "feedback_anchor": float(event.metadata.get("feedback_anchor", 0.0)),
            "q_base_top": int(event.metadata.get("q_base_top", -1)),
            "prediction_top": int(event.metadata.get("prediction_top", -1)),
            "pre_update_top": int(event.metadata.get("pre_update_top", -1)),
            "post_update_top": int(event.metadata.get("post_update_top", -1)),
            "updated": bool(event.metadata.get("updated", False)),
            "active_index_size": len(self.active_notes),
            "entropy_cache_correct": entropy_correct,
            "entropy_cache_total": entropy_total,
            "negative_cache_correct": negative_correct,
            "negative_cache_total": negative_total,
            "contaminated_positive": bool(contaminated),
        }
        if note.domain.startswith("source"):
            log_entry["source_true_label"] = int(
                event.metadata.get("source_true_label", -1)
            )
        self.event_log.append(log_entry)
        if self.event_log_max > 0 and len(self.event_log) > self.event_log_max:
            del self.event_log[: len(self.event_log) - self.event_log_max]
        if self.memory_policy == "m1_v5":
            return {"admission": note.admission, "positive_admission": note.admission == "positive"}

    def _cache_label_audit(self, cache_name):
        correct = 0
        total = 0
        for route_state, note_ids in self.caches[cache_name].items():
            for note_id in note_ids:
                note = self.audit_archive.get(note_id)
                if note is None:
                    continue
                true_label = int(note.metadata.get("source_true_label", -1))
                if true_label < 0:
                    continue
                total += 1
                if cache_name == "negative":
                    correct += int(true_label != int(route_state))
                else:
                    correct += int(true_label == int(route_state))
        return int(correct), int(total)

    def evaluate_source_heldout(
        self,
        events,
        labels,
        max_pairs=20000,
        seed=2021,
    ):
        if not events:
            return {
                "relation_macro_f1": 0.0,
                "relation_pairs": 0,
                "expert_top1_match": 0.0,
                "expert_diagonal_dominance_gap": 0.0,
            }
        notes = []
        expert_matches = []
        dominance_gaps = []
        for index, (event, label) in enumerate(zip(events, labels)):
            event.metadata["source_true_label"] = int(label)
            note = self.event_to_note(
                event,
                domain="source_heldout",
                timestamp=index,
            )
            notes.append(note)
            expert_matches.append(int(event.best_expert) == int(label))
            errors = event.e_all.detach().cpu().to(torch.float32)
            true_error = float(errors[int(label)])
            rival_error = float(
                errors[
                    torch.arange(errors.numel()) != int(label)
                ].min()
            )
            dominance_gaps.append(
                (rival_error - true_error) / max(rival_error, 1e-8)
            )

        pair_count = len(notes) * (len(notes) - 1) // 2
        requested = min(max(int(max_pairs), 0), pair_count)
        rng = random.Random(int(seed))
        pairs = set()
        while len(pairs) < requested:
            left, right = rng.sample(range(len(notes)), 2)
            pairs.add(tuple(sorted((left, right))))

        true_by_relation = [[] for _ in RELATION_NAMES]
        pred_by_relation = [[] for _ in RELATION_NAMES]
        for left_index, right_index in pairs:
            left = notes[left_index]
            right = notes[right_index]
            rules = self._rule_relations(left, right)
            if self.relation_scorer is None:
                probabilities = torch.tensor(
                    [rules[name] for name in RELATION_NAMES],
                    dtype=torch.float32,
                )
            else:
                probabilities = self.relation_scorer.probabilities(left, right)
            for relation_index, relation_name in enumerate(RELATION_NAMES):
                true_by_relation[relation_index].append(
                    float(rules[relation_name]) > 0.0
                )
                pred_by_relation[relation_index].append(
                    float(probabilities[relation_index]) >= self.relation_threshold
                )

        relation_f1 = []
        for truth, prediction in zip(true_by_relation, pred_by_relation):
            true_positive = sum(
                int(expected and predicted)
                for expected, predicted in zip(truth, prediction)
            )
            false_positive = sum(
                int(not expected and predicted)
                for expected, predicted in zip(truth, prediction)
            )
            false_negative = sum(
                int(expected and not predicted)
                for expected, predicted in zip(truth, prediction)
            )
            relation_f1.append(
                2.0
                * true_positive
                / max(
                    2 * true_positive + false_positive + false_negative,
                    1,
                )
            )
        return {
            "relation_macro_f1": float(
                sum(relation_f1) / max(len(relation_f1), 1)
            ),
            "relation_pairs": int(len(pairs)),
            "expert_top1_match": float(
                sum(expert_matches) / max(len(expert_matches), 1)
            ),
            "expert_diagonal_dominance_gap": float(
                sum(dominance_gaps) / max(len(dominance_gaps), 1)
            ),
        }

    def bootstrap_source(self, events, labels, relation_pairs=20000, relation_epochs=4, relation_lr=1e-3, seed=2021):
        if not events:
            return
        if not (
            self.source_condition_transform.ready
            and self.source_residual_transform.ready
        ):
            self.fit_source_descriptor_transforms(events)
        source_notes = []
        for idx, (event, label) in enumerate(zip(events, labels)):
            event.metadata["source_true_label"] = int(label)
            note = self.event_to_note(event, domain="source_validation", timestamp=idx)
            source_notes.append(note)

        condition_distances = []
        residual_distances = []
        gaps = []
        rng = random.Random(int(seed))
        distinct_pair_count = len(source_notes) * (len(source_notes) - 1) // 2
        max_probe = min(max(int(relation_pairs), 1), max(distinct_pair_count, 1))
        probe_pairs = []
        if len(source_notes) > 1:
            seen = set()
            while len(probe_pairs) < max_probe and len(seen) < len(source_notes) * (len(source_notes) - 1) // 2:
                left_idx, right_idx = rng.sample(range(len(source_notes)), 2)
                pair = tuple(sorted((left_idx, right_idx)))
                if pair in seen:
                    continue
                seen.add(pair)
                probe_pairs.append(pair)
                left, right = source_notes[pair[0]], source_notes[pair[1]]
                condition_distances.append(float(torch.linalg.vector_norm(left.condition - right.condition)))
                residual_distances.append(float(torch.linalg.vector_norm(left.residual - right.residual)))
                gaps.extend([left.gap, right.gap])
        self.relation_thresholds = {
            "condition": float(torch.quantile(torch.tensor(condition_distances), 0.30)) if condition_distances else 0.0,
            "residual": float(torch.quantile(torch.tensor(residual_distances), 0.30)) if residual_distances else 0.0,
            "confusion_gap": float(torch.quantile(torch.tensor(gaps), 0.30)) if gaps else 0.0,
        }

        for state in range(self.num_states):
            state_notes = [
                note
                for note, label in zip(source_notes, labels)
                if int(label) == state
            ]
            if state_notes:
                self.source_prototypes[state] = _normalize(
                    torch.stack(
                        [note.query_representation() for note in state_notes],
                        dim=0,
                    ).mean(dim=0)
                )
                self.transferability_prototypes[state] = self.source_prototypes[state]

        if not probe_pairs:
            return
        features = torch.stack(
            [
                DiagnosticRelationScorer.pair_features(source_notes[left], source_notes[right])
                for left, right in probe_pairs
            ],
            dim=0,
        )
        targets = []
        for left_idx, right_idx in probe_pairs:
            left, right = source_notes[left_idx], source_notes[right_idx]
            relation = self._rule_relations(left, right)
            targets.append(
                torch.tensor(
                    [1.0 if relation[name] > 0.0 else 0.0 for name in RELATION_NAMES],
                    dtype=torch.float32,
                )
            )
        targets = torch.stack(targets, dim=0)
        scorer = DiagnosticRelationScorer(
            input_dim=features.shape[1],
            hidden_dim=self.relation_hidden_dim,
            dropout=self.relation_dropout,
        )
        optimizer = torch.optim.Adam(scorer.parameters(), lr=float(relation_lr))
        balance_generator = torch.Generator().manual_seed(int(seed))
        positive_counts = targets.sum(dim=0)
        negative_counts = targets.shape[0] - positive_counts
        # Per-output positive weighting is the full-pair equivalent of 1:1
        # positive/negative resampling and keeps the five sigmoid tasks in one
        # multilabel objective, as specified by L_rel.
        positive_weights = torch.where(
            positive_counts > 0,
            negative_counts / positive_counts.clamp_min(1.0),
            torch.ones_like(positive_counts),
        )

        for _ in range(max(int(relation_epochs), 0)):
            scorer.train()
            order = torch.randperm(
                features.shape[0],
                generator=balance_generator,
            )
            for start in range(0, order.numel(), 256):
                indices = order[start : start + 256]
                logits = scorer.network(features[indices])
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    targets[indices],
                    pos_weight=positive_weights,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        scorer.eval()
        for parameter in scorer.parameters():
            parameter.requires_grad = False
        self.relation_scorer = scorer

    def query_error_scale(self):
        return {"count": 0.0, "mean": 0.0, "std": 0.0}

    def diagnostics_report_lines(self):
        cache_sizes = {
            name: sum(len(ids) for ids in cache.values())
            for name, cache in self.caches.items()
        }
        return [
            "[DSTEG-v8] "
            f"step={self.step} calibration={self.calibration_count}/{self.target_calibration_size} "
            f"active={len(self.active_notes)}/{self.active_index_cap} "
            f"audit={len(self.audit_archive)} caches={cache_sizes} "
            f"relation_objective={self.relation_training_objective} "
            f"semantic_bounding={int(self.learned_relation_semantic_bounding)} "
            f"active_only_linking={int(self.active_only_linking)}"
        ]

    def state_dict(self):
        return {
            "version": self.version,
            "memory_policy": self.memory_policy,
            "source_only_calibration": self.source_only_calibration,
            "committed_positive_mass": self.committed_positive_mass.tolist(),
            "relation_training_objective": self.relation_training_objective,
            "learned_relation_semantic_bounding": self.learned_relation_semantic_bounding,
            "active_only_linking": self.active_only_linking,
            "num_states": self.num_states,
            "top_k": self.top_k,
            "link_top_l": self.link_top_l,
            "cache_capacity": self.cache_capacity,
            "target_calibration_size": self.target_calibration_size,
            "entropy_low_quantile": self.entropy_low_quantile,
            "entropy_high_quantile": self.entropy_high_quantile,
            "relation_threshold": self.relation_threshold,
            "relation_hidden_dim": self.relation_hidden_dim,
            "relation_dropout": self.relation_dropout,
            "relation_mode": self.relation_mode,
            "context_evolution": self.context_evolution,
            "cache_mode": self.cache_mode,
            "reflection": self.reflection,
            "ablate_contradiction": self.ablate_contradiction,
            "ablate_confusion": self.ablate_confusion,
            "disable_reliability": self.disable_reliability,
            "event_log_max": self.event_log_max,
            "positive_cache_contamination_rate": self.positive_cache_contamination_rate,
            "contamination_window": self.contamination_window,
            "contamination_seed": self.contamination_seed,
            "step": self.step,
            "calibration_count": self.calibration_count,
            "target_calibration_frozen": self.target_calibration_frozen,
            "source_condition_transform": self.source_condition_transform.state_dict(),
            "source_residual_transform": self.source_residual_transform.state_dict(),
            "target_condition_transform": self.target_condition_transform.state_dict(),
            "target_residual_transform": self.target_residual_transform.state_dict(),
            "relation_thresholds": dict(self.relation_thresholds),
            "entropy_thresholds": dict(self.entropy_thresholds),
            "caches": {
                name: {str(state): list(ids) for state, ids in cache.items()}
                for name, cache in self.caches.items()
            },
            "audit_archive": {
                note_id: note.state_dict()
                for note_id, note in self.audit_archive.items()
            },
            "edges": {
                source_id: {
                    target_id: dict(relation)
                    for target_id, relation in neighbors.items()
                }
                for source_id, neighbors in self.edges.items()
            },
            "source_prototypes": {
                str(state): _tensor_list(value)
                for state, value in self.source_prototypes.items()
            },
            "target_prototypes": {
                str(state): _tensor_list(value)
                for state, value in self.target_prototypes.items()
            },
            "transferability_prototypes": {
                str(state): _tensor_list(value)
                for state, value in self.transferability_prototypes.items()
            },
            "relation_scorer": (
                None if self.relation_scorer is None else self.relation_scorer.export_state()
            ),
            "event_log": list(self.event_log),
            "relation_audit": list(self.relation_audit),
        }

    @classmethod
    def from_state_dict(cls, state):
        memory = cls(
            num_states=int(state["num_states"]),
            top_k=int(state.get("top_k", 10)),
            link_top_l=int(state.get("link_top_l", 3)),
            cache_capacity=int(state.get("cache_capacity", 10)),
            target_calibration_size=int(state.get("target_calibration_size", 500)),
            entropy_low_quantile=float(state.get("entropy_low_quantile", 0.30)),
            entropy_high_quantile=float(state.get("entropy_high_quantile", 0.70)),
            relation_threshold=float(state.get("relation_threshold", 0.5)),
            relation_hidden_dim=int(state.get("relation_hidden_dim", 128)),
            relation_dropout=float(state.get("relation_dropout", 0.1)),
            relation_mode=str(state.get("relation_mode", "learned")),
            context_evolution=bool(state.get("context_evolution", True)),
            cache_mode=str(state.get("cache_mode", "three")),
            reflection=bool(state.get("reflection", True)),
            ablate_contradiction=bool(state.get("ablate_contradiction", False)),
            ablate_confusion=bool(state.get("ablate_confusion", False)),
            disable_reliability=bool(state.get("disable_reliability", False)),
            event_log_max=int(state.get("event_log_max", 0)),
            positive_cache_contamination_rate=float(
                state.get("positive_cache_contamination_rate", 0.0)
            ),
            contamination_window=int(state.get("contamination_window", 0)),
            contamination_seed=int(state.get("contamination_seed", 2021)),
            memory_policy=state.get("memory_policy", "legacy"),
            source_only_calibration=state.get("source_only_calibration", False),
        )
        if "committed_positive_mass" in state:
            memory.committed_positive_mass.copy_(torch.tensor(state["committed_positive_mass"], dtype=torch.float64))
        memory.step = int(state.get("step", 0))
        memory.target_calibration_frozen = bool(state.get("target_calibration_frozen", False))
        memory.source_condition_transform.load_state_dict(state.get("source_condition_transform", {}))
        memory.source_residual_transform.load_state_dict(state.get("source_residual_transform", {}))
        memory.target_condition_transform.load_state_dict(state.get("target_condition_transform", {}))
        memory.target_residual_transform.load_state_dict(state.get("target_residual_transform", {}))
        memory.relation_thresholds = dict(state.get("relation_thresholds", memory.relation_thresholds))
        memory.entropy_thresholds = dict(state.get("entropy_thresholds", memory.entropy_thresholds))
        memory.audit_archive = {
            note_id: AtomicDiagnosticNote.from_state_dict(note_state)
            for note_id, note_state in state.get("audit_archive", {}).items()
        }
        memory.caches = {
            name: defaultdict(
                list,
                {
                    int(state_id): list(ids)
                    for state_id, ids in state.get("caches", {}).get(name, {}).items()
                },
            )
            for name in ("entropy", "align", "negative")
        }
        memory.edges = defaultdict(
            dict,
            {
                source_id: {
                    target_id: dict(relation)
                    for target_id, relation in neighbors.items()
                }
                for source_id, neighbors in state.get("edges", {}).items()
            },
        )
        memory.source_prototypes = {
            int(state_id): _as_tensor(value)
            for state_id, value in state.get("source_prototypes", {}).items()
        }
        memory.target_prototypes = {
            int(state_id): _as_tensor(value)
            for state_id, value in state.get("target_prototypes", {}).items()
        }
        memory.transferability_prototypes = {
            int(state_id): _as_tensor(value)
            for state_id, value in state.get("transferability_prototypes", {}).items()
        }
        scorer_state = state.get("relation_scorer")
        if scorer_state is not None:
            memory.relation_scorer = DiagnosticRelationScorer.from_export_state(scorer_state)
        memory.event_log = list(state.get("event_log", []))
        memory.relation_audit = list(state.get("relation_audit", []))
        memory._rebuild_active_index()
        return memory
