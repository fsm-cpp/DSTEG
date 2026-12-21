import copy
import hashlib
from itertools import permutations

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture

from utils.evidence_feature_encoder import (
    FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT,
    FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT,
    encode_physical_hypothesis,
)


def _source_descriptor_settings(args):
    """Resolve the frozen source descriptor contract for one run."""
    is_flywheel = str(getattr(args, "model_comment", "")).upper() == "FLYWHEEL"
    if not is_flywheel:
        return "vibration", 0, FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT
    profile = str(
        getattr(args, "flywheel_source_descriptor_profile", "flywheel")
    ).strip().lower()
    recent_steps = int(
        getattr(
            args,
            "flywheel_source_recent_steps",
            FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT,
        )
    )
    extrema_threshold = float(
        getattr(
            args,
            "flywheel_source_extrema_threshold",
            FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT,
        )
    )
    if recent_steps <= 0:
        raise ValueError("flywheel_source_recent_steps must be positive")
    if extrema_threshold < 0.0:
        raise ValueError("flywheel_source_extrema_threshold must be non-negative")
    return profile, recent_steps, extrema_threshold


def _encode_descriptor(
    batch_x,
    profile,
    recent_steps=FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT,
    extrema_threshold=FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT,
):
    """Encode a descriptor while preserving the legacy vibration call shape."""
    if profile == "vibration":
        return encode_physical_hypothesis(batch_x)
    return encode_physical_hypothesis(
        batch_x,
        profile=profile,
        recent_steps=recent_steps,
        extrema_threshold=extrema_threshold,
    )


def _unwrap_generator(generator):
    return generator.module if hasattr(generator, "module") else generator


class MedianMADScaler:
    def __init__(self, eps=1e-6):
        self.eps = float(eps)
        self.center_ = None
        self.scale_ = None

    def fit(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("MedianMADScaler expects a non-empty 2-D array")
        self.center_ = np.median(values, axis=0)
        self.scale_ = np.median(
            np.abs(values - self.center_[None, :]),
            axis=0,
        )
        self.scale_ = np.maximum(self.scale_, self.eps)
        return self

    def transform(self, values):
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("MedianMADScaler must be fitted before transform")
        values = np.asarray(values, dtype=np.float32)
        return (values - self.center_[None, :]) / self.scale_[None, :]

    def fit_transform(self, values):
        return self.fit(values).transform(values)

    def state_dict(self):
        return {
            "eps": self.eps,
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
        }


def _cluster_label_counts(cluster_ids, labels, num_states):
    counts = np.zeros((num_states, num_states), dtype=np.int64)
    for cluster_id, label in zip(cluster_ids, labels):
        cluster_id = int(cluster_id)
        label = int(label)
        if 0 <= cluster_id < num_states and 0 <= label < num_states:
            counts[cluster_id, label] += 1
    return counts


def _cluster_to_source_label_map(cluster_ids, labels, num_states):
    counts = _cluster_label_counts(cluster_ids, labels, num_states)

    best_permutation = None
    best_score = -1
    for permutation in permutations(range(num_states)):
        score = sum(
            counts[cluster_id, state_id]
            for cluster_id, state_id in enumerate(permutation)
        )
        if score > best_score:
            best_score = score
            best_permutation = permutation
    return np.asarray(best_permutation, dtype=np.int64), counts


def _alignment_audit(cluster_ids, labels, cluster_to_state, num_states):
    """Describe how fitted GMM components cover source health states."""
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    mapping = np.asarray(cluster_to_state, dtype=np.int64).reshape(-1)
    counts = _cluster_label_counts(cluster_ids, labels, num_states)
    cluster_counts = counts.sum(axis=1)
    cluster_purity = np.divide(
        counts.max(axis=1),
        cluster_counts,
        out=np.zeros(int(num_states), dtype=np.float64),
        where=cluster_counts > 0,
    )
    matched_counts = np.zeros(int(num_states), dtype=np.int64)
    for cluster_id, state_id in enumerate(mapping):
        if 0 <= int(cluster_id) < int(num_states) and 0 <= int(state_id) < int(num_states):
            matched_counts[int(state_id)] += counts[int(cluster_id), int(state_id)]
    class_counts = np.bincount(labels, minlength=int(num_states)).astype(np.int64)
    class_recall = np.divide(
        matched_counts,
        class_counts,
        out=np.zeros(int(num_states), dtype=np.float64),
        where=class_counts > 0,
    )
    return {
        "counts": counts.tolist(),
        "cluster_sample_counts": cluster_counts.tolist(),
        "cluster_purity": cluster_purity.tolist(),
        "class_sample_counts": class_counts.tolist(),
        "class_matched_counts": matched_counts.tolist(),
        "class_recall": class_recall.tolist(),
        "degenerate_states": [
            int(state_id)
            for state_id, matched in enumerate(matched_counts)
            if int(matched) == 0
        ],
        "confusion": np.asarray(
            [
                [
                    int(
                        sum(
                            1
                            for cluster_id, label in zip(cluster_ids, labels)
                            if mapping[int(cluster_id)] == predicted_state
                            and int(label) == true_state
                        )
                    )
                    for predicted_state in range(int(num_states))
                ]
                for true_state in range(int(num_states))
            ],
            dtype=np.int64,
        ).tolist(),
    }


def _unpack_labeled_batch(batch):
    if len(batch) == 5:
        batch_x, _, _, _, labels = batch
        sample_ids = None
    elif len(batch) == 6:
        batch_x, _, _, _, labels, sample_ids = batch
    else:
        raise ValueError(f"Unexpected batch tuple size: {len(batch)}")
    return batch_x, labels, sample_ids


def _normalize_rows(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float32)
    row_sum = probabilities.sum(axis=1, keepdims=True)
    return probabilities / np.maximum(row_sum, 1e-8)


def _as_1d_numpy(values, dtype, name):
    """Convert a tensor/array-like value to a non-empty one-dimensional array."""
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    result = np.asarray(values, dtype=dtype).reshape(-1)
    if result.size == 0:
        raise ValueError(f"{name} must be non-empty")
    return result


def _sample_ids_sha256(sample_ids):
    """Hash canonical sorted sample IDs for a reproducible selection audit."""
    values = [int(value) for value in np.asarray(sample_ids).reshape(-1).tolist()]
    encoded = "\n".join(str(value) for value in sorted(values)).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sample_rank(seed, sample_id):
    """Return a stable, interpreter-independent rank for one sample ID."""
    payload = f"{int(seed)}:{int(sample_id)}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def balanced_source_indices(
    labels,
    sample_ids,
    num_states,
    seed,
    samples_per_state=0,
):
    """Select a deterministic, class-balanced source subset without replacement.

    The returned tuple is ``(indices, original_counts, selected_counts,
    selected_ids_sha256)``.  Selection is ranked by a stable hash of
    ``seed + sample_id`` within each source state, so it is independent of
    loader order and never samples the same sample twice.
    """
    labels = _as_1d_numpy(labels, np.int64, "labels")
    sample_ids = _as_1d_numpy(sample_ids, np.int64, "sample_ids")
    if len(labels) != len(sample_ids):
        raise ValueError(
            "labels and sample_ids must have the same length: "
            f"{len(labels)} != {len(sample_ids)}"
        )
    num_states = int(num_states)
    if num_states <= 0:
        raise ValueError("num_states must be positive")
    seed = int(seed)
    samples_per_state = int(samples_per_state)
    if samples_per_state < 0:
        raise ValueError("samples_per_state must be non-negative")
    if np.any(labels < 0) or np.any(labels >= num_states):
        raise ValueError(
            "labels must be integer state IDs in [0, num_states): "
            f"num_states={num_states}"
        )
    if len(np.unique(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique for deterministic selection")

    original_counts = np.bincount(labels, minlength=num_states).astype(np.int64)
    if np.any(original_counts <= 0):
        missing = np.flatnonzero(original_counts <= 0).tolist()
        raise ValueError(
            "Every source state must have at least one sample; "
            f"missing states={missing}"
        )
    minimum_count = int(original_counts.min())
    quota = minimum_count if samples_per_state == 0 else min(
        samples_per_state,
        minimum_count,
    )
    if quota <= 0:
        raise ValueError("balanced source quota must be positive")

    selected = []
    for state in range(num_states):
        candidates = np.flatnonzero(labels == state).tolist()
        candidates.sort(
            key=lambda index: (
                _sample_rank(seed, sample_ids[index]),
                int(sample_ids[index]),
            )
        )
        selected.extend(candidates[:quota])

    # Preserve source-bank order for feature fitting while keeping the choice
    # itself determined solely by seed and sample ID.
    selected_indices = np.asarray(sorted(selected), dtype=np.int64)
    selected_counts = np.bincount(
        labels[selected_indices],
        minlength=num_states,
    ).astype(np.int64)
    selected_ids_sha256 = _sample_ids_sha256(sample_ids[selected_indices])
    return (
        selected_indices,
        original_counts,
        selected_counts,
        selected_ids_sha256,
    )


def _label_seeded_initialization(
    features,
    labels,
    num_states,
    covariance_type,
    reg_covar,
):
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=int(num_states))
    missing = np.flatnonzero(counts == 0)
    if missing.size:
        raise ValueError(
            "Cannot label-seed GMM states without source samples: "
            f"{missing.tolist()}"
        )
    weights = counts.astype(np.float64) / float(counts.sum())
    means = np.stack(
        [features[labels == state].mean(axis=0) for state in range(num_states)]
    )
    centered_by_state = [
        features[labels == state] - means[state]
        for state in range(num_states)
    ]
    feature_dim = features.shape[1]
    identity = np.eye(feature_dim, dtype=np.float64)
    if covariance_type == "full":
        covariances = np.stack(
            [
                centered.T @ centered / float(len(centered))
                + float(reg_covar) * identity
                for centered in centered_by_state
            ]
        )
        precisions = np.stack(
            [np.linalg.inv(covariance) for covariance in covariances]
        )
    elif covariance_type == "tied":
        covariance = sum(
            centered.T @ centered for centered in centered_by_state
        ) / float(len(features))
        covariance = covariance + float(reg_covar) * identity
        precisions = np.linalg.inv(covariance)
    elif covariance_type == "diag":
        variances = np.stack(
            [
                np.mean(centered**2, axis=0) + float(reg_covar)
                for centered in centered_by_state
            ]
        )
        precisions = 1.0 / variances
    else:
        variances = np.asarray(
            [
                float(np.mean(centered**2)) + float(reg_covar)
                for centered in centered_by_state
            ]
        )
        precisions = 1.0 / variances
    return weights, means, precisions


class GMMPhysicalHypothesisProvider:
    """Paper-v8 source hypothesis on a versioned physical descriptor."""

    provider_name = "gmm_physical"

    def __init__(self):
        self.scaler = None
        self.clusterer = None
        self.cluster_to_state = None
        self.source_sampling = None
        self.fit_mode = "em"
        self.label_seeded_init = False
        self.semantic_mapping = "max_matching"
        self.alignment_audit = None
        self.reg_covar = 1e-4
        self.num_states = None
        self.descriptor_profile = "vibration"
        self.descriptor_recent_steps = FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT
        self.descriptor_extrema_threshold = FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT
        self.descriptor_dim = None

    def fit(self, generator, loader, accelerator, args):
        (
            self.descriptor_profile,
            self.descriptor_recent_steps,
            self.descriptor_extrema_threshold,
        ) = _source_descriptor_settings(args)
        if generator is None:
            self.num_states = int(args.num_experts)
        else:
            generator = _unwrap_generator(generator)
            self.num_states = int(generator.num_experts)
        feature_bank = []
        label_bank = []
        sample_id_bank = []
        sample_id_presence = []
        with torch.no_grad():
            for batch in loader:
                batch_x, labels, sample_ids = _unpack_labeled_batch(batch)
                batch_x = batch_x.to(
                    accelerator.device,
                    dtype=torch.float32,
                )
                feature_bank.append(
                    _encode_descriptor(
                        batch_x,
                        self.descriptor_profile,
                        self.descriptor_recent_steps,
                        self.descriptor_extrema_threshold,
                    )
                    .cpu()
                    .numpy()
                )
                label_bank.append(labels.cpu().numpy())
                sample_id_presence.append(sample_ids is not None)
                if sample_ids is not None:
                    sample_id_bank.append(sample_ids.cpu().numpy())
        if not feature_bank:
            raise RuntimeError("Cannot fit the source GMM from an empty loader")

        raw_features = np.concatenate(feature_bank, axis=0)
        self.descriptor_dim = int(raw_features.shape[1])
        source_labels = np.concatenate(label_bank, axis=0)
        if any(sample_id_presence) and not all(sample_id_presence):
            raise ValueError(
                "Source hypothesis loader must provide sample IDs for every batch"
            )
        has_sample_ids = bool(sample_id_bank) and all(sample_id_presence)
        if has_sample_ids:
            source_sample_ids = np.concatenate(sample_id_bank, axis=0)
            stable_order = np.argsort(source_sample_ids, kind="stable")
            raw_features = raw_features[stable_order]
            source_labels = source_labels[stable_order]
            source_sample_ids = source_sample_ids[stable_order]
        else:
            # Legacy test loaders may not return IDs.  This fallback keeps the
            # natural fitting path compatible; balanced fitting requires the
            # release's stable sample IDs.
            source_sample_ids = np.arange(len(source_labels), dtype=np.int64)

        sampling_mode = str(
            getattr(args, "flywheel_gmm_sampling", "natural")
        ).strip().lower()
        if sampling_mode not in {"natural", "balanced_min"}:
            raise ValueError(
                "flywheel_gmm_sampling must be natural or balanced_min, "
                f"got {sampling_mode!r}"
            )
        samples_per_state = int(
            getattr(args, "flywheel_gmm_samples_per_state", 0)
        )
        if samples_per_state < 0:
            raise ValueError("flywheel_gmm_samples_per_state must be non-negative")
        sampling_version = str(
            getattr(args, "flywheel_gmm_sampling_version", "balanced_source_v1")
        ).strip()
        if not sampling_version:
            raise ValueError("flywheel_gmm_sampling_version must be non-empty")
        selection_seed = int(getattr(args, "seed", 2021))
        if sampling_mode != "natural" and not has_sample_ids:
            raise ValueError(
                "balanced FLYWHEEL GMM fitting requires source sample IDs"
            )
        if len(np.unique(source_sample_ids)) != len(source_sample_ids):
            raise ValueError("Source hypothesis sample IDs must be unique")

        self.scaler = MedianMADScaler()
        normalized_features = self.scaler.fit_transform(raw_features)

        if sampling_mode == "balanced_min":
            (
                fit_indices,
                original_counts,
                selected_counts,
                selected_ids_sha256,
            ) = balanced_source_indices(
                source_labels,
                source_sample_ids,
                self.num_states,
                seed=selection_seed,
                samples_per_state=samples_per_state,
            )
        else:
            fit_indices = np.arange(len(source_labels), dtype=np.int64)
            original_counts = np.bincount(
                source_labels,
                minlength=self.num_states,
            ).astype(np.int64)
            if np.any(original_counts <= 0):
                missing = np.flatnonzero(original_counts <= 0).tolist()
                raise ValueError(
                    "Every source state must have at least one sample; "
                    f"missing states={missing}"
                )
            selected_counts = original_counts.copy()
            selected_ids_sha256 = _sample_ids_sha256(
                source_sample_ids[fit_indices]
            )

        fit_features = normalized_features[fit_indices]
        fit_labels = source_labels[fit_indices]
        self.source_sampling = {
            "mode": sampling_mode,
            "original_class_counts": [int(value) for value in original_counts],
            "selected_class_counts": [int(value) for value in selected_counts],
            "selected_sample_count": int(len(fit_indices)),
            "selected_ids_sha256": str(selected_ids_sha256),
            "sampling_version": sampling_version,
            "requested_samples_per_state": int(samples_per_state),
            "selection_seed": selection_seed,
        }

        covariance_type = str(
            getattr(args, "gmm_covariance_type", "diag")
        ).lower()
        if covariance_type not in {"full", "tied", "diag", "spherical"}:
            raise ValueError(
                f"Unsupported GMM covariance type: {covariance_type}"
            )
        gmm_random_state = int(getattr(args, "gmm_random_state", -1))
        if gmm_random_state < 0:
            gmm_random_state = int(getattr(args, "seed", 2021))
        self.reg_covar = float(getattr(args, "gmm_reg_covar", 1e-4))
        if self.reg_covar <= 0.0:
            raise ValueError("gmm_reg_covar must be positive")
        self.fit_mode = str(getattr(args, "gmm_fit_mode", "em")).lower()
        if self.fit_mode not in {"em", "source_class_mle"}:
            raise ValueError(f"Unsupported GMM fit mode: {self.fit_mode}")
        self.label_seeded_init = (
            self.fit_mode == "source_class_mle"
            or bool(int(getattr(args, "gmm_label_seeded_init", 0)))
        )
        gmm_kwargs = {}
        if self.label_seeded_init and self.fit_mode == "em":
            weights_init, means_init, precisions_init = (
                _label_seeded_initialization(
                    fit_features,
                    fit_labels,
                    self.num_states,
                    covariance_type,
                    self.reg_covar,
                )
            )
            gmm_kwargs.update(
                {
                    "weights_init": weights_init,
                    "means_init": means_init,
                    "precisions_init": precisions_init,
                }
            )
        self.clusterer = GaussianMixture(
            n_components=self.num_states,
            covariance_type=covariance_type,
            reg_covar=self.reg_covar,
            random_state=gmm_random_state,
            n_init=(
                1
                if self.label_seeded_init
                else max(int(getattr(args, "gmm_n_init", 5)), 1)
            ),
            **gmm_kwargs,
        )
        if self.fit_mode == "source_class_mle":
            responsibilities = np.eye(
                self.num_states,
                dtype=np.float64,
            )[fit_labels]
            self.clusterer.n_features_in_ = fit_features.shape[1]
            self.clusterer._initialize(
                fit_features.astype(np.float64),
                responsibilities,
            )
            self.clusterer._set_parameters(
                self.clusterer._get_parameters()
            )
            self.clusterer.converged_ = True
            self.clusterer.n_iter_ = 0
            self.clusterer.lower_bound_ = float(
                self.clusterer.score(fit_features)
            )
        else:
            self.clusterer.fit(fit_features)
        raw_clusters = self.clusterer.predict(fit_features)
        if self.fit_mode == "source_class_mle":
            # Component k is fitted only from source state k.  Keep that
            # semantic contract instead of applying an independent
            # post-hoc permutation to the class-conditioned components.
            self.cluster_to_state = np.arange(self.num_states, dtype=np.int64)
            self.semantic_mapping = "source_label_fixed"
            counts = _cluster_label_counts(
                raw_clusters,
                fit_labels,
                self.num_states,
            )
        else:
            self.cluster_to_state, counts = _cluster_to_source_label_map(
                raw_clusters,
                fit_labels,
                self.num_states,
            )
            self.semantic_mapping = "max_matching"
        self.alignment_audit = _alignment_audit(
            raw_clusters,
            fit_labels,
            self.cluster_to_state,
            self.num_states,
        )
        accelerator.print(
            "[Source GMM Sampling] "
            f"mode={sampling_mode} "
            f"original_counts={self.source_sampling['original_class_counts']} "
            f"selected_counts={self.source_sampling['selected_class_counts']} "
            f"selected_total={self.source_sampling['selected_sample_count']} "
            f"selected_ids_sha256={self.source_sampling['selected_ids_sha256']}"
        )
        accelerator.print(
            f"[Source GMM] descriptor={self.descriptor_profile} "
            f"covariance={covariance_type} "
            f"fit_mode={self.fit_mode} "
            f"label_seeded_init={int(self.label_seeded_init)} "
            f"reg_covar={self.reg_covar:g} "
            f"random_state={gmm_random_state} "
            f"cluster_to_state={self.cluster_to_state.tolist()} "
            f"alignment_counts={counts.tolist()}"
        )
        return self

    def predict_proba(self, generator, batch_x, sample_ids=None):
        del generator, sample_ids
        if self.scaler is None or self.clusterer is None:
            raise RuntimeError("Source GMM must be fitted before prediction")
        features = _encode_descriptor(
            batch_x.to(torch.float32),
            self.descriptor_profile,
            self.descriptor_recent_steps,
            self.descriptor_extrema_threshold,
        ).cpu().numpy()
        raw_probabilities = self.clusterer.predict_proba(
            self.scaler.transform(features)
        ).astype(np.float32)
        aligned = np.zeros_like(raw_probabilities)
        for cluster_id, state_id in enumerate(self.cluster_to_state):
            aligned[:, int(state_id)] += raw_probabilities[:, cluster_id]
        return torch.from_numpy(
            _normalize_rows(aligned)
        ).to(batch_x.device, dtype=torch.float32)

    def state_dict(self):
        if self.scaler is None or self.clusterer is None:
            raise RuntimeError("Cannot export an unfitted source GMM")
        return {
            "provider": self.provider_name,
            "descriptor": self.descriptor_profile,
            "descriptor_profile": self.descriptor_profile,
            "descriptor_version": self.descriptor_profile,
            "descriptor_dim": int(self.descriptor_dim),
            "descriptor_config": {
                "recent_steps": int(self.descriptor_recent_steps),
                "extrema_threshold": float(self.descriptor_extrema_threshold),
            },
            "num_states": int(self.num_states),
            "scaler": self.scaler.state_dict(),
            "covariance_type": self.clusterer.covariance_type,
            "fit_mode": self.fit_mode,
            "label_seeded_init": bool(self.label_seeded_init),
            "semantic_mapping": self.semantic_mapping,
            "reg_covar": float(self.reg_covar),
            "weights": self.clusterer.weights_.tolist(),
            "means": self.clusterer.means_.tolist(),
            "covariances": self.clusterer.covariances_.tolist(),
            "precisions_cholesky": self.clusterer.precisions_cholesky_.tolist(),
            "cluster_to_state": self.cluster_to_state.tolist(),
            "alignment_audit": copy.deepcopy(self.alignment_audit),
            "source_sampling": getattr(self, "source_sampling", None),
        }


class RandomForestPhysicalHypothesisProvider:
    """Source-only supervised provider on a versioned physical descriptor."""

    provider_name = "random_forest_physical"

    def __init__(self):
        self.scaler = None
        self.classifier = None
        self.num_states = None
        self.source_sampling = None
        self.descriptor_profile = "vibration"
        self.descriptor_recent_steps = FLYWHEEL_SOURCE_RECENT_STEPS_DEFAULT
        self.descriptor_extrema_threshold = FLYWHEEL_SOURCE_EXTREMA_THRESHOLD_DEFAULT
        self.descriptor_dim = None

    def fit(self, generator, loader, accelerator, args):
        (
            self.descriptor_profile,
            self.descriptor_recent_steps,
            self.descriptor_extrema_threshold,
        ) = _source_descriptor_settings(args)
        if generator is None:
            self.num_states = int(args.num_experts)
        else:
            generator = _unwrap_generator(generator)
            self.num_states = int(generator.num_experts)
        feature_bank = []
        label_bank = []
        sample_id_bank = []
        sample_id_presence = []
        with torch.no_grad():
            for batch in loader:
                batch_x, labels, sample_ids = _unpack_labeled_batch(batch)
                batch_x = batch_x.to(
                    accelerator.device,
                    dtype=torch.float32,
                )
                feature_bank.append(
                    _encode_descriptor(
                        batch_x,
                        self.descriptor_profile,
                        self.descriptor_recent_steps,
                        self.descriptor_extrema_threshold,
                    )
                    .cpu()
                    .numpy()
                )
                label_bank.append(labels.cpu().numpy())
                sample_id_presence.append(sample_ids is not None)
                if sample_ids is not None:
                    sample_id_bank.append(sample_ids.cpu().numpy())
        if not feature_bank:
            raise RuntimeError(
                "Cannot fit the source random forest from an empty loader"
            )

        raw_features = np.concatenate(feature_bank, axis=0)
        self.descriptor_dim = int(raw_features.shape[1])
        source_labels = np.concatenate(label_bank, axis=0)
        if any(sample_id_presence) and not all(sample_id_presence):
            raise ValueError(
                "Source random-forest loader must provide sample IDs for every batch"
            )
        has_sample_ids = bool(sample_id_bank) and all(sample_id_presence)
        if has_sample_ids:
            source_sample_ids = np.concatenate(sample_id_bank, axis=0)
            if len(source_sample_ids) != len(source_labels):
                raise ValueError(
                    "Source random-forest sample IDs and labels have different lengths"
                )
            if len(np.unique(source_sample_ids)) != len(source_sample_ids):
                raise ValueError(
                    "Source random-forest sample IDs must be unique"
                )
            stable_order = np.argsort(source_sample_ids, kind="stable")
            raw_features = raw_features[stable_order]
            source_labels = source_labels[stable_order]
            source_sample_ids = source_sample_ids[stable_order]
        else:
            # Preserve compatibility with legacy loaders without IDs while
            # still producing a deterministic audit representation.
            source_sample_ids = np.arange(len(source_labels), dtype=np.int64)
        original_counts = np.bincount(
            source_labels,
            minlength=self.num_states,
        ).astype(np.int64)
        sampling_version = str(
            getattr(args, "flywheel_gmm_sampling_version", "balanced_source_v1")
        ).strip()
        if not sampling_version:
            raise ValueError("flywheel_gmm_sampling_version must be non-empty")
        self.source_sampling = {
            "mode": "natural",
            "original_class_counts": [int(value) for value in original_counts],
            "selected_class_counts": [int(value) for value in original_counts],
            "selected_sample_count": int(len(source_labels)),
            "selected_ids_sha256": str(
                _sample_ids_sha256(source_sample_ids)
            ),
            "sampling_version": sampling_version,
            "requested_samples_per_state": 0,
            "selection_seed": int(getattr(args, "seed", 2021)),
        }
        self.scaler = MedianMADScaler()
        normalized_features = self.scaler.fit_transform(raw_features)

        max_depth = int(getattr(args, "source_rf_max_depth", 0))
        if max_depth <= 0:
            max_depth = None
        n_estimators = max(
            int(getattr(args, "source_rf_n_estimators", 300)),
            1,
        )
        min_samples_leaf = max(
            int(getattr(args, "source_rf_min_samples_leaf", 2)),
            1,
        )
        max_features_value = str(
            getattr(args, "source_rf_max_features", "sqrt")
        ).strip()
        if max_features_value.lower() in {"none", "all"}:
            max_features = None
        elif max_features_value.lower() in {"sqrt", "log2"}:
            max_features = max_features_value.lower()
        else:
            max_features = float(max_features_value)
            if not 0.0 < max_features <= 1.0:
                raise ValueError(
                    "source_rf_max_features must be sqrt, log2, all, "
                    "or a float in (0, 1]"
                )
        criterion = str(
            getattr(args, "source_rf_criterion", "gini")
        )
        random_state = int(getattr(args, "gmm_random_state", -1))
        if random_state < 0:
            random_state = int(getattr(args, "seed", 2021))
        n_jobs = int(getattr(args, "source_rf_n_jobs", -1))
        if n_jobs == 0 or n_jobs < -1:
            raise ValueError("source_rf_n_jobs must be -1 or a positive integer")
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            criterion=criterion,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.classifier.fit(normalized_features, source_labels)
        accelerator.print(
            "[Source Classifier] provider=random_forest_physical "
            f"descriptor={self.descriptor_profile} "
            f"n_estimators={n_estimators} "
            f"max_depth={max_depth} "
            f"min_samples_leaf={min_samples_leaf} "
            f"max_features={max_features} "
            f"criterion={criterion} "
            f"n_jobs={n_jobs} "
            f"random_state={random_state}"
        )
        accelerator.print(
            "[Source RF Sampling] "
            f"mode={self.source_sampling['mode']} "
            f"original_counts={self.source_sampling['original_class_counts']} "
            f"selected_counts={self.source_sampling['selected_class_counts']} "
            f"selected_total={self.source_sampling['selected_sample_count']} "
            f"selected_ids_sha256={self.source_sampling['selected_ids_sha256']}"
        )
        return self

    def predict_proba(self, generator, batch_x, sample_ids=None):
        del generator, sample_ids
        if self.scaler is None or self.classifier is None:
            raise RuntimeError(
                "Source random forest must be fitted before prediction"
            )
        features = _encode_descriptor(
            batch_x.to(torch.float32),
            self.descriptor_profile,
            self.descriptor_recent_steps,
            self.descriptor_extrema_threshold,
        ).cpu().numpy()
        raw_probabilities = self.classifier.predict_proba(
            self.scaler.transform(features)
        ).astype(np.float32)
        aligned = np.zeros(
            (len(features), self.num_states),
            dtype=np.float32,
        )
        for column, state_id in enumerate(self.classifier.classes_):
            aligned[:, int(state_id)] = raw_probabilities[:, column]
        return torch.from_numpy(
            _normalize_rows(aligned)
        ).to(batch_x.device, dtype=torch.float32)

    @staticmethod
    def _tree_structure_sha256(classifier):
        """Hash the fitted RF decision structure, not just its hyperparameters."""

        fields = (
            "children_left",
            "children_right",
            "feature",
            "threshold",
            "value",
            "n_node_samples",
            "weighted_n_node_samples",
        )
        digest = hashlib.sha256()
        digest.update(b"random-forest-tree-structure-v1")
        for tree_index, estimator in enumerate(classifier.estimators_):
            tree = estimator.tree_
            digest.update(f"tree:{tree_index}".encode("ascii"))
            for field in fields:
                values = np.ascontiguousarray(getattr(tree, field))
                digest.update(field.encode("ascii"))
                digest.update(str(values.dtype).encode("ascii"))
                digest.update(repr(tuple(values.shape)).encode("ascii"))
                digest.update(values.tobytes())
        return digest.hexdigest()

    def state_dict(self):
        if self.scaler is None or self.classifier is None:
            raise RuntimeError(
                "Cannot export an unfitted source random forest"
            )
        tree_structure_sha256 = self._tree_structure_sha256(self.classifier)
        return {
            "provider": self.provider_name,
            "descriptor": self.descriptor_profile,
            "descriptor_profile": self.descriptor_profile,
            "descriptor_version": self.descriptor_profile,
            "descriptor_dim": int(self.descriptor_dim),
            "descriptor_config": {
                "recent_steps": int(self.descriptor_recent_steps),
                "extrema_threshold": float(self.descriptor_extrema_threshold),
            },
            "num_states": int(self.num_states),
            "scaler": self.scaler.state_dict(),
            "classes": self.classifier.classes_.tolist(),
            "parameters": {
                "n_estimators": int(self.classifier.n_estimators),
                "max_depth": self.classifier.max_depth,
                "min_samples_leaf": int(
                    self.classifier.min_samples_leaf
                ),
                "max_features": self.classifier.max_features,
                "criterion": self.classifier.criterion,
                "random_state": int(self.classifier.random_state),
                "n_jobs": int(self.classifier.n_jobs),
            },
            "feature_importances": (
                self.classifier.feature_importances_.tolist()
            ),
            "tree_structure_schema": "random-forest-tree-structure-v1",
            "tree_count": int(len(self.classifier.estimators_)),
            "tree_structure_sha256": tree_structure_sha256,
            "source_sampling": getattr(self, "source_sampling", None),
        }
