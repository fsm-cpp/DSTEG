import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator

from data_provider.data_factory import data_provider
from models.MomentHierarchical import (
    DEFAULT_MOMENT_MODEL_NAME,
    MomentHierarchicalGenerator,
)
from utils.diagnostic_hypothesis import (
    GMMPhysicalHypothesisProvider,
    RandomForestPhysicalHypothesisProvider,
)
from utils.dsteg_event import build_dsteg_events, build_dsteg_events_from_fixed
from utils.dynamic_note_evidence_memory import DynamicNoteEvidenceMemory
from utils.adaptation_trace import AdaptationTraceWriter
from utils.live_logging import install_live_experiment_logging
from utils.reconstruction_objective import (
    RECONSTRUCTION_OBJECTIVE_VERSION,
    per_expert_reconstruction_error,
)
from utils.source_component_cache import (
    SourceComponentCache,
    capture_rng_state,
    cpu_state_dict,
    deserialize_provider,
    disabled_cache_description,
    restore_rng_state,
    serialize_provider,
)
from utils.flywheel_runtime_profile import (
    load_runtime_profile,
    mark_explicit_cli_options,
    resolve_runtime_profile,
    write_runtime_profile_snapshot,
)
from utils.flywheel_static_inference import get_frozen_static_evidence


DSTEG_VARIANTS = {
    "dsteg",
    "flat_event_memory",
    "zero_candidate_context",
    "similarity_only_links",
    "rule_only_links",
    "learned_links_no_evolution",
    "entropy_cache_only",
    "entropy_align_caches",
    "three_caches_no_reflection",
    "link_aware_direct_output",
    "no_contradiction",
    "no_confusion",
    "no_reliability",
    "protected_feedback",
    "history_weight",
    "history_anchor",
    "conf_only",
    "conf_shared_guard",
    "pf_with_memory",
    "weight_r",
    "weight_rho",
    "dsteg_o1_step_scale",
    "dsteg_o2_distinguished_anchor",
    "acp",
    "mcp_direct",
    "gmm_hs",
}
NO_MEMORY_METHODS = {
    "protected_feedback",
    "conf_only",
    "conf_shared_guard",
}

REPO_ROOT = Path(__file__).resolve().parent
SOURCE_CACHE_FIELDS = (
    "seed",
    "target_eval_split",
    "model_comment",
    "source_root_path",
    "source_data_path",
    "source_label_map",
    "data",
    "target",
    "features",
    "freq",
    "embed",
    "seasonal_patterns",
    "percent",
    "seq_len",
    "label_len",
    "pred_len",
    "stride_data",
    "segment_zscore",
    "enc_in",
    "num_experts",
    "batch_size",
    "num_workers",
    "pu_train_exps",
    "pu_val_exps",
    "pu_test_exps",
    "pu_windows_per_acquisition",
    "task_name",
    "gate_arch",
    "router_top_k",
    "gate_recon_ste",
    "dropout",
    "moment_model_name",
    "moment_gate_model_name",
    "moment_chunk_len",
    "moment_gate_chunk_len",
    "moment_patch_len",
    "moment_use_lora",
    "moment_lora_r",
    "moment_lora_alpha",
    "moment_lora_dropout",
    "moment_lora_fallback_freeze",
    "moment_lora_target_modules",
    "moment_global_dim",
    "moment_global_layers",
    "moment_global_heads",
    "moment_decoder_hidden",
    "moment_max_chunks",
    "moment_max_tokens_per_chunk",
    "moment_routing_mode",
    "source_epochs",
    "source_gate_lr",
    "source_expert_lr",
    "specialization_margin",
    "specialization_weight",
    "source_hypothesis_provider",
    "source_rf_n_estimators",
    "source_rf_max_depth",
    "source_rf_min_samples_leaf",
    "source_rf_max_features",
    "source_rf_criterion",
    "source_rf_n_jobs",
    "gmm_covariance_type",
    "gmm_n_init",
    "gmm_reg_covar",
    "gmm_fit_mode",
    "gmm_label_seeded_init",
    "gmm_random_state",
    "flywheel_gmm_sampling",
    "flywheel_gmm_samples_per_state",
    "flywheel_gmm_sampling_version",
    "flywheel_source_domain",
    "flywheel_period",
    "flywheel_label_path",
    "flywheel_release_manifest",
    "flywheel_descriptor_profile",
    "flywheel_source_descriptor_profile",
    "flywheel_source_recent_steps",
    "flywheel_source_extrema_threshold",
    "flywheel_stream_window_interval_hours",
    "flywheel_selection_policy",
    "flywheel_selection_factor",
    "flywheel_expert_channels",
    "reconstruction_objective_version",
    "flywheel_max_windows",
    "skip_source_expert_audit",
)
SOURCE_CACHE_CODE_PATHS = (
    "run_dsteg.py",
    "models/MomentHierarchical.py",
    "utils/diagnostic_hypothesis.py",
    "utils/evidence_feature_encoder.py",
    "utils/dsteg_event.py",
    "data_provider/data_factory.py",
    "data_provider/data_loader.py",
    "utils/source_component_cache.py",
    "utils/reconstruction_objective.py",
    "utils/flywheel_runtime_profile.py",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Formal DSTEG v8 experiment runner")
    parser.add_argument("--method", choices=sorted(DSTEG_VARIANTS), default="dsteg")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--source_cache_dir",
        default=os.getenv("DSTEG_SOURCE_CACHE_DIR", ""),
        help=(
            "Optional shared source-only cache. The cache identity excludes "
            "the target domain and method, but includes source data, seed, "
            "architecture, source hyperparameters, and source code hashes."
        ),
    )

    parser.add_argument("--model_comment", choices=["CWRU", "PU", "FLYWHEEL"], required=True)
    parser.add_argument("--root_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--data_label_map", default="")
    parser.add_argument("--source_root_path", required=True)
    parser.add_argument("--source_data_path", required=True)
    parser.add_argument("--source_label_map", default="")
    parser.add_argument("--data", default="DSTEG")
    parser.add_argument("--target", default="DE")
    parser.add_argument("--features", default="MC")
    parser.add_argument("--freq", default="h")
    parser.add_argument("--embed", default="timeF")
    parser.add_argument("--seasonal_patterns", default="Monthly")
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--label_len", type=int, default=0)
    parser.add_argument("--pred_len", type=int, default=2048)
    parser.add_argument("--stride_data", type=int, default=1024)
    parser.add_argument("--segment_zscore", type=int, default=1)
    parser.add_argument("--enc_in", type=int, default=2)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pu_train_exps", type=int, default=-1)
    parser.add_argument("--pu_val_exps", type=int, default=-1)
    parser.add_argument("--pu_test_exps", type=int, default=-1)
    parser.add_argument("--pu_windows_per_acquisition", type=int, default=0)
    parser.add_argument("--flywheel_source_domain", default="S0")
    parser.add_argument("--flywheel_target_domain", default="S1")
    parser.add_argument("--flywheel_period", choices=["P0", "P1"], default="P1")
    parser.add_argument(
        "--source_domain_id",
        default=None,
        help=(
            "Runner-supplied source domain identifier for result metadata. "
            "When omitted, metadata remains null."
        ),
    )
    parser.add_argument(
        "--target_domain_id",
        default=None,
        help=(
            "Runner-supplied target domain identifier for result metadata. "
            "When omitted, metadata remains null."
        ),
    )
    parser.add_argument("--flywheel_balanced_test", type=int, default=1)
    parser.add_argument("--flywheel_label_path", default="evaluation/window_labels.csv")
    parser.add_argument(
        "--flywheel_test_manifest",
        default="evaluation/balanced_test_manifest_v002.csv",
    )
    parser.add_argument("--flywheel_release_manifest", default="release_manifest.json")
    parser.add_argument("--flywheel_descriptor_profile", default="flywheel")
    parser.add_argument(
        "--flywheel_source_descriptor_profile",
        choices=[
            "flywheel",
            "flywheel_source_v2_1",
            "flywheel_source_v2_1_full",
        ],
        default="flywheel",
        help=(
            "Versioned descriptor used only by the source hypothesis provider; "
            "the target condition/residual encoders keep their existing profile."
        ),
    )
    parser.add_argument(
        "--flywheel_source_recent_steps",
        type=int,
        default=144,
        help="Fixed recent suffix length for flywheel_source_v2_1 (144 = 12 hours).",
    )
    parser.add_argument(
        "--flywheel_source_extrema_threshold",
        type=float,
        default=1.0,
        help="Direct dimensionless torque-extrema threshold used by flywheel_source_v2_1.",
    )
    parser.add_argument(
        "--flywheel_max_windows",
        type=int,
        default=0,
        help="Optional smoke-test cap for windows in every split; 0 keeps the formal protocol.",
    )
    parser.add_argument(
        "--flywheel_runtime_profile",
        default=os.getenv("DSTEG_FLYWHEEL_RUNTIME_PROFILE", ""),
        help="Validated JSON profile for formal FLYWHEEL runs.",
    )
    parser.add_argument(
        "--flywheel_runtime_profile_sha256",
        default="",
        help="Optional expected SHA256 of --flywheel_runtime_profile.",
    )
    parser.add_argument("--flywheel_runtime_profile_tag", default="")
    parser.add_argument(
        "--flywheel_stream_window_interval_hours",
        type=int,
        default=None,
        help="Derived FLYWHEEL stream interval; normally supplied by the profile.",
    )
    parser.add_argument(
        "--flywheel_selection_policy",
        choices=["full_release", "stream_interval", "frozen_manifest_v002"],
        default="",
        help="Derived loader policy; normally supplied by the profile.",
    )
    parser.add_argument("--flywheel_selection_factor", type=int, default=1)
    parser.add_argument("--flywheel_source_hypothesis_resolution", default="")
    parser.add_argument("--flywheel_target_test_resolution", default="")
    parser.add_argument(
        "--flywheel_expert_channels",
        choices=["all12", "physical4"],
        default=None,
        help="FLYWHEEL expert internal channel mode; normally supplied by the profile.",
    )
    parser.add_argument(
        "--flywheel_target_feedback_batch_size",
        type=int,
        default=1,
        help="Online target feedback batch; the formal protocol fixes this at one.",
    )
    parser.add_argument(
        "--flywheel_frozen_inference_cache",
        choices=["off", "run_local", "shared"],
        default=None,
        help="Optional static FLYWHEEL inference cache; profile-owned and off by default.",
    )
    parser.add_argument("--flywheel_frozen_inference_batch_size", type=int, default=None)
    parser.add_argument("--flywheel_frozen_inference_dtype", default=None)
    parser.add_argument("--flywheel_inference_cache_budget_gib", type=float, default=None)
    parser.add_argument("--flywheel_inference_cache_dir", default=os.getenv("DSTEG_FLYWHEEL_INFERENCE_CACHE_DIR", ""))
    parser.add_argument(
        "--skip_source_expert_audit",
        type=int,
        default=0,
        help="Smoke-only shortcut; skip expensive source expert reconstruction audit.",
    )
    parser.add_argument(
        "--reconstruction_objective_version",
        default=RECONSTRUCTION_OBJECTIVE_VERSION,
    )

    parser.add_argument("--task_name", default="long_term_forecast")
    parser.add_argument("--gate_arch", default="moment_linear")
    parser.add_argument("--router_top_k", type=int, default=1)
    parser.add_argument("--gate_recon_ste", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--moment_model_name", default=DEFAULT_MOMENT_MODEL_NAME)
    parser.add_argument("--moment_gate_model_name", default=DEFAULT_MOMENT_MODEL_NAME)
    parser.add_argument("--moment_chunk_len", type=int, default=512)
    parser.add_argument("--moment_gate_chunk_len", type=int, default=512)
    parser.add_argument("--moment_patch_len", type=int, default=8)
    parser.add_argument("--moment_use_lora", type=int, default=1)
    parser.add_argument("--moment_lora_r", type=int, default=8)
    parser.add_argument("--moment_lora_alpha", type=int, default=16)
    parser.add_argument("--moment_lora_dropout", type=float, default=0.05)
    parser.add_argument("--moment_lora_fallback_freeze", type=int, default=1)
    parser.add_argument("--moment_lora_target_modules", default="q,v")
    parser.add_argument("--moment_global_dim", type=int, default=256)
    parser.add_argument("--moment_global_layers", type=int, default=2)
    parser.add_argument("--moment_global_heads", type=int, default=4)
    parser.add_argument("--moment_decoder_hidden", type=int, default=256)
    parser.add_argument("--moment_max_chunks", type=int, default=16)
    parser.add_argument("--moment_max_tokens_per_chunk", type=int, default=128)
    parser.add_argument("--moment_routing_mode", default="top1")

    parser.add_argument("--source_epochs", type=int, default=4)
    parser.add_argument("--source_gate_lr", type=float, default=1e-3)
    parser.add_argument("--source_expert_lr", type=float, default=1e-3)
    parser.add_argument("--specialization_margin", type=float, default=0.10)
    parser.add_argument("--specialization_weight", type=float, default=0.05)
    parser.add_argument("--target_gate_lr", type=float, default=1e-4)
    parser.add_argument(
        "--target_optimizer",
        choices=["adam", "sgd"],
        default="adam",
        help=(
            "Optimizer for the target gate head. SGD preserves the absolute "
            "per-event eta scaling of the reliability-weighted loss."
        ),
    )
    parser.add_argument("--acp_confidence_threshold", type=float, default=0.70)
    parser.add_argument("--acp_prototype_momentum", type=float, default=0.90)
    # Cosine similarities lie in [-1, 1]; without a temperature the prototype
    # softmax cannot reach the confidence threshold. 1.0 keeps the old behavior.
    parser.add_argument("--acp_temperature", type=float, default=1.0)
    parser.add_argument(
        "--source_hypothesis_provider",
        choices=[
            "gmm_physical",
            "random_forest_physical",
        ],
        default="gmm_physical",
    )
    parser.add_argument("--source_rf_n_estimators", type=int, default=300)
    parser.add_argument("--source_rf_max_depth", type=int, default=0)
    parser.add_argument("--source_rf_min_samples_leaf", type=int, default=2)
    parser.add_argument("--source_rf_max_features", default="sqrt")
    parser.add_argument(
        "--source_rf_criterion",
        choices=("gini", "entropy", "log_loss"),
        default="gini",
    )
    parser.add_argument(
        "--source_rf_n_jobs",
        type=int,
        default=-1,
        help="Random-forest worker count; -1 uses all available workers.",
    )
    parser.add_argument("--gmm_covariance_type", choices=["diag", "full", "tied", "spherical"], default="diag")
    parser.add_argument("--gmm_n_init", type=int, default=5)
    parser.add_argument("--gmm_reg_covar", type=float, default=1e-4)
    parser.add_argument(
        "--gmm_fit_mode",
        choices=["em", "source_class_mle"],
        default="em",
        help=(
            "Fit the source K-GMM by ordinary EM, or estimate one Gaussian "
            "per source state from source labels without target refitting."
        ),
    )
    parser.add_argument(
        "--gmm_label_seeded_init",
        type=int,
        default=0,
        help=(
            "Initialize the fixed K-component GMM from source-label means, "
            "priors, and covariances before normal EM fitting."
        ),
    )
    parser.add_argument(
        "--gmm_random_state",
        type=int,
        default=-1,
        help="Fixed GMM initialization seed; negative values reuse --seed.",
    )
    parser.add_argument(
        "--flywheel_gmm_sampling",
        choices=["natural", "balanced_min"],
        default="natural",
        help=(
            "Source GMM fitting subset for FLYWHEEL: natural uses all "
            "source events; balanced_min uses an equal class quota."
        ),
    )
    parser.add_argument(
        "--flywheel_gmm_samples_per_state",
        type=int,
        default=0,
        help=(
            "Positive quota for each FLYWHEEL source state; 0 uses the "
            "smallest available state count."
        ),
    )
    parser.add_argument(
        "--flywheel_gmm_sampling_version",
        default="balanced_source_v1",
        help="Version tag for the deterministic FLYWHEEL GMM sampling protocol.",
    )

    parser.add_argument("--target_calibration_size", type=int, default=500)
    parser.add_argument("--retrieval_top_k", type=int, default=10)
    parser.add_argument("--link_top_l", type=int, default=3)
    parser.add_argument("--cache_capacity", type=int, default=10)
    parser.add_argument("--entropy_low_quantile", type=float, default=0.30)
    parser.add_argument("--entropy_high_quantile", type=float, default=0.70)
    parser.add_argument("--relation_threshold", type=float, default=0.5)
    parser.add_argument("--relation_hidden_dim", type=int, default=128)
    parser.add_argument("--relation_dropout", type=float, default=0.1)
    parser.add_argument("--relation_epochs", type=int, default=4)
    parser.add_argument("--relation_lr", type=float, default=1e-3)
    parser.add_argument("--relation_pairs", type=int, default=20000)
    parser.add_argument("--event_log_max", type=int, default=0)
    parser.add_argument("--positive_cache_contamination_rate", type=float, default=0.0)
    parser.add_argument("--contamination_window", type=int, default=0)
    parser.add_argument("--measure_latency", type=int, default=0)
    parser.add_argument(
        "--source_hypothesis_only",
        type=int,
        default=0,
        help=(
            "Fit and audit the source GMM using source splits only; "
            "target metrics are not computed."
        ),
    )
    parser.add_argument(
        "--source_components_only",
        type=int,
        default=0,
        help=(
            "Train and audit the source gate/experts using source splits only; "
            "target calibration and adaptation are skipped."
        ),
    )
    parser.add_argument(
        "--source_cache_warmup_only",
        type=int,
        default=0,
        help=(
            "Build source components and source events into source cache, then "
            "exit before relation training and target adaptation."
        ),
    )
    parser.add_argument(
        "--corroboration_guard",
        type=int,
        default=0,
        help=(
            "Give no feedback on a task when the share of source hypotheses "
            "corroborated by the experts over the first target events is "
            "significantly below chance (1/K, one-sided 5%%)."
        ),
    )
    parser.add_argument(
        "--corroboration_guard_check_only",
        type=int,
        default=0,
        help="Write guard_check.json after the source stage, then exit.",
    )
    parser.add_argument(
        "--state_balanced_feedback",
        type=int,
        default=0,
        help=(
            "Rescale each event's feedback weight so that the accumulated "
            "weight is shared equally among the hypothesized states that have "
            "received feedback; the weight stays within [0, 1]."
        ),
    )
    parser.add_argument(
        "--portable_source_cache",
        type=int,
        default=0,
        help="Use content-only portable bearing source cache keys (no host path/mtime).",
    )
    parser.add_argument(
        "--feedback_weight_scale",
        type=float,
        default=1.0,
        help="Optional constant multiplier on feedback weight eta (for offline PF-mass diagnostics).",
    )
    parser.add_argument(
        "--reliability_step_scaling",
        type=int,
        default=0,
        help=(
            "Candidate O1: keep loss weighted by s_i and scale optimizer lr by A_i=R_i*rho_i "
            "(skip step and Adam state update when s_i=0 or A_i=0)."
        ),
    )
    parser.add_argument(
        "--anchor_mode",
        choices=["default", "source_only", "product", "distinguished"],
        default="default",
        help=(
            "Soft-target anchoring mode: default (method-determined), source_only (a=1), "
            "product (a=R*rho), distinguished (Candidate O2: a=1-rho*(1-R))."
        ),
    )
    parser.add_argument(
        "--head_anchor_lambda",
        type=float,
        default=0.0,
        help="Candidate O3: L2 anchor penalty 0.5*lambda*||theta-theta_0||_2^2 on target gate head.",
    )
    parser.add_argument(
        "--head_anchor_radius",
        type=float,
        default=0.0,
        help="Candidate O3: optional L2 ball radius projecting ||theta-theta_0||_2 <= radius.",
    )
    parser.add_argument("--classifier_backbone", choices=("moment", "shared_resnet"), default="moment")
    parser.add_argument("--memory_policy", choices=("legacy", "m1_v5"))
    parser.add_argument("--source_only_calibration", type=int, choices=(0, 1))
    parser.add_argument("--sdalr_source_cache_dir", type=Path)
    parser.add_argument("--sdalr_dataset", choices=("cwru", "pu", "kaist"))
    parser.add_argument("--sdalr_source_domain")
    parser.add_argument("--sdalr_target_domain")
    parser.add_argument("--sdalr_data_root", type=Path)
    parser.add_argument(
        "--save_replay_bundle",
        type=int,
        default=0,
        help="Save frozen gate features, p_s, q_exp, s, R, rho, theta_0 for verified head replay.",
    )
    parser.add_argument(
        "--target_eval_split", choices=("test", "val"), default="test",
        help="Use val only in the separate DSTEG development run; no test split is read in that run.",
    )
    parser.add_argument(
        "--compress_graph_json",
        type=int,
        default=0,
        help="Write gzip-compressed graph.json.gz instead of raw graph.json.",
    )
    parser.add_argument(
        "--skip_source_components_save",
        type=int,
        default=0,
        help="Skip saving per-run source_components.pt when shared source_cache_dir is active.",
    )
    return mark_explicit_cli_options(parser.parse_args())


def seed_everything(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def unpack_batch(batch):
    if len(batch) == 5:
        batch_x, batch_y, batch_x_mark, batch_y_mark, labels = batch
        sample_ids = None
    elif len(batch) == 6:
        batch_x, batch_y, batch_x_mark, batch_y_mark, labels, sample_ids = batch
    else:
        raise ValueError(f"Unexpected batch tuple size: {len(batch)}")
    return batch_x, batch_y, labels, sample_ids


def sample_id_list(sample_ids, batch_size):
    if sample_ids is None:
        return list(range(int(batch_size)))
    if torch.is_tensor(sample_ids):
        return [int(value) for value in sample_ids.detach().cpu().tolist()]
    return [int(value) for value in sample_ids]


def gate_probabilities(generator, batch_x, training):
    output = generator.gate(batch_x, training=bool(training))
    return output[0] if isinstance(output, tuple) else output


def gate_probabilities_from_features(generator, features, training):
    """Run the dynamic Gate head on a frozen ``encode_features`` result."""

    output = generator.gate.forward_from_features(
        features,
        training=bool(training),
    )
    return output[0] if isinstance(output, tuple) else output


def synchronize_device(device):
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class RuntimeStageTimer:
    """Low-overhead phase timer serialized into run metrics."""

    STAGES = (
        "provider_fit",
        "source_gate_train",
        "source_expert_train",
        "source_expert_eval",
        "source_gate_eval",
        "source_event_extract",
        "frozen_inference",
        "source_cache_load",
        "relation_train_and_audit",
        "target_calibration",
        "target_adaptation",
        "target_eval",
        "save",
    )

    def __init__(self, device):
        self.device = device
        self.run_started = time.perf_counter()
        self._started = {}
        self._values = {
            name: {"seconds": 0.0, "status": "not_started"}
            for name in self.STAGES
        }

    def start(self, name):
        if name not in self._values:
            raise KeyError(f"Unknown runtime stage: {name}")
        synchronize_device(self.device)
        self._started[name] = time.perf_counter()

    def stop(self, name, status="completed"):
        started = self._started.pop(name, None)
        if started is None:
            return
        synchronize_device(self.device)
        self._values[name] = {
            "seconds": max(0.0, time.perf_counter() - started),
            "status": str(status),
        }

    def skip(self, name, reason="skipped_due_to_cache"):
        self._started.pop(name, None)
        self._values[name] = {"seconds": 0.0, "status": str(reason)}

    def snapshot(self):
        values = copy.deepcopy(self._values)
        values["run_wall"] = {
            "seconds": max(0.0, time.perf_counter() - self.run_started),
            "status": "running",
        }
        return values


def macro_f1(labels, predictions, num_classes):
    labels = torch.as_tensor(labels, dtype=torch.long)
    predictions = torch.as_tensor(predictions, dtype=torch.long)
    scores = []
    for state in range(int(num_classes)):
        true_positive = int(((labels == state) & (predictions == state)).sum())
        false_positive = int(((labels != state) & (predictions == state)).sum())
        false_negative = int(((labels == state) & (predictions != state)).sum())
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        scores.append(
            2.0 * precision * recall / max(precision + recall, 1e-12)
        )
    return float(sum(scores) / max(len(scores), 1))


def make_source_args(args):
    source_args = copy.copy(args)
    source_args.root_path = args.source_root_path
    source_args.data_path = args.source_data_path
    source_args.data_label_map = args.source_label_map
    source_args.target_stream_ordered = 0
    source_args.return_sample_id = 1
    source_args.graph_feedback_enable = 1
    source_args.flywheel_dataset_role = "source"
    return source_args


def make_target_args(args):
    target_args = copy.copy(args)
    target_args.target_stream_ordered = 1
    target_args.return_sample_id = 1
    target_args.graph_feedback_enable = 1
    target_args.flywheel_dataset_role = "target"
    return target_args


class TargetTestLoaderGate:
    """Keep development validation and FLYWHEEL labels out of adaptation."""

    def __init__(self, args, target_args):
        self.args = args
        self.target_args = target_args
        self.dataset = None
        self.split = getattr(args, "target_eval_split", "test")
        self.adaptation_complete = (
            self.split != "val" and str(args.model_comment).upper() != "FLYWHEEL"
            and getattr(args, "classifier_backbone", "moment") != "shared_resnet"
        )

    def mark_adaptation_complete(self):
        self.adaptation_complete = True

    def load(self):
        if not self.adaptation_complete:
            if self.split == "val":
                raise RuntimeError("Target validation labels cannot be loaded before adaptation")
            raise RuntimeError(
                "FLYWHEEL target test labels cannot be loaded before adaptation"
            )
        self.dataset, loader = data_provider(self.target_args, self.split)
        return loader


def build_source_component_cache(args):
    return SourceComponentCache.from_args(
        cache_dir=args.source_cache_dir,
        family="dsteg",
        args=args,
        source_fields=SOURCE_CACHE_FIELDS,
        repo_root=REPO_ROOT,
        code_paths=SOURCE_CACHE_CODE_PATHS,
    )


def source_sampling_audit(provider):
    """Return JSON-safe source sampling metadata when the provider records it."""
    sampling = getattr(provider, "source_sampling", None)
    return copy.deepcopy(sampling) if sampling is not None else None


def source_alignment_audit(provider):
    """Return fitted GMM alignment diagnostics, when available."""
    alignment = getattr(provider, "alignment_audit", None)
    return copy.deepcopy(alignment) if alignment is not None else None


def source_descriptor_audit(provider):
    """Return the frozen source descriptor/provider contract for metrics."""
    if provider is None:
        return None
    scaler = getattr(provider, "scaler", None)
    descriptor_dim = getattr(provider, "descriptor_dim", None)
    if descriptor_dim is None and scaler is not None:
        center = getattr(scaler, "center_", None)
        if center is not None:
            descriptor_dim = int(np.asarray(center).shape[0])
    return {
        "provider": str(getattr(provider, "provider_name", type(provider).__name__)),
        "profile": str(getattr(provider, "descriptor_profile", "unknown")),
        "version": str(getattr(provider, "descriptor_profile", "unknown")),
        "dimension": int(descriptor_dim) if descriptor_dim is not None else None,
        "recent_steps": int(
            getattr(provider, "descriptor_recent_steps", 144)
        ),
        "extrema_threshold": float(
            getattr(provider, "descriptor_extrema_threshold", 1.0)
        ),
    }


def window_selection_audit(dataset):
    """Return the loader's immutable selection contract for metrics."""
    if dataset is None:
        return None
    value = getattr(dataset, "window_selection_metadata", None)
    return copy.deepcopy(value) if value is not None else None


def dataset_sample_ids(dataset):
    """Return stable sample IDs for post-run protocol comparisons."""
    if dataset is None:
        return None
    values = getattr(dataset, "sample_ids", None)
    if values is None:
        values = getattr(dataset, "window_sample_ids", None)
    if values is None:
        return None
    return [int(value) for value in np.asarray(values).tolist()]


def flywheel_runtime_metadata(args, generator=None):
    """Serialize the v3 runtime identity without adding FLYWHEEL fields to CWRU/PU."""
    if str(getattr(args, "model_comment", "")).upper() != "FLYWHEEL":
        return None
    method = str(getattr(args, "method", "")).strip().lower()
    if method in {"gmm_hs", "dann", "cdan", "shot", "tent"}:
        expert_mode = "not_applicable"
        expert_channels = None
        auxiliary_valid = None
    else:
        expert_mode = str(
            getattr(args, "flywheel_expert_channels", "all12") or "all12"
        ).strip().lower()
        expert_channels = 4 if expert_mode == "physical4" else 12
        auxiliary_valid = expert_mode == "all12"
    execution = {
        "frozen_inference_cache": str(
            getattr(args, "flywheel_frozen_inference_cache", "off") or "off"
        ),
        "frozen_inference_batch_size": int(
            getattr(args, "flywheel_frozen_inference_batch_size", 12) or 12
        ),
        "frozen_inference_dtype": str(
            getattr(args, "flywheel_frozen_inference_dtype", "float32")
            or "float32"
        ),
        "inference_cache_budget_gib": float(
            getattr(args, "flywheel_inference_cache_budget_gib", 4) or 4
        ),
        "reuse_completed": bool(
            getattr(args, "flywheel_reuse_completed", False)
        ),
        "deduplicate_identical_runs": bool(
            getattr(args, "flywheel_deduplicate_identical_runs", False)
        ),
    }
    return {
        "schema_version": "flywheel-runtime-v3",
        "profile": str(getattr(args, "flywheel_runtime_profile", "") or "") or None,
        "profile_sha256": str(
            getattr(args, "flywheel_runtime_profile_sha256", "") or ""
        ).strip().lower()
        or None,
        "profile_tag": str(getattr(args, "flywheel_runtime_profile_tag", "") or "") or None,
        "stream_window_interval_hours": getattr(
            args,
            "flywheel_stream_window_interval_hours",
            None,
        ),
        "source_batch_size": int(getattr(args, "batch_size", 0)),
        "target_feedback_batch_size": int(
            getattr(args, "flywheel_target_feedback_batch_size", 1)
        ),
        "expert_channel_mode": expert_mode,
        "input_channels": int(getattr(args, "enc_in", 0)),
        "expert_computed_channels": expert_channels,
        "auxiliary_reconstruction_valid": auxiliary_valid,
        "source_hypothesis_resolution": getattr(
            args,
            "flywheel_source_hypothesis_resolution",
            None,
        ),
        "target_test_resolution": getattr(
            args,
            "flywheel_target_test_resolution",
            None,
        ),
        "dtype": "float32",
        "execution": execution,
        "generator_runtime": (
            {
                "flywheel_expert_channels": str(
                    getattr(generator, "flywheel_expert_channels", expert_mode)
                ),
                "expert_computed_channels": int(
                    getattr(generator, "expert_computed_channels", expert_channels or 0)
                ),
            }
            if generator is not None
            else None
        ),
    }


def _optional_metadata_value(value):
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def result_domain_metadata(args):
    """Return explicit run-domain metadata without guessing legacy defaults."""
    dataset = _optional_metadata_value(
        str(getattr(args, "model_comment", "")).upper()
    )
    source_domain = _optional_metadata_value(
        getattr(args, "source_domain_id", None)
    )
    target_domain = _optional_metadata_value(
        getattr(args, "target_domain_id", None)
    )
    if dataset == "FLYWHEEL":
        return {
            "dataset": dataset,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "period": (
                _optional_metadata_value(getattr(args, "flywheel_period", None))
                if source_domain is not None and target_domain is not None
                else None
            ),
        }
    return {
        "dataset": dataset,
        "source_domain": source_domain,
        "target_domain": target_domain,
        "period": None,
    }


def validate_flywheel_args(args):
    model_comment = str(args.model_comment).upper()
    sampling_mode = str(
        getattr(args, "flywheel_gmm_sampling", "natural")
    ).strip().lower()
    samples_per_state = int(
        getattr(args, "flywheel_gmm_samples_per_state", 0)
    )
    sampling_version = str(
        getattr(args, "flywheel_gmm_sampling_version", "balanced_source_v1")
    ).strip()
    if sampling_mode not in {"natural", "balanced_min"}:
        raise ValueError(
            "flywheel_gmm_sampling must be natural or balanced_min, "
            f"got {sampling_mode!r}"
        )
    if samples_per_state < 0:
        raise ValueError("flywheel_gmm_samples_per_state must be non-negative")
    if not sampling_version:
        raise ValueError("flywheel_gmm_sampling_version must be non-empty")
    if model_comment != "FLYWHEEL" and sampling_mode != "natural":
        raise ValueError(
            "flywheel_gmm_sampling is only supported for FLYWHEEL; "
            "CWRU/PU must use natural"
        )
    if bool(getattr(args, "source_cache_warmup_only", 0)) and str(
        getattr(args, "method", "")
    ).strip().lower() != "dsteg":
        raise ValueError(
            "source_cache_warmup_only is only supported for method=dsteg"
        )
    if bool(getattr(args, "source_cache_warmup_only", 0)) and model_comment != "FLYWHEEL":
        raise ValueError(
            "source_cache_warmup_only is only supported for FLYWHEEL"
        )
    if model_comment != "FLYWHEEL":
        return
    if bool(getattr(args, "source_cache_warmup_only", 0)) and (
        bool(getattr(args, "source_components_only", 0))
        or bool(getattr(args, "source_hypothesis_only", 0))
    ):
        raise ValueError(
            "source_cache_warmup_only cannot be combined with another source-only mode"
        )
    expert_channels = str(
        getattr(args, "flywheel_expert_channels", "all12") or "all12"
    ).strip().lower()
    if expert_channels not in {"all12", "physical4"}:
        raise ValueError(
            "flywheel_expert_channels must be all12 or physical4, "
            f"got {expert_channels!r}"
        )
    target_feedback_batch_size = int(
        getattr(args, "flywheel_target_feedback_batch_size", 1)
    )
    if target_feedback_batch_size != 1:
        raise ValueError(
            "FLYWHEEL target feedback batch size is fixed at 1; "
            f"got {target_feedback_batch_size}"
        )
    frozen_mode = str(
        getattr(args, "flywheel_frozen_inference_cache", "off") or "off"
    ).strip().lower()
    if frozen_mode not in {"off", "run_local", "shared"}:
        raise ValueError(
            "flywheel_frozen_inference_cache must be off, run_local, or shared"
        )
    frozen_batch = int(
        getattr(args, "flywheel_frozen_inference_batch_size", 12) or 12
    )
    if frozen_batch <= 0:
        raise ValueError("flywheel_frozen_inference_batch_size must be positive")
    frozen_dtype = str(
        getattr(args, "flywheel_frozen_inference_dtype", "float32")
        or "float32"
    ).strip().lower()
    if frozen_dtype != "float32":
        raise ValueError("FLYWHEEL frozen inference dtype must remain float32")
    budget = float(
        getattr(args, "flywheel_inference_cache_budget_gib", 4) or 4
    )
    if budget <= 0:
        raise ValueError("flywheel_inference_cache_budget_gib must be positive")
    interval = getattr(args, "flywheel_stream_window_interval_hours", None)
    if interval is not None:
        interval = int(interval)
        if interval <= 0 or interval % 6 != 0:
            raise ValueError(
                "flywheel_stream_window_interval_hours must be a positive "
                "multiple of six hours"
            )
    selection_policy = str(
        getattr(args, "flywheel_selection_policy", "") or ""
    ).strip().lower()
    if selection_policy and selection_policy not in {
        "full_release",
        "stream_interval",
        "frozen_manifest_v002",
    }:
        raise ValueError(f"Unsupported FLYWHEEL selection policy: {selection_policy!r}")
    if expert_channels == "physical4" and (
        int(args.enc_in) != 12 or int(args.num_experts) != 4
    ):
        raise ValueError(
            "physical4 FLYWHEEL experts require enc_in=12 and num_experts=4"
        )
    descriptor_profile = str(
        getattr(args, "flywheel_source_descriptor_profile", "flywheel")
    ).strip().lower()
    if descriptor_profile not in {
        "flywheel",
        "flywheel_source_v2_1",
        "flywheel_source_v2_1_full",
    }:
        raise ValueError(
            "Unsupported flywheel_source_descriptor_profile: "
            f"{descriptor_profile!r}"
        )
    recent_steps = int(getattr(args, "flywheel_source_recent_steps", 144))
    extrema_threshold = float(
        getattr(args, "flywheel_source_extrema_threshold", 1.0)
    )
    if recent_steps <= 0 or recent_steps > int(args.seq_len):
        raise ValueError(
            "flywheel_source_recent_steps must be in [1, seq_len], "
            f"got {recent_steps} for seq_len={args.seq_len}"
        )
    if extrema_threshold < 0.0:
        raise ValueError(
            "flywheel_source_extrema_threshold must be non-negative"
        )
    expected = {
        "seq_len": 576,
        "pred_len": 576,
        "enc_in": 12,
        "num_experts": 4,
    }
    mismatches = {
        name: (int(getattr(args, name)), value)
        for name, value in expected.items()
        if int(getattr(args, name)) != value
    }
    if mismatches:
        raise ValueError(f"FLYWHEEL protocol dimensions mismatch: {mismatches}")
    if int(getattr(args, "segment_zscore", 0)) != 0:
        raise ValueError("FLYWHEEL protocol requires --segment_zscore 0")
    if int(getattr(args, "stride_data", 576)) != 576:
        print(
            "[FLYWHEEL] --stride_data is ignored by the frozen NPZ window index; "
            "using 576-step windows."
        )


def freeze_generator_for_target(generator):
    generator.gate.freeze_encoder_for_target()
    for name, parameter in generator.named_parameters():
        if not name.startswith("gate.classifier."):
            parameter.requires_grad = False


def cpu_event_bundle(events, labels):
    return {
        "events": [event.clone_for_cpu() for event in events],
        "labels": [int(value) for value in labels],
    }


def write_no_feedback_trace(provider, loader, accelerator, args, trace_writer):
    """Record a target stream for methods that never update feedback state."""
    with torch.no_grad():
        for batch in loader:
            batch_x, _, _, sample_ids = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            probabilities = provider.predict_proba(
                None,
                batch_x,
                sample_ids=sample_ids,
            )
            predictions = probabilities.argmax(dim=1).detach().cpu().tolist()
            ids = sample_id_list(sample_ids, batch_x.shape[0])
            for sample_id, prediction in zip(ids, predictions):
                prediction = int(prediction)
                trace_writer.record(
                    sample_id=sample_id,
                    source_state=prediction,
                    q_base_top=prediction,
                    prediction_top=prediction,
                    pre_update_top=prediction,
                    post_update_top=prediction,
                    eta=0.0,
                    reliability=None,
                    sufficiency=None,
                    updated=False,
                )


def train_source_gate(generator, train_loader, validation_loader, accelerator, args):
    parameters = [
        parameter
        for parameter in generator.gate.source_trainable_parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(parameters, lr=float(args.source_gate_lr))
    best_f1 = -1.0
    best_state = None
    for epoch in range(int(args.source_epochs)):
        generator.gate.train()
        generator.gate.encoder.eval()
        loss_sum = 0.0
        steps = 0
        class_counts = np.zeros(int(args.num_experts), dtype=np.int64)
        for batch in train_loader:
            batch_x, _, labels, _ = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            labels = labels.to(accelerator.device, dtype=torch.long)
            class_counts += (
                torch.bincount(
                    labels.detach(),
                    minlength=int(args.num_experts),
                )
                .cpu()
                .numpy()
            )
            probabilities = gate_probabilities(generator, batch_x, training=True)
            loss = F.nll_loss(
                torch.log(probabilities.clamp_min(1e-8)),
                labels,
            )
            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            steps += 1

        validation = evaluate_gate(generator, validation_loader, accelerator, args.num_experts)
        accelerator.print(
            f"[Source Gate] epoch={epoch + 1}/{args.source_epochs} "
            f"loss={loss_sum / max(steps, 1):.6f} "
            f"class_counts={class_counts.tolist()} "
            f"validation_macro_f1={validation['macro_f1']:.6f}"
        )
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in generator.gate.state_dict().items()
            }
    if best_state is not None:
        generator.gate.load_state_dict(best_state)
    generator.gate.freeze_encoder_for_target()
    return best_f1


def train_source_experts(generator, train_loader, accelerator, args):
    parameters = [
        parameter
        for name, parameter in generator.named_parameters()
        if not name.startswith("gate.") and parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(parameters, lr=float(args.source_expert_lr))
    for epoch in range(int(args.source_epochs)):
        generator.train()
        generator.gate.eval()
        reconstruction_sum = 0.0
        specialization_sum = 0.0
        steps = 0
        class_counts = np.zeros(int(args.num_experts), dtype=np.int64)
        for batch in train_loader:
            batch_x, batch_y, labels, _ = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            batch_y = batch_y.to(torch.float32).to(accelerator.device)
            labels = labels.to(accelerator.device, dtype=torch.long)
            class_counts += (
                torch.bincount(
                    labels.detach(),
                    minlength=int(args.num_experts),
                )
                .cpu()
                .numpy()
            )
            reconstructions = generator.reconstruct_all_experts(batch_x)
            target = batch_y[:, -reconstructions.shape[2] :, :]
            errors = per_expert_reconstruction_error(
                reconstructions, target, args.model_comment
            )
            rows = torch.arange(errors.shape[0], device=errors.device)
            own_error = errors[rows, labels]
            rival_error = errors.masked_fill(
                F.one_hot(labels, num_classes=args.num_experts).to(torch.bool),
                float("inf"),
            ).min(dim=1).values
            reconstruction_loss = own_error.mean()
            specialization_loss = F.relu(
                float(args.specialization_margin) + own_error - rival_error
            ).mean()
            loss = reconstruction_loss + float(args.specialization_weight) * specialization_loss
            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            optimizer.step()
            reconstruction_sum += float(reconstruction_loss.detach().item())
            specialization_sum += float(specialization_loss.detach().item())
            steps += 1
        accelerator.print(
            f"[Source Experts] epoch={epoch + 1}/{args.source_epochs} "
            f"class_counts={class_counts.tolist()} "
            f"reconstruction={reconstruction_sum / max(steps, 1):.6f} "
            f"specialization={specialization_sum / max(steps, 1):.6f}"
        )
    for name, parameter in generator.named_parameters():
        if not name.startswith("gate.classifier."):
            parameter.requires_grad = False


def evaluate_source_experts(
    generator,
    loader,
    accelerator,
    num_classes,
    model_comment="vibration",
):
    labels = []
    predictions = []
    generator.eval()
    with torch.no_grad():
        for batch in loader:
            batch_x, batch_y, batch_labels, _ = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            batch_y = batch_y.to(torch.float32).to(accelerator.device)
            reconstructions = generator.reconstruct_all_experts(
                batch_x
            ).to(torch.float32)
            target = batch_y[:, -reconstructions.shape[2] :, :]
            errors = per_expert_reconstruction_error(
                reconstructions, target, model_comment
            )
            predictions.extend(
                int(value) for value in errors.argmin(dim=1).cpu().tolist()
            )
            labels.extend(
                int(value) for value in batch_labels.detach().cpu().tolist()
            )
    correct = sum(int(left == right) for left, right in zip(labels, predictions))
    confusion = [
        [
            sum(
                int(label == actual and prediction == predicted)
                for label, prediction in zip(labels, predictions)
            )
            for predicted in range(int(num_classes))
        ]
        for actual in range(int(num_classes))
    ]
    return {
        "accuracy": float(correct / max(len(labels), 1)),
        "macro_f1": macro_f1(labels, predictions, num_classes),
        "count": len(labels),
        "confusion": confusion,
    }


def expert_events(
    generator,
    provider,
    batch_x,
    batch_y,
    labels,
    sample_ids,
    accelerator,
    model_comment="vibration",
    source_supervised=False,
):
    with torch.no_grad():
        gate_probs = gate_probabilities(generator, batch_x, training=False)
        source_probs = provider.predict_proba(generator, batch_x)
        reconstructions = generator.reconstruct_all_experts(batch_x).to(torch.float32)
        target = batch_y[:, -reconstructions.shape[2] :, :]
        scores = per_expert_reconstruction_error(
            reconstructions, target, model_comment
        )
        events = build_dsteg_events(
            condition_input=batch_x,
            reconstruction_target=target,
            gate_probs=gate_probs,
            source_probs=source_probs,
            scores=scores,
            reconstructions=reconstructions,
            generator=generator,
            sample_ids=sample_id_list(sample_ids, batch_x.shape[0]),
            feature_profile=(
                "flywheel" if str(model_comment).upper() == "FLYWHEEL" else "vibration"
            ),
            model_comment=model_comment,
        )
    if source_supervised and labels is not None:
        values = labels.detach().cpu().tolist() if torch.is_tensor(labels) else labels
        for event, label in zip(events, values):
            event.metadata["source_true_label"] = int(label)
    return events


def collect_events(generator, provider, loader, accelerator, model_comment="vibration",
                   source_supervised=False):
    events = []
    labels = []
    if generator is not None:
        generator.eval()
    for batch in loader:
        batch_x, batch_y, batch_labels, sample_ids = unpack_batch(batch)
        batch_x = batch_x.to(torch.float32).to(accelerator.device)
        batch_y = batch_y.to(torch.float32).to(accelerator.device)
        events.extend(
            expert_events(
                generator,
                provider,
                batch_x,
                batch_y,
                batch_labels,
                sample_ids,
                accelerator,
                model_comment=model_comment,
                source_supervised=source_supervised,
            )
        )
        labels.extend(int(value) for value in batch_labels.detach().cpu().tolist())
    return events, labels


def memory_configuration(args):
    relation_mode = "learned"
    context_evolution = True
    cache_mode = "three"
    reflection = True
    link_top_l = int(args.link_top_l)
    if args.method == "flat_event_memory":
        relation_mode = "similarity_only"
        context_evolution = False
        link_top_l = 0
    elif args.method == "zero_candidate_context":
        relation_mode = "zero_candidate_context"
    elif args.method == "similarity_only_links":
        relation_mode = "similarity_only"
    elif args.method == "rule_only_links":
        relation_mode = "rule_only"
    elif args.method == "learned_links_no_evolution":
        relation_mode = "learned_no_evolution"
        context_evolution = False
    elif args.method == "entropy_cache_only":
        cache_mode = "entropy_only"
    elif args.method == "entropy_align_caches":
        cache_mode = "entropy_align"
    elif args.method == "three_caches_no_reflection":
        cache_mode = "three_no_reflection"
        reflection = False
    elif args.method == "mcp_direct":
        relation_mode = "similarity_only"
        context_evolution = False
        link_top_l = 0
    return {
        "relation_mode": relation_mode,
        "context_evolution": context_evolution,
        "cache_mode": cache_mode,
        "reflection": reflection,
        "link_top_l": link_top_l,
    }


def build_memory(args):
    config = memory_configuration(args)
    return DynamicNoteEvidenceMemory(
        num_states=int(args.num_experts),
        top_k=int(args.retrieval_top_k),
        link_top_l=config["link_top_l"],
        cache_capacity=int(args.cache_capacity),
        target_calibration_size=int(args.target_calibration_size),
        entropy_low_quantile=float(args.entropy_low_quantile),
        entropy_high_quantile=float(args.entropy_high_quantile),
        relation_threshold=float(args.relation_threshold),
        relation_hidden_dim=int(args.relation_hidden_dim),
        relation_dropout=float(args.relation_dropout),
        relation_mode=config["relation_mode"],
        context_evolution=config["context_evolution"],
        cache_mode=config["cache_mode"],
        reflection=config["reflection"],
        ablate_contradiction=args.method == "no_contradiction",
        ablate_confusion=args.method == "no_confusion",
        disable_reliability=args.method == "no_reliability",
        event_log_max=int(args.event_log_max),
        positive_cache_contamination_rate=float(
            args.positive_cache_contamination_rate
        ),
        contamination_window=int(args.contamination_window),
        contamination_seed=int(args.seed),
        memory_policy=getattr(args, "memory_policy", None) or "legacy",
        source_only_calibration=bool(getattr(args, "source_only_calibration", False)),
    )


def compute_corroboration_guard(generator, provider, target_loader, accelerator, args):
    """Corroboration share of the first target events. Uses no target labels.

    Random states and module modes are restored, so a run that does not fire
    continues exactly as it would without the check.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    modes = [(module, module.training) for module in generator.modules()]
    generator.eval()
    limit = int(args.target_calibration_size)
    seen = 0
    corroborated = 0
    first_sample_ids = []
    for batch in target_loader:
        batch_x, batch_y, _, sample_ids = unpack_batch(batch)
        batch_x = batch_x.to(torch.float32).to(accelerator.device)
        batch_y = batch_y.to(torch.float32).to(accelerator.device)
        events = expert_events(
            generator,
            provider,
            batch_x,
            batch_y,
            None,
            sample_ids,
            accelerator,
            model_comment=args.model_comment,
            source_supervised=False,
        )
        for event in events:
            if seen >= limit:
                break
            seen += 1
            first_sample_ids.append(int(event.sample_id))
            corroborated += int(int(event.hypothesis_top) == int(event.best_expert))
        if seen >= limit:
            break
    for module, mode in modes:
        module.training = mode
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    chance = 1.0 / float(args.num_experts)
    share = corroborated / max(seen, 1)
    threshold = chance - 1.645 * math.sqrt(chance * (1.0 - chance) / max(seen, 1))
    first_dataset_indices = [int(sid) % 10_000_000 for sid in first_sample_ids]
    first_500_index_sha256 = hashlib.sha256(
        ("\n".join(str(x) for x in first_dataset_indices) + "\n").encode("utf-8")
    ).hexdigest()
    return {
        "events": int(seen),
        "corroborated": int(corroborated),
        "share": float(share),
        "chance": float(chance),
        "threshold": float(threshold),
        "fired": bool(share < threshold),
        "first_sample_ids": first_sample_ids,
        "first_dataset_indices": first_dataset_indices,
        "first_500_index_sha256": first_500_index_sha256,
    }


def calibrate_target(
    memory,
    generator,
    provider,
    target_loader,
    accelerator,
    model_comment="vibration",
    static_evidence=None,
):
    if memory.target_calibration_frozen:
        return
    if memory.source_only_calibration:
        memory.freeze_target_calibration()
        accelerator.print("[Target Calibration] source transforms, zero target events")
        return
    if static_evidence is not None:
        for fixed in static_evidence.iter_batches(batch_size=1, device=accelerator.device):
            gate_probs = gate_probabilities_from_features(
                generator,
                fixed["gate_features"],
                training=False,
            )
            events = build_dsteg_events_from_fixed(
                condition_features=fixed["condition_features"],
                residual_features=fixed["residual_features"],
                gate_probs=gate_probs,
                source_probs=fixed["source_probs"],
                scores=fixed["scores"],
                sample_ids=[int(value) for value in fixed["sample_ids"].tolist()],
            )
            memory.observe_target_calibration(
                [event.clone_for_cpu() for event in events]
            )
            if memory.calibration_count >= memory.target_calibration_size:
                break
        memory.freeze_target_calibration()
        accelerator.print(
            f"[Target Calibration] events={memory.calibration_count} "
            f"target={memory.target_calibration_size} frozen=1 static_evidence=1"
        )
        return
    for batch in target_loader:
        batch_x, batch_y, _, sample_ids = unpack_batch(batch)
        batch_x = batch_x.to(torch.float32).to(accelerator.device)
        batch_y = batch_y.to(torch.float32).to(accelerator.device)
        events = expert_events(
            generator,
            provider,
            batch_x,
            batch_y,
            None,
            sample_ids,
            accelerator,
            model_comment=model_comment,
            source_supervised=False,
        )
        memory.observe_target_calibration(
            [event.clone_for_cpu() for event in events]
        )
        if memory.calibration_count >= memory.target_calibration_size:
            break
    memory.freeze_target_calibration()
    accelerator.print(
        f"[Target Calibration] events={memory.calibration_count} "
        f"target={memory.target_calibration_size} frozen=1"
    )


def source_gate_prototypes(generator, source_loader, accelerator, num_states):
    feature_sums = None
    counts = torch.zeros(
        int(num_states),
        device=accelerator.device,
        dtype=torch.float32,
    )
    generator.eval()
    with torch.no_grad():
        for batch in source_loader:
            batch_x, _, labels, _ = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            labels = labels.to(accelerator.device, dtype=torch.long)
            features = F.normalize(generator.gate.encode_features(batch_x), dim=1)
            if feature_sums is None:
                feature_sums = torch.zeros(
                    int(num_states),
                    features.shape[1],
                    device=features.device,
                )
            feature_sums.index_add_(0, labels, features)
            counts.index_add_(
                0,
                labels,
                torch.ones_like(labels, dtype=torch.float32),
            )
    if feature_sums is None:
        raise RuntimeError("Cannot initialize ACP prototypes from an empty source loader")
    return F.normalize(feature_sums / counts[:, None].clamp_min(1.0), dim=1)


def calibrate_acp(
    generator,
    target_loader,
    prototypes,
    accelerator,
    args,
    static_evidence=None,
):
    observed = 0
    momentum = float(args.acp_prototype_momentum)
    generator.eval()
    with torch.no_grad():
        if static_evidence is not None:
            batches = static_evidence.iter_batches(
                batch_size=1,
                device=accelerator.device,
            )
            for fixed in batches:
                features = F.normalize(fixed["gate_features"], dim=1)
                gate_probs = gate_probabilities_from_features(
                    generator,
                    fixed["gate_features"],
                    training=False,
                )
                prototype_probs = torch.softmax(features @ prototypes.T / float(args.acp_temperature), dim=1)
                proto_confidence, proto_labels = prototype_probs.max(dim=1)
                gate_confidence, gate_labels = gate_probs.max(dim=1)
                selected = (
                    (proto_labels == gate_labels)
                    & (
                        torch.minimum(proto_confidence, gate_confidence)
                        >= float(args.acp_confidence_threshold)
                    )
                )
                for idx in torch.nonzero(selected, as_tuple=False).flatten():
                    state = int(proto_labels[idx].item())
                    prototypes[state] = F.normalize(
                        momentum * prototypes[state]
                        + (1.0 - momentum) * features[idx],
                        dim=0,
                    )
                observed += int(features.shape[0])
                if observed >= int(args.target_calibration_size):
                    break
            return prototypes, min(observed, int(args.target_calibration_size))
        for batch in target_loader:
            batch_x, _, _, _ = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            features = F.normalize(generator.gate.encode_features(batch_x), dim=1)
            gate_probs = gate_probabilities(generator, batch_x, training=False)
            prototype_probs = torch.softmax(features @ prototypes.T / float(args.acp_temperature), dim=1)
            proto_confidence, proto_labels = prototype_probs.max(dim=1)
            gate_confidence, gate_labels = gate_probs.max(dim=1)
            selected = (
                (proto_labels == gate_labels)
                & (
                    torch.minimum(proto_confidence, gate_confidence)
                    >= float(args.acp_confidence_threshold)
                )
            )
            for idx in torch.nonzero(selected, as_tuple=False).flatten():
                state = int(proto_labels[idx].item())
                prototypes[state] = F.normalize(
                    momentum * prototypes[state]
                    + (1.0 - momentum) * features[idx],
                    dim=0,
                )
            observed += int(batch_x.shape[0])
            if observed >= int(args.target_calibration_size):
                break
    return prototypes, min(observed, int(args.target_calibration_size))


def adapt_acp(
    generator,
    provider,
    target_loader,
    prototypes,
    accelerator,
    args,
    trace_writer=None,
    static_evidence=None,
):
    optimizer = torch.optim.Adam(
        generator.gate.target_trainable_parameters(),
        lr=float(args.target_gate_lr),
    )
    momentum = float(args.acp_prototype_momentum)
    threshold = float(args.acp_confidence_threshold)
    feedback_mass = 0.0
    event_count = 0
    selected_count = 0
    generator.eval()
    generator.gate.classifier.train()
    generator.gate.encoder.eval()

    batches = (
        static_evidence.iter_batches(batch_size=1, device=accelerator.device)
        if static_evidence is not None
        else target_loader
    )
    for batch in batches:
        if static_evidence is not None:
            fixed = batch
            sample_ids = fixed["sample_ids"]
            batch_size = int(fixed["gate_features"].shape[0])
        else:
            _, _, _, sample_ids = unpack_batch(batch)
            batch_size = len(sample_id_list(sample_ids, 1))
        with torch.no_grad():
            if static_evidence is not None:
                raw_features = fixed["gate_features"]
                features = F.normalize(raw_features, dim=1)
                source_probs = fixed["source_probs"]
            else:
                batch_x, _, _, _ = unpack_batch(batch)
                batch_x = batch_x.to(torch.float32).to(accelerator.device)
                raw_features = generator.gate.encode_features(batch_x)
                features = F.normalize(raw_features, dim=1)
                source_probs = provider.predict_proba(generator, batch_x)
            prototype_probs = torch.softmax(features @ prototypes.T / float(args.acp_temperature), dim=1)
            confidence, pseudo_labels = prototype_probs.max(dim=1)
        gate_probs = gate_probabilities_from_features(
            generator,
            raw_features,
            training=True,
        )
        gate_labels = gate_probs.argmax(dim=1)
        selected = (gate_labels == pseudo_labels) & (confidence >= threshold)
        event_count += int(batch_size)
        if bool(selected.any()):
            eta = confidence[selected]
            loss = -(
                eta
                * torch.log(
                    gate_probs[selected, pseudo_labels[selected]].clamp_min(1e-8)
                )
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            optimizer.step()

            feedback_mass += float(eta.sum().item())
            selected_count += int(selected.sum().item())
            with torch.no_grad():
                for idx in torch.nonzero(selected, as_tuple=False).flatten():
                    state = int(pseudo_labels[idx].item())
                    prototypes[state] = F.normalize(
                        momentum * prototypes[state]
                        + (1.0 - momentum) * features[idx],
                        dim=0,
                    )

        with torch.no_grad():
            post_predictions = gate_probabilities_from_features(
                generator,
                raw_features,
                training=False,
            ).argmax(dim=1)
            if trace_writer is not None:
                ids = sample_id_list(sample_ids, batch_size)
                source_states = source_probs.argmax(dim=1).detach().cpu().tolist()
                for index, sample_id in enumerate(ids):
                    is_updated = bool(selected[index].item())
                    trace_writer.record(
                        sample_id=sample_id,
                        source_state=int(source_states[index]),
                        q_base_top=int(pseudo_labels[index].item()),
                        prediction_top=int(post_predictions[index].item()),
                        pre_update_top=int(gate_labels[index].item()),
                        post_update_top=int(post_predictions[index].item()),
                        eta=float(confidence[index].item()) if is_updated else 0.0,
                        reliability=float(confidence[index].item()),
                        sufficiency=float(confidence[index].item()),
                        updated=is_updated,
                    )
    return {
        "events": int(event_count),
        "policy_counts": {
            "prototype_update": int(selected_count),
            "suppressed": int(event_count - selected_count),
        },
        "feedback_mass": float(feedback_mass),
        "weighted_wrong_feedback_rate": None,
        "effective_feedback_accuracy": None,
    }


def state_normalize(values, eps=1e-6):
    values = values.to(torch.float32)
    return (values - values.mean()) / values.std(unbiased=False).clamp_min(float(eps))


def direct_prediction(gate_probs, query_result, method):
    positive = query_result["positive_state_evidence"].to(gate_probs.device)
    negative = query_result["negative_state_evidence"].to(gate_probs.device)
    prototype = query_result["prototype_state_similarity"].to(gate_probs.device)
    logits = state_normalize(torch.log(gate_probs.clamp_min(1e-8)))
    if method == "mcp_direct":
        logits = (
            logits
            + state_normalize(positive)
            + state_normalize(prototype)
            - state_normalize(negative)
        )
    else:
        logits = logits + state_normalize(positive) - state_normalize(negative)
    return torch.softmax(logits, dim=0)


def adapt_target(
    memory,
    generator,
    provider,
    target_loader,
    accelerator,
    args,
    trace_writer=None,
    static_evidence=None,
):
    if args.method == "gmm_hs":
        return {
            "events": 0,
            "policy_counts": {},
            "feedback_mass": 0.0,
            "weighted_wrong_feedback_rate": None,
            "effective_feedback_accuracy": None,
        }
    update_gate = args.method not in {
        "gmm_hs",
        "mcp_direct",
        "link_aware_direct_output",
    }
    gate_optimizer = None
    target_parameters = []
    initial_head_params = []
    if update_gate:
        target_parameters = list(generator.gate.target_trainable_parameters())
        initial_head_params = _clone_params(target_parameters)
        if args.target_optimizer == "sgd":
            gate_optimizer = torch.optim.SGD(
                target_parameters,
                lr=float(args.target_gate_lr),
            )
        else:
            gate_optimizer = torch.optim.Adam(
                target_parameters,
                lr=float(args.target_gate_lr),
            )
    policy_counts = Counter()
    eta_sum = 0.0
    event_count = 0
    accepted_events = 0
    update_steps = 0
    param_delta_norms = []
    effective_lr_sum = 0.0
    stream_order_ids = []
    latency_values = []
    state_balanced = bool(int(args.state_balanced_feedback))
    state_mass = {}
    total_mass = 0.0
    measure_latency = bool(int(args.measure_latency))
    base_lr = float(args.target_gate_lr)
    head_anchor_lambda = float(getattr(args, "head_anchor_lambda", 0.0) or 0.0)
    head_anchor_radius = float(getattr(args, "head_anchor_radius", 0.0) or 0.0)
    save_replay_bundle = bool(int(getattr(args, "save_replay_bundle", 0) or 0))
    replay_records = (
        {
            "gate_features": [],
            "p_source": [],
            "q_exp": [],
            "instant_support": [],
            "reliability": [],
            "sufficiency": [],
            "hypothesis_top": [],
            "best_expert": [],
            "sample_ids": [],
        }
        if save_replay_bundle
        else None
    )

    if generator is not None:
        generator.eval()
    generator.gate.classifier.train(mode=update_gate)
    generator.gate.encoder.eval()
    batches = (
        static_evidence.iter_batches(batch_size=1, device=accelerator.device)
        if static_evidence is not None
        else target_loader
    )
    for batch in batches:
        event_log_start = len(memory.event_log) if memory is not None else 0
        if measure_latency:
            synchronize_device(accelerator.device)
            event_start = time.perf_counter()
        if static_evidence is not None:
            fixed = batch
            gate_features = fixed["gate_features"]
            sample_ids = fixed["sample_ids"]
            current_batch_size = int(gate_features.shape[0])
            batch_x = None
            gate_probs = gate_probabilities_from_features(
                generator,
                gate_features,
                training=update_gate,
            )
            with torch.no_grad():
                events = build_dsteg_events_from_fixed(
                    condition_features=fixed["condition_features"],
                    residual_features=fixed["residual_features"],
                    gate_probs=gate_probs.detach(),
                    source_probs=fixed["source_probs"],
                    scores=fixed["scores"],
                    sample_ids=[int(value) for value in sample_ids.tolist()],
                )
        else:
            batch_x, batch_y, _, sample_ids = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            batch_y = batch_y.to(torch.float32).to(accelerator.device)
            current_batch_size = int(batch_x.shape[0])
            if save_replay_bundle:
                with torch.no_grad():
                    gate_features = generator.gate.encode_features(batch_x)
                gate_probs = gate_probabilities_from_features(
                    generator,
                    gate_features,
                    training=update_gate,
                )
            else:
                gate_features = None
                gate_probs = gate_probabilities(
                    generator,
                    batch_x,
                    training=update_gate,
                )
            with torch.no_grad():
                source_probs = provider.predict_proba(generator, batch_x)
                reconstructions = generator.reconstruct_all_experts(batch_x).to(torch.float32)
                target = batch_y[:, -reconstructions.shape[2] :, :]
                scores = per_expert_reconstruction_error(
                    reconstructions, target, args.model_comment
                )
                events = build_dsteg_events(
                    condition_input=batch_x,
                    reconstruction_target=target,
                    gate_probs=gate_probs.detach(),
                    source_probs=source_probs,
                    scores=scores,
                    reconstructions=reconstructions,
                    generator=generator,
                    sample_ids=sample_id_list(sample_ids, batch_x.shape[0]),
                    feature_profile=(
                        "flywheel" if str(args.model_comment).upper() == "FLYWHEEL" else "vibration"
                    ),
                    model_comment=args.model_comment,
                )

        losses = []
        step_lr_scales = []
        pending = []
        trace_items = []
        for idx, event in enumerate(events):
            event.metadata["refine_domain"] = "target"
            stream_order_ids.append(int(event.sample_id))
            if args.method in NO_MEMORY_METHODS:
                query_result = None
                reliability = 1.0
                sufficiency = 1.0
            else:
                query_result = memory.query_event(event.clone_for_cpu())
                reliability = float(query_result["final_reliability"])
                sufficiency = float(query_result["final_confidence"])
                if args.method == "no_reliability":
                    reliability = 1.0
                    sufficiency = 1.0

            source_vector = event.p_source.to(accelerator.device, dtype=torch.float32)
            robust_errors = event.e_robust.to(accelerator.device, dtype=torch.float32)
            explanation = torch.softmax(-robust_errors, dim=0)
            hypothesis = int(event.hypothesis_top)
            source_prob_top = float(source_vector[hypothesis].item())
            psi = math.exp(-max(float(robust_errors[hypothesis].item()), 0.0))
            instant_support = (
                source_prob_top
                * float(event.relative_gap)
                * psi
                if hypothesis == int(event.best_expert)
                else 0.0
            )
            policy_out = compute_feedback_policy(
                method=args.method,
                instant_support=instant_support,
                source_prob_top=source_prob_top,
                reliability=reliability,
                sufficiency=sufficiency,
                anchor_mode=str(getattr(args, "anchor_mode", "default")),
                reliability_step_scaling=bool(int(getattr(args, "reliability_step_scaling", 0))),
                feedback_weight_scale=float(getattr(args, "feedback_weight_scale", 1.0)),
            )
            anchor = policy_out["anchor"]
            loss_weight = policy_out["loss_weight"]
            lr_scale = policy_out["lr_scale"]
            eta = policy_out["nominal_eta"]
            raw_eta = eta
            q_base = (
                (1.0 - anchor) * explanation
                + anchor * source_vector
            )
            q_base = q_base / q_base.sum().clamp_min(1e-8)

            if args.method in {"mcp_direct", "link_aware_direct_output"}:
                prediction_distribution = direct_prediction(
                    gate_probs[idx].detach(),
                    query_result,
                    args.method,
                )
                policy = "direct_output"
                eta = 0.0
                loss_weight = 0.0
                lr_scale = 0.0
            else:
                prediction_distribution = q_base
                if eta >= 0.20:
                    policy = "strong"
                elif eta > 0.0:
                    policy = "weakened"
                else:
                    policy = "suppressed"
            policy_counts[policy] += 1

            if state_balanced and eta > 0.0:
                # Share the accumulated weight equally among the states fed so far.
                state_mass[hypothesis] = state_mass.get(hypothesis, 0.0) + eta
                total_mass += eta
                factor = total_mass / (len(state_mass) * state_mass[hypothesis])
                eta = min(eta * factor, 1.0)
                loss_weight = min(loss_weight * factor, 1.0)

            will_update = bool(update_gate and loss_weight > 0.0 and lr_scale > 0.0)
            if will_update:
                accepted_events += 1
                losses.append(
                    -loss_weight
                    * (
                        q_base.detach()
                        * torch.log(gate_probs[idx].clamp_min(1e-8))
                    ).sum()
                )
                step_lr_scales.append(lr_scale)
            predicted = int(torch.argmax(prediction_distribution).item())
            pre_update_top = int(torch.argmax(gate_probs[idx].detach()).item())
            eta_sum += eta
            event_count += 1
            eff_lr = base_lr * lr_scale if will_update else 0.0
            event.metadata.update(
                {
                    "feedback_eta": float(eta),
                    "feedback_anchor": float(anchor),
                    "q_base_top": int(torch.argmax(q_base).item()),
                    "prediction_top": predicted,
                    "pre_update_top": pre_update_top,
                    "updated": will_update,
                }
            )
            trace_items.append(
                {
                    "event": event,
                    "sample_id": event.sample_id,
                    "source_state": int(event.hypothesis_top),
                    "best_expert": int(event.best_expert),
                    "q_base_top": int(torch.argmax(q_base).item()),
                    "prediction_top": predicted,
                    "pre_update_top": pre_update_top,
                    "eta": float(eta),
                    "raw_eta": float(raw_eta),
                    "instant_support": float(instant_support),
                    "anchor": float(anchor),
                    "source_prob_top": float(source_prob_top),
                    "effective_lr": float(eff_lr),
                    "reliability": float(reliability),
                    "sufficiency": float(sufficiency),
                    "updated": will_update,
                }
            )
            if replay_records is not None and gate_features is not None:
                replay_records["gate_features"].append(gate_features[idx].detach().cpu().to(torch.float32))
                replay_records["p_source"].append(source_vector.detach().cpu().to(torch.float32))
                replay_records["q_exp"].append(explanation.detach().cpu().to(torch.float32))
                replay_records["instant_support"].append(float(instant_support))
                replay_records["reliability"].append(float(reliability))
                replay_records["sufficiency"].append(float(sufficiency))
                replay_records["hypothesis_top"].append(int(hypothesis))
                replay_records["best_expert"].append(int(event.best_expert))
                replay_records["sample_ids"].append(int(event.sample_id))
            if query_result is not None:
                pending.append((event, query_result))

        step_delta_norm = 0.0
        if losses:
            loss = torch.stack(losses).mean()
            if head_anchor_lambda > 0.0 and initial_head_params:
                anchor_pen = sum(
                    torch.sum((param - ref.to(param.device)) ** 2)
                    for param, ref in zip(target_parameters, initial_head_params)
                )
                loss = loss + 0.5 * head_anchor_lambda * anchor_pen
            prev_params = _clone_params(target_parameters)
            mean_lr_scale = sum(step_lr_scales) / max(len(step_lr_scales), 1)
            applied_lr = base_lr * mean_lr_scale
            for group in gate_optimizer.param_groups:
                group["lr"] = applied_lr
            gate_optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            gate_optimizer.step()
            for group in gate_optimizer.param_groups:
                group["lr"] = base_lr
            if head_anchor_radius > 0.0 and initial_head_params:
                _project_params_ball(
                    target_parameters,
                    [ref.to(p.device) for p, ref in zip(target_parameters, initial_head_params)],
                    head_anchor_radius,
                )
            step_delta_norm = _params_l2_diff(target_parameters, prev_params)
            param_delta_norms.append(step_delta_norm)
            effective_lr_sum += applied_lr
            update_steps += 1
        with torch.no_grad():
            if static_evidence is not None or (save_replay_bundle and gate_features is not None):
                post_update_top = gate_probabilities_from_features(
                    generator,
                    gate_features,
                    training=False,
                ).argmax(dim=1)
            else:
                post_update_top = gate_probabilities(
                    generator,
                    batch_x,
                    training=False,
                ).argmax(dim=1)
        for item_index, item in enumerate(trace_items):
            post_top = int(post_update_top[item_index].item())
            item["post_update_top"] = post_top
            item["event"].metadata["post_update_top"] = post_top
            if trace_writer is not None:
                trace_writer.record(
                    sample_id=item["sample_id"],
                    source_state=item["source_state"],
                    best_expert=item["best_expert"],
                    q_base_top=item["q_base_top"],
                    prediction_top=item["prediction_top"],
                    pre_update_top=item["pre_update_top"],
                    post_update_top=post_top,
                    eta=item["eta"],
                    raw_eta=item["raw_eta"],
                    instant_support=item["instant_support"],
                    anchor=item["anchor"],
                    source_prob_top=item["source_prob_top"],
                    effective_lr=item["effective_lr"],
                    param_delta_norm=(step_delta_norm if item["updated"] else 0.0),
                    reliability=item["reliability"],
                    sufficiency=item["sufficiency"],
                    updated=item["updated"],
                )
        for event, query_result in pending:
            memory.commit_event(event.clone_for_cpu(), query_result)
        if measure_latency:
            synchronize_device(accelerator.device)
            elapsed_ms = (
                (time.perf_counter() - event_start)
                * 1000.0
                / max(current_batch_size, 1)
            )
            latency_values.extend(
                [elapsed_ms] * current_batch_size
            )
            if memory is not None:
                for entry in memory.event_log[event_log_start:]:
                    entry["end_to_end_latency_ms"] = float(elapsed_ms)

    net_param_displacement = (
        _params_l2_diff(target_parameters, initial_head_params)
        if update_gate and initial_head_params
        else 0.0
    )
    stream_order_payload = ("\n".join(str(x) for x in stream_order_ids) + "\n").encode("utf-8")
    stream_order_sha256 = hashlib.sha256(stream_order_payload).hexdigest()
    stream_index_ids = [int(x) % 10_000_000 for x in stream_order_ids]
    stream_index_order_sha256 = hashlib.sha256(
        ("\n".join(str(x) for x in stream_index_ids) + "\n").encode("utf-8")
    ).hexdigest()
    result_dict = {
        "events": int(event_count),
        "accepted_events": int(accepted_events),
        "update_steps": int(update_steps),
        "policy_counts": dict(policy_counts),
        "feedback_mass": float(eta_sum),
        "effective_lr_sum": float(effective_lr_sum),
        "param_delta_norm_sum": float(sum(param_delta_norms)),
        "param_delta_norm_mean": (
            float(sum(param_delta_norms) / len(param_delta_norms))
            if param_delta_norms
            else 0.0
        ),
        "param_delta_norm_max": float(max(param_delta_norms)) if param_delta_norms else 0.0,
        "net_param_displacement": float(net_param_displacement),
        "stream_order_sha256": stream_order_sha256,
        "stream_index_order_sha256": stream_index_order_sha256,
        "weighted_wrong_feedback_rate": None,
        "effective_feedback_accuracy": None,
        "latency_ms_after_100_warmup": (
            float(
                sum(latency_values[100:])
                / max(len(latency_values[100:]), 1)
            )
            if len(latency_values) > 100
            else None
        ),
    }
    if replay_records is not None and replay_records["gate_features"]:
        result_dict["_replay_bundle"] = {
            "gate_features": torch.stack(replay_records["gate_features"], dim=0),
            "p_source": torch.stack(replay_records["p_source"], dim=0),
            "q_exp": torch.stack(replay_records["q_exp"], dim=0),
            "instant_support": torch.tensor(replay_records["instant_support"], dtype=torch.float32),
            "reliability": torch.tensor(replay_records["reliability"], dtype=torch.float32),
            "sufficiency": torch.tensor(replay_records["sufficiency"], dtype=torch.float32),
            "hypothesis_top": torch.tensor(replay_records["hypothesis_top"], dtype=torch.int64),
            "best_expert": torch.tensor(replay_records["best_expert"], dtype=torch.int64),
            "sample_ids": list(replay_records["sample_ids"]),
            "stream_order_sha256": stream_order_sha256,
            "stream_index_order_sha256": stream_index_order_sha256,
        }
    return result_dict


def adapt_shared_resnet(shared, memory, generator, provider, target_loader, accelerator, args, trace_writer):
    """Query and commit M1 in stream order, then fit the paired CPU readouts."""
    from colab.target_orders import extract_dataset_indices_from_sample_ids, sha256_lines
    from utils.shared_resnet_head import fit_head, graph_balanced_target, require_aligned

    features, resnet_ids, _ = shared.features("train")
    feedback = []
    sample_ids = []
    generator.eval()
    for batch in target_loader:
        batch_x, batch_y, _, ids = unpack_batch(batch)
        events = expert_events(
            generator, provider, batch_x.to(accelerator.device, dtype=torch.float32),
            batch_y.to(accelerator.device, dtype=torch.float32), None, ids, accelerator,
            model_comment=args.model_comment,
        )
        if len(events) != 1:
            raise RuntimeError("The shared ResNet protocol requires one MOMENT event per batch")
        event = events[0]
        index = len(sample_ids)
        if index >= len(resnet_ids) or event.sample_id % 10_000_000 != resnet_ids[index] % 10_000_000:
            raise RuntimeError(f"SDALR and MOMENT window order mismatch at training event {index}")
        sample_ids.append(int(event.sample_id))
        hypothesis = int(event.hypothesis_top)
        best = int(event.best_expert)
        top = float(event.p_source[hypothesis])
        support = top * float(event.relative_gap) * math.exp(-max(float(event.e_robust[hypothesis]), 0.0)) if hypothesis == best else 0.0
        expert = torch.softmax(-event.e_robust, dim=0).detach().cpu().float()
        note_event = event.clone_for_cpu()
        source = note_event.p_source.float()
        reliability = sufficiency = 1.0
        ratio = torch.ones_like(source)
        verified = False
        if memory is not None:
            note_event.p_gate = torch.full_like(source, 1 / args.num_experts)
            result = memory.query_event(note_event)
            reliability = result["final_reliability"]
            sufficiency = result["final_confidence"]
            ratio = result["positive_ratio"]
            verified = result["positive_admission"]
            memory.commit_event(note_event, result)
        anchor = torch.tensor(reliability, dtype=torch.float32) * torch.tensor(sufficiency, dtype=torch.float32)
        teacher = (
            graph_balanced_target(source, expert, anchor, ratio)
            if memory is not None else source / source.sum().clamp_min(1e-8)
        )
        feedback.append({
            "sample_id": int(event.sample_id), "source_state": hypothesis, "best_expert": best,
            "instant_support": torch.tensor(support, dtype=torch.float32), "source_prob_top": top,
            "reliability": reliability, "sufficiency": sufficiency, "anchor": anchor,
            "teacher": teacher, "positive_ratio": ratio, "positive_admission": verified,
            "p_source": source, "q_exp": expert,
        })
    require_aligned(resnet_ids, sample_ids, "train")
    graph = memory is not None
    primary, adaptation = fit_head(
        shared.state, features, feedback, graph=graph, marginal=graph, trace_writer=trace_writer,
    )
    heads = {"primary": primary}
    if not graph:
        heads["matched_pf_plus"] = fit_head(shared.state, features, feedback, graph=False, marginal=True)
    adaptation["stream_order_sha256"] = sha256_lines(sample_ids)
    adaptation["stream_index_order_sha256"] = sha256_lines(extract_dataset_indices_from_sample_ids(sample_ids))
    if args.save_replay_bundle:
        adaptation["_replay_bundle"] = {
            "gate_features": features,
            "sample_ids": sample_ids,
            "stream_order_sha256": adaptation["stream_order_sha256"],
            "stream_index_order_sha256": adaptation["stream_index_order_sha256"],
            **{key: torch.stack([row[key] for row in feedback]) for key in (
                "p_source", "q_exp", "instant_support", "positive_ratio",
            )},
            **{key: torch.tensor([row[key] for row in feedback]) for key in (
                "reliability", "sufficiency", "best_expert", "positive_admission",
            )},
            "hypothesis_top": torch.tensor([row["source_state"] for row in feedback]),
        }
    return adaptation, heads


def _classification_summary(labels, predictions, num_classes):
    correct = sum(int(left == right) for left, right in zip(labels, predictions))
    confusion = np.zeros((int(num_classes), int(num_classes)), dtype=np.int64)
    for true_label, prediction in zip(labels, predictions):
        if 0 <= int(true_label) < int(num_classes) and 0 <= int(prediction) < int(num_classes):
            confusion[int(true_label), int(prediction)] += 1
    support = confusion.sum(axis=1)
    per_class_recall = np.divide(
        np.diag(confusion),
        support,
        out=np.zeros(int(num_classes), dtype=np.float64),
        where=support > 0,
    )
    return {
        "accuracy": float(correct / max(len(labels), 1)),
        "macro_f1": macro_f1(labels, predictions, num_classes),
        "count": len(labels),
        "predictions": predictions,
        "labels": labels,
        "confusion": confusion.tolist(),
        "per_class_support": support.tolist(),
        "per_class_recall": per_class_recall.tolist(),
    }


def compute_feedback_policy(
    *,
    method,
    instant_support,
    source_prob_top,
    reliability,
    sufficiency,
    anchor_mode="default",
    reliability_step_scaling=False,
    feedback_weight_scale=1.0,
):
    """Compute (anchor, loss_weight, lr_scale, nominal_eta) for a target event.

    Pure function shared by run_dsteg.py and replay_head.py so that formula
    gates and policy variants are verified against a single source of truth.
    """
    s = float(instant_support)
    p_top = float(source_prob_top)
    r = float(reliability)
    rho = float(sufficiency)
    a_prod = r * rho
    step_scale = bool(reliability_step_scaling) or (method == "dsteg_o1_step_scale")

    if method in {"conf_only", "conf_shared_guard"}:
        anchor = 1.0
        loss_weight = min(max(p_top, 0.0), 1.0)
        lr_scale = 1.0
        nominal_eta = loss_weight
    elif method in {"protected_feedback", "pf_with_memory"}:
        anchor = 1.0
        loss_weight = min(max(s, 0.0), 1.0)
        lr_scale = 1.0
        nominal_eta = loss_weight
    elif method == "history_weight":
        anchor = 1.0
        loss_weight = min(max(s * a_prod, 0.0), 1.0)
        lr_scale = 1.0
        nominal_eta = loss_weight
    elif method == "history_anchor":
        anchor = a_prod
        loss_weight = min(max(s, 0.0), 1.0)
        lr_scale = 1.0
        nominal_eta = loss_weight
    elif method == "weight_r":
        anchor = a_prod
        loss_weight = min(max(s * r, 0.0), 1.0)
        lr_scale = 1.0
        nominal_eta = loss_weight
    elif method == "weight_rho":
        anchor = a_prod
        loss_weight = min(max(s * rho, 0.0), 1.0)
        lr_scale = 1.0
        nominal_eta = loss_weight
    elif method == "dsteg_o2_distinguished_anchor":
        anchor = 1.0 - rho * (1.0 - r)
        loss_weight = min(max(s * a_prod, 0.0), 1.0)
        lr_scale = 1.0
        nominal_eta = loss_weight
    else:
        # Full DSTEG and memory/graph ablations (including dsteg_o1_step_scale)
        anchor = a_prod
        if step_scale:
            loss_weight = min(max(s, 0.0), 1.0)
            lr_scale = min(max(a_prod, 0.0), 1.0)
            nominal_eta = min(max(s * a_prod, 0.0), 1.0)
        else:
            loss_weight = min(max(s * a_prod, 0.0), 1.0)
            lr_scale = 1.0
            nominal_eta = loss_weight

    if anchor_mode == "source_only":
        anchor = 1.0
    elif anchor_mode == "product":
        anchor = a_prod
    elif anchor_mode == "distinguished":
        anchor = 1.0 - rho * (1.0 - r)

    anchor = min(max(float(anchor), 0.0), 1.0)

    if step_scale and method not in {"conf_only", "conf_shared_guard"}:
        # Ensure step-scaling on PF (A=1) reduces to PF, and on DSTEG scales lr by A.
        if method in {"protected_feedback", "pf_with_memory"}:
            lr_scale = 1.0
            loss_weight = min(max(s, 0.0), 1.0)
            nominal_eta = loss_weight
        else:
            loss_weight = min(max(s, 0.0), 1.0)
            lr_scale = min(max(a_prod, 0.0), 1.0)
            nominal_eta = min(max(s * a_prod, 0.0), 1.0)

    scale = float(feedback_weight_scale)
    if scale != 1.0:
        loss_weight = max(loss_weight * scale, 0.0)
        nominal_eta = max(nominal_eta * scale, 0.0)

    return {
        "anchor": float(anchor),
        "loss_weight": float(loss_weight),
        "lr_scale": float(lr_scale),
        "nominal_eta": float(nominal_eta),
    }


def _clone_params(parameters):
    return [param.detach().clone() for param in parameters]


def _params_l2_diff(params_a, params_b):
    sq_sum = 0.0
    for a, b in zip(params_a, params_b):
        diff = (a.detach() - b.detach()).to(torch.float32)
        sq_sum += float(torch.sum(diff * diff).item())
    return math.sqrt(max(sq_sum, 0.0))


def _project_params_ball(parameters, reference_params, radius):
    radius = float(radius)
    if radius <= 0.0:
        return
    dist = _params_l2_diff(parameters, reference_params)
    if dist <= radius or dist <= 1e-12:
        return
    scale = radius / dist
    with torch.no_grad():
        for param, ref in zip(parameters, reference_params):
            param.copy_(ref + (param - ref) * scale)


def evaluate_gate(generator, loader, accelerator, num_classes):
    predictions = []
    labels = []
    generator.eval()
    with torch.no_grad():
        for batch in loader:
            batch_x, _, batch_labels, _ = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            probabilities = gate_probabilities(generator, batch_x, training=False)
            predictions.extend(
                int(value) for value in probabilities.argmax(dim=1).cpu().tolist()
            )
            labels.extend(int(value) for value in batch_labels.cpu().tolist())
    return _classification_summary(labels, predictions, num_classes)


def evaluate_source_hypothesis(provider, loader, accelerator, num_classes):
    predictions = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            batch_x, _, batch_labels, sample_ids = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            probabilities = provider.predict_proba(
                None,
                batch_x,
                sample_ids=sample_ids,
            )
            predictions.extend(
                int(value)
                for value in probabilities.argmax(dim=1).cpu().tolist()
            )
            labels.extend(
                int(value) for value in batch_labels.detach().cpu().tolist()
            )
    correct = sum(int(left == right) for left, right in zip(labels, predictions))
    confusion = np.zeros((int(num_classes), int(num_classes)), dtype=np.int64)
    for true_label, prediction in zip(labels, predictions):
        if 0 <= int(true_label) < int(num_classes) and 0 <= int(prediction) < int(num_classes):
            confusion[int(true_label), int(prediction)] += 1
    support = confusion.sum(axis=1)
    per_class_recall = np.divide(
        np.diag(confusion),
        support,
        out=np.zeros(int(num_classes), dtype=np.float64),
        where=support > 0,
    )
    return {
        "accuracy": float(correct / max(len(labels), 1)),
        "macro_f1": macro_f1(labels, predictions, num_classes),
        "count": len(labels),
        "predictions": predictions,
        "labels": labels,
        "confusion": confusion.tolist(),
        "per_class_support": support.tolist(),
        "per_class_recall": per_class_recall.tolist(),
        "zero_recall_states": [
            int(state_id)
            for state_id, recall in enumerate(per_class_recall)
            if float(recall) <= 0.0
        ],
    }


def evaluate_method(generator, provider, memory, loader, accelerator, args):
    if args.method not in {
        "gmm_hs",
        "mcp_direct",
        "link_aware_direct_output",
    }:
        return evaluate_gate(generator, loader, accelerator, args.num_experts)

    predictions = []
    labels = []
    if generator is not None:
        generator.eval()
    with torch.no_grad():
        for batch in loader:
            batch_x, batch_y, batch_labels, sample_ids = unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(accelerator.device)
            batch_y = batch_y.to(torch.float32).to(accelerator.device)
            source_probs = provider.predict_proba(generator, batch_x)
            if args.method == "gmm_hs":
                batch_predictions = source_probs.argmax(dim=1)
            else:
                events = expert_events(
                    generator,
                    provider,
                    batch_x,
                    batch_y,
                    batch_labels,
                    sample_ids,
                    accelerator,
                    model_comment=args.model_comment,
                    source_supervised=False,
                )
                direct = []
                gate_probs = gate_probabilities(generator, batch_x, training=False)
                for idx, event in enumerate(events):
                    event.metadata["refine_domain"] = "target_test"
                    query_result = memory.query_event(event.clone_for_cpu())
                    direct.append(
                        direct_prediction(
                            gate_probs[idx],
                            query_result,
                            args.method,
                        )
                    )
                batch_predictions = torch.stack(direct).argmax(dim=1)
            predictions.extend(int(value) for value in batch_predictions.cpu().tolist())
            labels.extend(int(value) for value in batch_labels.cpu().tolist())
    return _classification_summary(labels, predictions, args.num_experts)


def main(args=None):
    args = parse_args() if args is None else args
    target_eval_split = getattr(args, "target_eval_split", "test")
    development = target_eval_split == "val"
    shared_backbone = getattr(args, "classifier_backbone", "moment") == "shared_resnet"
    if development and (args.method not in {"dsteg", "protected_feedback"}
                        or str(args.model_comment).upper() not in {"CWRU", "PU"}):
        raise ValueError("Development mode is only available for DSTEG and PF on the bearing protocol")
    if shared_backbone:
        if (args.method not in {"dsteg", "protected_feedback"}
                or args.source_hypothesis_provider != "random_forest_physical"
                or args.corroboration_guard or int(args.flywheel_target_feedback_batch_size) != 1
                or not all((args.sdalr_dataset, args.sdalr_source_domain, args.sdalr_target_domain,
                            args.sdalr_data_root, args.sdalr_source_cache_dir))
                or args.sdalr_source_domain == args.sdalr_target_domain):
            raise ValueError("The shared ResNet requires the unified RF, complete SDALR arguments, "
                             "and the unguarded single-event DSTEG/PF protocol")
        if args.method == "dsteg":
            if args.memory_policy not in (None, "m1_v5") or args.source_only_calibration == 0:
                raise ValueError("The shared ResNet DSTEG protocol requires source-only M1 memory")
            args.memory_policy = "m1_v5"
            args.source_only_calibration = 1
    source_cache_warmup_only = bool(
        getattr(args, "source_cache_warmup_only", 0)
    )
    runtime_profile = resolve_runtime_profile(
        args,
        repo_root=REPO_ROOT,
        required=str(getattr(args, "model_comment", "")).upper() == "FLYWHEEL",
    )
    validate_flywheel_args(args)
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    if runtime_profile is not None:
        snapshot_path = write_runtime_profile_snapshot(
            args.output_dir,
            runtime_profile,
        )
        runtime_profile = load_runtime_profile(snapshot_path, repo_root=REPO_ROOT)
        args.flywheel_runtime_profile = str(snapshot_path)
        args.flywheel_runtime_profile_sha256 = runtime_profile.sha256
        args.flywheel_runtime_profile_tag = runtime_profile.tag
    trace_writer = AdaptationTraceWriter(
        Path(args.output_dir) / "adaptation_trace.jsonl",
        args.method,
    )
    accelerator = Accelerator()
    stage_timer = RuntimeStageTimer(accelerator.device)

    target_args = make_target_args(args)
    target_args.batch_size = int(
        getattr(args, "flywheel_target_feedback_batch_size", 1)
    )
    target_test_args = make_target_args(args)
    target_test_args.batch_size = int(args.batch_size)
    source_args = make_source_args(args)
    # FLYWHEEL's balanced test loader opens the truth-bearing evaluation
    # manifest.  Keep it out of the adaptation process entirely: the target
    # stream must be label-free until adapt_target()/adapt_acp() completes.
    # Loader construction is lazy below so source-only runs never open target
    # NPZ files at all.
    target_train_loader = None
    # A source-cache warmup must not even construct the lazy target-test gate:
    # the gate is the object that eventually opens the truth-bearing manifest.
    # The normal source-only modes still need it for their later evaluation.
    target_test_gate = (
        None
        if source_cache_warmup_only
        else TargetTestLoaderGate(args, target_test_args)
    )
    target_test_loader = None
    defer_target_test_labels = development or shared_backbone or str(args.model_comment).upper() == "FLYWHEEL"
    source_train_dataset, source_train_loader = data_provider(source_args, "train")
    source_hypothesis_dataset, source_hypothesis_loader = data_provider(
        source_args,
        "train",
        purpose="source_hypothesis",
    )
    source_validation_dataset, source_validation_loader = data_provider(source_args, "val")
    if development:
        # A source condition here can be a target condition in the formal benchmark.
        source_test_dataset, source_test_loader = source_validation_dataset, source_validation_loader
    else:
        source_test_dataset, source_test_loader = data_provider(source_args, "test")

    provider_args = copy.copy(args)
    if args.method == "gmm_hs":
        provider_type = {
            "gmm_physical": GMMPhysicalHypothesisProvider,
            "random_forest_physical": RandomForestPhysicalHypothesisProvider,
        }.get(str(args.source_hypothesis_provider))
        if provider_type is None:
            raise ValueError(
                "Unsupported source_hypothesis_provider for source-only path: "
                f"{args.source_hypothesis_provider!r}"
            )
        source_cache = build_source_component_cache(args)
        stage_timer.start("source_cache_load")
        source_cache_payload = (
            source_cache.load() if source_cache is not None else None
        )
        stage_timer.stop("source_cache_load")
        source_cache_hit = source_cache_payload is not None
        if source_cache_hit:
            provider = deserialize_provider(source_cache_payload["provider"])
            if not isinstance(provider, provider_type):
                raise RuntimeError(
                    "Source-hypothesis path cannot reuse a cache for a different "
                    f"provider; expected={provider_type.__name__} "
                    f"actual={type(provider).__name__}"
                )
            accelerator.print(
                f"[Source Cache] provider-hit "
                f"digest={source_cache.digest[:12]} path={source_cache.path}"
            )
        else:
            stage_timer.start("provider_fit")
            provider = provider_type().fit(
                None,
                source_hypothesis_loader,
                accelerator,
                provider_args,
            )
            stage_timer.stop("provider_fit")
        if source_cache_hit:
            stage_timer.skip("provider_fit")
        stage_timer.start("source_gate_eval")
        source_cache_info = (
            source_cache.describe(source_cache_hit)
            if source_cache is not None
            else disabled_cache_description()
        )
        source_hypothesis_validation = evaluate_source_hypothesis(
            provider,
            source_validation_loader,
            accelerator,
            args.num_experts,
        )
        source_hypothesis_test = evaluate_source_hypothesis(
            provider,
            source_test_loader,
            accelerator,
            args.num_experts,
        )
        stage_timer.stop("source_gate_eval")
        metrics = None
        if not bool(args.source_hypothesis_only):
            target_train_dataset, target_train_loader = data_provider(target_args, "train")
            if not defer_target_test_labels:
                target_test_loader = target_test_gate.load()
            stage_timer.start("target_adaptation")
            write_no_feedback_trace(
                provider,
                target_train_loader,
                accelerator,
                args,
                trace_writer,
            )
            stage_timer.stop("target_adaptation")
            if target_test_loader is None:
                target_test_gate.mark_adaptation_complete()
                target_test_loader = target_test_gate.load()
            stage_timer.start("target_eval")
            metrics = evaluate_method(
                None,
                provider,
                None,
                target_test_loader,
                accelerator,
                args,
            )
            stage_timer.stop("target_eval")
        result = {
            "protocol": "dsteg_v8",
            "method": args.method,
            "seed": int(args.seed),
            "domain_metadata": result_domain_metadata(args),
            "source_cache": source_cache_info,
            "source_sampling": source_sampling_audit(provider),
            "source_alignment": source_alignment_audit(provider),
            "source_descriptor": source_descriptor_audit(provider),
            "runtime": flywheel_runtime_metadata(args),
            "window_selection": {
                "source_train": window_selection_audit(source_train_dataset),
                "source_hypothesis": window_selection_audit(source_hypothesis_dataset),
                "source_validation": window_selection_audit(source_validation_dataset),
                "source_test": window_selection_audit(source_test_dataset),
                "target_train": window_selection_audit(
                    locals().get("target_train_dataset")
                ),
                "target_test": window_selection_audit(target_test_gate.dataset),
            },
            "source_validation_macro_f1": None,
            "source_hypothesis_validation": source_hypothesis_validation,
            "source_hypothesis_test": source_hypothesis_test,
            "target_test_sample_ids": dataset_sample_ids(target_test_gate.dataset),
            "target": metrics,
            "adaptation": {
                "events": 0,
                "policy_counts": {},
                "feedback_mass": 0.0,
                "weighted_wrong_feedback_rate": None,
                "effective_feedback_accuracy": None,
            },
            "memory_summary": None,
            "source_heldout_audit": None,
            "adaptation_trace": {
                "path": str(Path(args.output_dir) / "adaptation_trace.jsonl"),
                "events": trace_writer.count,
            },
            "timing": stage_timer.snapshot(),
        }
        trace_writer.close()
        with open(
            os.path.join(args.output_dir, "metrics.json"),
            "w",
            encoding="utf-8",
        ) as file_obj:
            json.dump(result, file_obj, ensure_ascii=False, indent=2)
        with open(
            os.path.join(args.output_dir, "source_hypothesis.json"),
            "w",
            encoding="utf-8",
        ) as file_obj:
            json.dump(
                provider.state_dict(),
                file_obj,
                ensure_ascii=False,
                indent=2,
            )
        if metrics is None:
            accelerator.print(
                f"[Source Hypothesis Result] seed={args.seed} "
                "target_metrics=disabled "
                f"validation_accuracy="
                f"{source_hypothesis_validation['accuracy']:.6f} "
                f"validation_macro_f1="
                f"{source_hypothesis_validation['macro_f1']:.6f}"
            )
        else:
            accelerator.print(
                f"[DSTEG Result] method={args.method} seed={args.seed} "
                f"accuracy={metrics['accuracy']:.6f} "
                f"macro_f1={metrics['macro_f1']:.6f}"
            )
        return

    generator = MomentHierarchicalGenerator(args).to(accelerator.device).float()
    source_cache = build_source_component_cache(args)
    stage_timer.start("source_cache_load")
    source_cache_payload = source_cache.load() if source_cache is not None else None
    stage_timer.stop("source_cache_load")
    source_cache_hit = source_cache_payload is not None
    if source_cache_hit:
        generator.load_state_dict(
            source_cache_payload["generator_state"],
            strict=True,
        )
        provider = deserialize_provider(source_cache_payload["provider"])
        best_source_f1 = float(source_cache_payload["best_source_f1"])
        source_expert_validation = source_cache_payload[
            "source_expert_validation"
        ]
        source_expert_test = source_cache_payload["source_expert_test"]
        restore_rng_state(source_cache_payload["rng_after_training"])
        freeze_generator_for_target(generator)
        accelerator.print(
            f"[Source Cache] hit digest={source_cache.digest[:12]} "
            f"path={source_cache.path}"
        )
    else:
        provider = None
        stage_timer.start("provider_fit")
        if args.source_hypothesis_provider == "gmm_physical":
            provider = GMMPhysicalHypothesisProvider().fit(
                generator,
                source_hypothesis_loader,
                accelerator,
                provider_args,
            )
        elif args.source_hypothesis_provider == "random_forest_physical":
            provider = RandomForestPhysicalHypothesisProvider().fit(
                generator,
                source_hypothesis_loader,
                accelerator,
                provider_args,
            )
        stage_timer.stop("provider_fit")
        stage_timer.start("source_gate_train")
        best_source_f1 = train_source_gate(
            generator,
            source_train_loader,
            source_validation_loader,
            accelerator,
            args,
        )
        stage_timer.stop("source_gate_train")
        stage_timer.start("source_expert_train")
        train_source_experts(
            generator,
            source_train_loader,
            accelerator,
            args,
        )
        stage_timer.stop("source_expert_train")
        if bool(args.skip_source_expert_audit):
            stage_timer.skip("source_expert_eval", reason="skipped_by_flag")
            skipped_audit = {
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "count": 0,
                "confusion": [],
                "skipped": True,
            }
            source_expert_validation = dict(skipped_audit)
            source_expert_test = dict(skipped_audit)
        else:
            stage_timer.start("source_expert_eval")
            source_expert_validation = evaluate_source_experts(
                generator,
                source_validation_loader,
                accelerator,
                args.num_experts,
                args.model_comment,
            )
            source_expert_test = source_expert_validation if development else evaluate_source_experts(
                generator,
                source_test_loader,
                accelerator,
                args.num_experts,
                args.model_comment,
            )
            stage_timer.stop("source_expert_eval")
        freeze_generator_for_target(generator)
        source_content = {
            "generator_state": cpu_state_dict(generator),
            "provider": serialize_provider(provider),
            "best_source_f1": float(best_source_f1),
            "source_expert_validation": source_expert_validation,
            "source_expert_test": source_expert_test,
            "rng_after_training": capture_rng_state(),
        }
        if source_cache is not None:
            source_cache_payload = source_cache.save(source_content)
            accelerator.print(
                f"[Source Cache] miss-created digest={source_cache.digest[:12]} "
                f"path={source_cache.path}"
            )
        else:
            source_cache_payload = source_content
    if source_cache_hit:
        for name in ("provider_fit", "source_gate_train", "source_expert_train", "source_expert_eval"):
            stage_timer.skip(name)
    source_cache_info = (
        source_cache.describe(source_cache_hit)
        if source_cache is not None
        else disabled_cache_description()
    )
    accelerator.print(
        "[Source Expert Audit] "
        f"validation_accuracy={source_expert_validation['accuracy']:.6f} "
        f"validation_macro_f1={source_expert_validation['macro_f1']:.6f} "
        f"test_accuracy={source_expert_test['accuracy']:.6f} "
        f"test_macro_f1={source_expert_test['macro_f1']:.6f}"
    )
    stage_timer.start("source_gate_eval")
    source_gate_validation = evaluate_gate(
        generator,
        source_validation_loader,
        accelerator,
        args.num_experts,
    )
    stage_timer.stop("source_gate_eval")
    if bool(args.source_components_only):
        trace_writer.close()
        result = {
            "protocol": "dsteg_v8_source_components_only",
            "method": args.method,
            "seed": int(args.seed),
            "domain_metadata": result_domain_metadata(args),
            "source_validation_macro_f1": float(best_source_f1),
            "source_gate_validation": source_gate_validation,
            "source_expert_validation": source_expert_validation,
            "source_expert_test": source_expert_test,
            "source_sampling": source_sampling_audit(provider),
            "source_alignment": source_alignment_audit(provider),
            "source_descriptor": source_descriptor_audit(provider),
            "runtime": flywheel_runtime_metadata(args, generator),
            "window_selection": {
                "source_train": window_selection_audit(source_train_dataset),
                "source_hypothesis": window_selection_audit(source_hypothesis_dataset),
                "source_validation": window_selection_audit(source_validation_dataset),
                "source_test": window_selection_audit(source_test_dataset),
                "target_train": None,
                "target_test": None,
            },
            "target_test_sample_ids": None,
            "source_cache": source_cache_info,
            "target": None,
            "adaptation": None,
            "adaptation_trace": {
                "path": str(Path(args.output_dir) / "adaptation_trace.jsonl"),
                "events": trace_writer.count,
            },
            "timing": stage_timer.snapshot(),
        }
        with open(
            os.path.join(args.output_dir, "metrics.json"),
            "w",
            encoding="utf-8",
        ) as file_obj:
            json.dump(result, file_obj, ensure_ascii=False, indent=2)
        accelerator.print(
            "[Source Components Result] target_metrics=disabled "
            f"expert_validation_macro_f1="
            f"{source_expert_validation['macro_f1']:.6f}"
        )
        return
    # A pre-adaptation target score would require opening the target truth
    # manifest before adaptation.  Keep a source-model snapshot instead, so
    # the score can be computed after adaptation has finished and the target
    # test loader is legally available.
    if source_cache_warmup_only:
        # This branch is intentionally target-free.  It is reached before
        # source-event extraction and returns immediately after the source
        # cache has been populated, so no target NPZ, target labels, frozen
        # static evidence, or adaptation state can be touched by warmup.
        pre_adaptation_generator_state = None
        target_train_dataset = None
        target_train_loader = None
        target_test_loader = None
        target_before_adaptation = None
        static_evidence = None
        frozen_inference_info = {
            "enabled": False,
            "status": "disabled_for_source_cache_warmup",
            "mode": "off",
        }
        stage_timer.skip(
            "frozen_inference",
            reason="disabled_for_source_cache_warmup",
        )
    else:
        # A pre-adaptation target score would require opening the target truth
        # manifest before adaptation.  Keep a source-model snapshot instead,
        # so the score can be computed after adaptation has finished and the
        # target test loader is legally available.
        pre_adaptation_generator_state = cpu_state_dict(generator)
        if target_train_loader is None:
            target_train_dataset, target_train_loader = data_provider(
                target_args, "train"
            )
        if target_test_loader is None and not defer_target_test_labels:
            target_test_loader = target_test_gate.load()
        target_before_adaptation = None
        static_evidence = None
        frozen_inference_info = {
            "enabled": False,
            "status": "disabled",
            "mode": "off",
        }
        frozen_mode = str(
            getattr(args, "flywheel_frozen_inference_cache", "off") or "off"
        ).lower()
        if (
            str(args.model_comment).upper() == "FLYWHEEL"
            and frozen_mode != "off"
        ):
            stage_timer.start("frozen_inference")
            static_evidence, frozen_inference_info = get_frozen_static_evidence(
                generator,
                provider,
                target_train_dataset,
                accelerator,
                args,
            )
            stage_timer.stop("frozen_inference")
            accelerator.print(
                "[Frozen Inference] "
                f"status={frozen_inference_info.get('status')} "
                f"samples={frozen_inference_info.get('sample_count', len(static_evidence))} "
                f"path={frozen_inference_info.get('path')}"
            )
        else:
            stage_timer.skip("frozen_inference", reason="disabled")

    corroboration_guard = None
    if int(args.corroboration_guard) and args.method not in {
        "gmm_hs",
        "acp",
        "mcp_direct",
        "link_aware_direct_output",
        "conf_only",
    }:
        corroboration_guard = compute_corroboration_guard(
            generator,
            provider,
            target_train_loader,
            accelerator,
            args,
        )
        accelerator.print(f"[Corroboration Guard] {corroboration_guard}")
        (Path(args.output_dir) / "guard.json").write_text(
            json.dumps(corroboration_guard, indent=2),
            encoding="utf-8",
        )
        if int(args.corroboration_guard_check_only):
            trace_writer.close()
            (Path(args.output_dir) / "guard_check.json").write_text(
                json.dumps(corroboration_guard, indent=2),
                encoding="utf-8",
            )
            return
    memory = None
    acp_prototypes = None
    acp_calibration_count = 0
    source_heldout_audit = None
    if args.method == "acp":
        cached_acp = source_cache_payload.get("acp_source_prototypes")
        if cached_acp is not None:
            acp_prototypes = cached_acp["prototypes"].to(accelerator.device)
            restore_rng_state(cached_acp["rng_after_prototypes"])
            accelerator.print(
                f"[ACP Source Cache] hit digest={source_cache_info['digest']}"
            )
        else:
            acp_prototypes = source_gate_prototypes(
                generator,
                source_train_loader,
                accelerator,
                args.num_experts,
            )
            cached_acp = {
                "prototypes": acp_prototypes.detach().cpu().clone(),
                "rng_after_prototypes": capture_rng_state(),
            }
            if source_cache is not None:
                source_cache_payload = source_cache.update(
                    source_cache_payload,
                    {"acp_source_prototypes": cached_acp},
                )
                accelerator.print(
                    f"[ACP Source Cache] miss-created "
                    f"digest={source_cache.digest[:12]}"
                )
        acp_prototypes, acp_calibration_count = calibrate_acp(
            generator,
            target_train_loader,
            acp_prototypes,
            accelerator,
            args,
            static_evidence=static_evidence,
        )
    elif args.method not in NO_MEMORY_METHODS:
        memory = build_memory(args)
        cached_events = source_cache_payload.get("source_events")
        if cached_events is not None:
            stage_timer.skip("source_event_extract")
            source_train_events = cached_events["train"]["events"]
            source_validation_events = cached_events["validation"]["events"]
            source_validation_labels = cached_events["validation"]["labels"]
            source_test_events = cached_events["test"]["events"]
            source_test_labels = cached_events["test"]["labels"]
            restore_rng_state(cached_events["rng_after_events"])
            accelerator.print(
                f"[Source Event Cache] hit digest={source_cache_info['digest']}"
            )
        else:
            stage_timer.start("source_event_extract")
            source_train_events, source_train_labels = collect_events(
                generator,
                provider,
                source_train_loader,
                accelerator,
                model_comment=args.model_comment,
                source_supervised=True,
            )
            source_validation_events, source_validation_labels = collect_events(
                generator,
                provider,
                source_validation_loader,
                accelerator,
                model_comment=args.model_comment,
                source_supervised=True,
            )
            if development:
                source_test_events, source_test_labels = source_validation_events, source_validation_labels
            else:
                source_test_events, source_test_labels = collect_events(
                    generator,
                    provider,
                    source_test_loader,
                    accelerator,
                    model_comment=args.model_comment,
                    source_supervised=True,
                )
            cached_events = {
                "train": cpu_event_bundle(
                    source_train_events,
                    source_train_labels,
                ),
                "validation": cpu_event_bundle(
                    source_validation_events,
                    source_validation_labels,
                ),
                "test": cpu_event_bundle(
                    source_test_events,
                    source_test_labels,
                ),
                "rng_after_events": capture_rng_state(),
            }
            if source_cache is not None:
                source_cache_payload = source_cache.update(
                    source_cache_payload,
                    {"source_events": cached_events},
                )
                accelerator.print(
                    f"[Source Event Cache] miss-created "
                    f"digest={source_cache.digest[:12]}"
                )
            stage_timer.stop("source_event_extract")
        if bool(args.source_cache_warmup_only):
            if source_cache is None or not isinstance(
                source_cache_payload, dict
            ) or not isinstance(source_cache_payload.get("source_events"), dict):
                raise RuntimeError(
                    "source_cache_warmup_only requires a source cache payload "
                    "containing source_events"
                )
            trace_writer.close()
            result = {
                "protocol": "dsteg_v8_source_cache_warmup",
                "method": args.method,
                "seed": int(args.seed),
                "domain_metadata": result_domain_metadata(args),
                "source_validation_macro_f1": float(best_source_f1),
                "source_gate_validation": source_gate_validation,
                "source_expert_validation": source_expert_validation,
                "source_expert_test": source_expert_test,
                "source_sampling": source_sampling_audit(provider),
                "source_alignment": source_alignment_audit(provider),
                "source_descriptor": source_descriptor_audit(provider),
                "runtime": flywheel_runtime_metadata(args, generator),
                "frozen_inference": frozen_inference_info,
                "window_selection": {
                    "source_train": window_selection_audit(source_train_dataset),
                    "source_hypothesis": window_selection_audit(
                        source_hypothesis_dataset
                    ),
                    "source_validation": window_selection_audit(
                        source_validation_dataset
                    ),
                    "source_test": window_selection_audit(source_test_dataset),
                    "target_train": None,
                    "target_test": None,
                },
                "dataset_window_selection": {
                    "target_train": None,
                    "target_test": None,
                },
                "source_events_cached": {
                    "train": len(source_cache_payload["source_events"]["train"]["events"]),
                    "validation": len(
                        source_cache_payload["source_events"]["validation"]["events"]
                    ),
                    "test": len(source_cache_payload["source_events"]["test"]["events"]),
                },
                "target_test_sample_ids": None,
                "source_cache": source_cache_info,
                "target": None,
                "adaptation": None,
                "adaptation_trace": {
                    "path": str(Path(args.output_dir) / "adaptation_trace.jsonl"),
                    "events": trace_writer.count,
                },
                "timing": stage_timer.snapshot(),
            }
            with open(
                os.path.join(args.output_dir, "metrics.json"),
                "w",
                encoding="utf-8",
            ) as file_obj:
                json.dump(result, file_obj, ensure_ascii=False, indent=2)
            accelerator.print(
                "[Source Cache Warmup Result] source_events cached; "
                "relation training and target adaptation skipped"
            )
            return
        stage_timer.start("relation_train_and_audit")
        memory.fit_source_descriptor_transforms(source_train_events)
        memory.bootstrap_source(
            source_validation_events,
            source_validation_labels,
            relation_pairs=int(args.relation_pairs),
            relation_epochs=int(args.relation_epochs),
            relation_lr=float(args.relation_lr),
            seed=int(args.seed),
        )
        if not development:
            source_heldout_audit = memory.evaluate_source_heldout(
                source_test_events,
                source_test_labels,
                max_pairs=int(args.relation_pairs),
                seed=int(args.seed),
            )
        stage_timer.stop("relation_train_and_audit")
        stage_timer.start("target_calibration")
        calibrate_target(
            memory,
            generator,
            provider,
            target_train_loader,
            accelerator,
            model_comment=args.model_comment,
            static_evidence=static_evidence,
        )
        stage_timer.stop("target_calibration")
    elif args.method in NO_MEMORY_METHODS:
        for name in ("source_event_extract", "relation_train_and_audit", "target_calibration"):
            stage_timer.skip(name, reason="not_applicable")
    shared_resnet = None
    if shared_backbone and not source_cache_warmup_only:
        from utils.shared_resnet_head import SharedResNet

        stage_timer.start("target_adaptation")
        shared_resnet = SharedResNet(args, accelerator.device)
        adaptation, heads = adapt_shared_resnet(
            shared_resnet, memory, generator, provider, target_train_loader, accelerator, args, trace_writer,
        )
        stage_timer.stop("target_adaptation")
    elif corroboration_guard is not None and corroboration_guard["fired"]:
        # No feedback: the gate keeps its source-trained parameters.
        stage_timer.skip("target_adaptation", reason="corroboration_guard")
        adaptation = {
            "events": int(len(target_train_dataset)),
            "accepted_events": 0,
            "update_steps": 0,
            "policy_counts": {"guarded": int(len(target_train_dataset))},
            "feedback_mass": 0.0,
            "effective_lr_sum": 0.0,
            "param_delta_norm_sum": 0.0,
            "param_delta_norm_mean": 0.0,
            "param_delta_norm_max": 0.0,
            "net_param_displacement": 0.0,
            "weighted_wrong_feedback_rate": None,
            "effective_feedback_accuracy": None,
            "latency_ms_after_100_warmup": None,
        }
    elif args.method == "acp":
        stage_timer.start("target_adaptation")
        adaptation = adapt_acp(
            generator,
            provider,
            target_train_loader,
            acp_prototypes,
            accelerator,
            args,
            trace_writer=trace_writer,
            static_evidence=static_evidence,
        )
        stage_timer.stop("target_adaptation")
    else:
        stage_timer.start("target_adaptation")
        adaptation = adapt_target(
            memory,
            generator,
            provider,
            target_train_loader,
            accelerator,
            args,
            trace_writer=trace_writer,
            static_evidence=static_evidence,
        )
        stage_timer.stop("target_adaptation")
    replay_bundle_payload = adaptation.pop("_replay_bundle", None)
    if corroboration_guard is not None:
        adaptation["corroboration_guard"] = corroboration_guard
    if target_test_loader is None:
        target_test_gate.mark_adaptation_complete()
        target_test_loader = target_test_gate.load()
    stage_timer.start("target_eval")
    matched_pf_plus = None
    if shared_resnet is not None:
        evaluation, eval_ids, labels = shared_resnet.features(target_eval_split)
        moment_ids, moment_labels = [], []
        for batch in target_test_loader:
            _, _, batch_labels, batch_ids = unpack_batch(batch)
            moment_ids.extend(sample_id_list(batch_ids, len(batch_labels)))
            moment_labels.extend(batch_labels.tolist())
        from utils.shared_resnet_head import require_aligned

        require_aligned(eval_ids, moment_ids, target_eval_split)
        if labels != moment_labels:
            raise RuntimeError("SDALR and MOMENT labels differ after target adaptation")

        def score(state):
            logits = F.linear(evaluation, state["weight"], state["bias"])
            if not logits.isfinite().all():
                raise RuntimeError("Nonfinite shared ResNet predictions")
            return _classification_summary(labels, logits.argmax(dim=1).tolist(), args.num_experts)

        target_before_adaptation = score(shared_resnet.state)
        metrics = score(heads["primary"])
        if "matched_pf_plus" in heads:
            matched_state, matched_audit = heads["matched_pf_plus"]
            matched_pf_plus = {
                "method": "PF+_VerifiedRelativeTrust", **score(matched_state),
                "adaptation": matched_audit,
            }
        if replay_bundle_payload is not None:
            replay_bundle_payload.update(
                classifier_init_state=shared_resnet.state, test_gate_features=evaluation,
                test_labels=torch.tensor(labels), test_sample_ids=moment_ids,
                num_experts=args.num_experts, seed=args.seed, source_cache=source_cache_info,
                target_evaluation_split=target_eval_split, target_before_adaptation=target_before_adaptation,
            )
            torch.save(replay_bundle_payload, Path(args.output_dir) / "replay_bundle.pt")
    else:
        post_adaptation_generator_state = cpu_state_dict(generator)
        generator.load_state_dict(pre_adaptation_generator_state, strict=True)
        target_before_adaptation = evaluate_gate(
            generator,
            target_test_loader,
            accelerator,
            args.num_experts,
        )
        if replay_bundle_payload is not None:
            test_features_list = []
            test_labels_list = []
            test_ids_list = []
            generator.eval()
            with torch.no_grad():
                for batch in target_test_loader:
                    batch_x, _, batch_labels, batch_ids = unpack_batch(batch)
                    batch_x = batch_x.to(torch.float32).to(accelerator.device)
                    test_features_list.append(generator.gate.encode_features(batch_x).detach().cpu().to(torch.float32))
                    test_labels_list.extend(int(v) for v in batch_labels.cpu().tolist())
                    test_ids_list.extend(sample_id_list(batch_ids, batch_x.shape[0]))
            replay_bundle_payload["classifier_init_state"] = {
                k: v.detach().cpu().clone()
                for k, v in generator.gate.classifier.state_dict().items()
            }
            replay_bundle_payload["test_gate_features"] = torch.cat(test_features_list, dim=0)
            replay_bundle_payload["test_labels"] = torch.tensor(test_labels_list, dtype=torch.int64)
            replay_bundle_payload["test_sample_ids"] = test_ids_list
            replay_bundle_payload["target_evaluation_split"] = target_eval_split
            replay_bundle_payload["num_experts"] = int(args.num_experts)
            replay_bundle_payload["seed"] = int(args.seed)
            replay_bundle_payload["source_cache"] = source_cache_info
            replay_bundle_payload["corroboration_guard"] = corroboration_guard
            replay_bundle_payload["target_before_adaptation"] = {
                "accuracy": target_before_adaptation["accuracy"],
                "macro_f1": target_before_adaptation["macro_f1"],
                "per_class_recall": target_before_adaptation["per_class_recall"],
            }
            torch.save(
                replay_bundle_payload,
                os.path.join(args.output_dir, "replay_bundle.pt"),
            )
        generator.load_state_dict(post_adaptation_generator_state, strict=True)
        metrics = evaluate_method(
            generator,
            provider,
            memory,
            target_test_loader,
            accelerator,
            args,
        )
    stage_timer.stop("target_eval")
    trace_writer.close()
    result = {
        "protocol": "dsteg_v8",
        "method": args.method,
        "seed": int(args.seed),
        "target_evaluation_split": target_eval_split,
        "source_evaluation_split": "val" if development else "test",
        "domain_metadata": result_domain_metadata(args),
        "source_validation_macro_f1": float(best_source_f1),
        "source_gate_validation": source_gate_validation,
        "source_expert_validation": source_expert_validation,
        "source_expert_test": source_expert_test,
        "source_sampling": source_sampling_audit(provider),
        "source_alignment": source_alignment_audit(provider),
        "source_descriptor": source_descriptor_audit(provider),
        "runtime": flywheel_runtime_metadata(args, generator),
        "frozen_inference": frozen_inference_info,
        "window_selection": {
            "source_train": window_selection_audit(source_train_dataset),
            "source_hypothesis": window_selection_audit(source_hypothesis_dataset),
            "source_validation": window_selection_audit(source_validation_dataset),
            "source_test": window_selection_audit(source_test_dataset),
            "target_train": window_selection_audit(target_train_dataset),
            "target_test": window_selection_audit(target_test_gate.dataset),
        },
        "source_events_cached": (
            {
                "train": len(source_train_events),
                "validation": len(source_validation_events),
                "test": len(source_test_events),
            }
            if args.method not in (NO_MEMORY_METHODS | {"acp"})
            else None
        ),
        "source_cache": source_cache_info,
        "target_before_adaptation": target_before_adaptation,
        "target_test_sample_ids": moment_ids if shared_resnet is not None else dataset_sample_ids(target_test_gate.dataset),
        "target": metrics,
        "adaptation": adaptation,
        "source_heldout_audit": source_heldout_audit,
        "memory_summary": (
            {
                "calibration_count": int(memory.calibration_count),
                "active_notes": len(memory.active_notes),
                "active_index_cap": int(memory.active_index_cap),
                "audit_notes": len(memory.audit_archive),
                "relation_scorer_ready": memory.relation_scorer is not None,
                "relation_mode": memory.relation_mode,
                "context_evolution": bool(memory.context_evolution),
                "relation_training_objective": (
                    memory.relation_training_objective
                ),
                "learned_relation_semantic_bounding": bool(
                    memory.learned_relation_semantic_bounding
                ),
                "active_only_linking": bool(memory.active_only_linking),
            }
            if memory is not None
            else (
                {
                    "type": "acp_prototype_memory",
                    "calibration_count": int(acp_calibration_count),
                    "prototype_count": int(args.num_experts),
                }
                if args.method == "acp"
                else None
            )
        ),
        "adaptation_trace": {
            "path": str(Path(args.output_dir) / "adaptation_trace.jsonl"),
            "events": trace_writer.count,
        },
        "timing": stage_timer.snapshot(),
    }
    if shared_resnet is not None:
        result["protocol"] = "dsteg_bearing_v5"
        result["classifier_backbone"] = "shared_resnet"
        result["shared_resnet_source_cache"] = shared_resnet.cache
        if memory is not None:
            result["memory_summary"].update(
                memory_policy=memory.memory_policy, source_only_calibration=memory.source_only_calibration,
                committed_positive_mass=memory.committed_positive_mass.tolist(),
            )
        if matched_pf_plus is not None:
            result["matched_pf_plus"] = matched_pf_plus
    with open(
        os.path.join(args.output_dir, "metrics.json"),
        "w",
        encoding="utf-8",
    ) as file_obj:
        json.dump(result, file_obj, ensure_ascii=False, indent=2)
    if memory is not None:
        if bool(int(getattr(args, "compress_graph_json", 0) or 0)):
            with gzip.open(
                os.path.join(args.output_dir, "graph.json.gz"),
                "wt",
                encoding="utf-8",
            ) as file_obj:
                json.dump(
                    {"graph": memory.state_dict()},
                    file_obj,
                    ensure_ascii=False,
                )
        else:
            with open(
                os.path.join(args.output_dir, "graph.json"),
                "w",
                encoding="utf-8",
            ) as file_obj:
                json.dump(
                    {"graph": memory.state_dict()},
                    file_obj,
                    ensure_ascii=False,
                    indent=2,
                )
    if not bool(int(getattr(args, "skip_source_components_save", 0) or 0)):
        source_generator_state = source_cache_payload["generator_state"]
        torch.save(
            {
                "source_hypothesis": provider.state_dict(),
                "gate": {
                    key[len("gate.") :]: value
                    for key, value in source_generator_state.items()
                    if key.startswith("gate.")
                },
                "experts": {
                    key: value
                    for key, value in source_generator_state.items()
                    if not key.startswith("gate.")
                },
                "source_cache": source_cache_info,
            },
            os.path.join(args.output_dir, "source_components.pt"),
        )
    accelerator.print(
        f"[DSTEG Result] method={args.method} seed={args.seed} "
        f"accuracy={metrics['accuracy']:.6f} macro_f1={metrics['macro_f1']:.6f}"
    )


if __name__ == "__main__":
    parsed_args = parse_args()
    install_live_experiment_logging(
        output_dir=parsed_args.output_dir,
        repo_root=Path(__file__).resolve().parent,
        label=f"dsteg:{parsed_args.method}:seed{parsed_args.seed}",
    )
    main(parsed_args)
