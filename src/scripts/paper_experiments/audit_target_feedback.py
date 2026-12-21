"""Offline target-feedback and graph audit for FLYWHEEL runs.

Runtime files are deliberately label-free.  This script is the only place
where target labels are joined to adaptation traces and graph archives:
FLYWHEEL uses ``window_labels.csv`` and the legacy CWRU/PU path reconstructs
its target-train label map from the saved command and source data layout.
The resulting JSON/CSV files are audit outputs, never model inputs,
checkpoints, or graph state.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shlex
import statistics
import zlib
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.adaptation_trace import read_trace
from data_provider.data_loader import Dataset_Flywheel
from utils.flywheel_runtime_profile import (
    load_run_runtime_profile,
    load_runtime_profile,
)
from output_retention import find_graph_path
from utils.frozen_inference_cache import (
    attach_runtime_cache_mode,
    validate_frozen_inference_info,
)


FEEDBACK_METHODS = {
    "dsteg",
    "flat_event_memory",
    "zero_candidate_context",
    "similarity_only_links",
    "rule_only_links",
    "learned_links_no_evolution",
    "entropy_cache_only",
    "entropy_align_caches",
    "three_caches_no_reflection",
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
}
NO_FROZEN_INFERENCE_METHODS = {"gmm_hs"}
ZERO_FEEDBACK_ALLOWED_METHODS = {"acp"}
GRAPH_METHODS = {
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
    "history_weight",
    "history_anchor",
    "pf_with_memory",
    "weight_r",
    "weight_rho",
    "dsteg_o1_step_scale",
    "dsteg_o2_distinguished_anchor",
    "mcp_direct",
}
DEFAULT_GRAPH_REQUIRED_METRICS = (
    "target_relation_rule_f1",
    "target_support_edge_validity",
    "target_contradiction_edge_validity",
)
GRAPH_REQUIRED_METRICS = {
    "entropy_cache_only": (
        "target_relation_rule_f1",
        "target_support_edge_validity",
    ),
    "entropy_align_caches": (
        "target_relation_rule_f1",
        "target_support_edge_validity",
    ),
}
RELATION_NAMES = ("support", "contradiction", "confusion", "condition", "residual")
RELIABILITY_MIN_EVENTS = 20
RELIABILITY_MIN_NONEMPTY_BINS = 2
LABEL_ALIASES = {
    "N": 0,
    "正常": 0,
    "F1": 1,
    "F1_趋势失配": 1,
    "F1_趋势失配": 1,
    "F2": 2,
    "F2_周期紊乱": 2,
    "F2_周期紊乱": 2,
    "F3": 3,
    "F3_密集毛刺": 3,
    "F3_密集毛刺": 3,
}


def canonical_label(value):
    text = str(value).strip()
    if text in LABEL_ALIASES:
        return LABEL_ALIASES[text]
    if text in {"0", "1", "2", "3"}:
        return int(text)
    raise ValueError(f"Unknown FLYWHEEL label: {value!r}")


def read_labels(path):
    labels = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file_obj:
        for row in csv.DictReader(file_obj):
            sample_id = str(row["sample_id"])
            if sample_id in labels:
                raise ValueError(f"Duplicate target label sample_id: {sample_id}")
            labels[sample_id] = canonical_label(row["health_state"])
    return labels


def _command_options(run_dir):
    command_path = Path(run_dir) / "command.txt"
    if not command_path.is_file():
        raise FileNotFoundError(command_path)
    raw = command_path.read_text(encoding="utf-8").strip()
    try:
        tokens = shlex.split(raw, posix=False)
    except ValueError:
        tokens = raw.split()
    options = {}
    index = 0
    while index < len(tokens):
        token = str(tokens[index]).strip()
        if len(token) >= 2 and token[0] == token[-1] and token[0] in {'"', "'"}:
            token = token[1:-1]
        if token.startswith("--"):
            value = "1"
            if index + 1 < len(tokens) and not str(tokens[index + 1]).startswith("--"):
                value = str(tokens[index + 1]).strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                    value = value[1:-1]
                index += 1
            options[token] = value
        index += 1
    return options


def _option(options, name, default=None):
    return options.get(f"--{name}", default)


def _split_paths(value):
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _window_count_for_file(path, dataset, options):
    required = max(
        int(_option(options, "seq_len", 2048)),
        int(_option(options, "pred_len", 2048)),
    )
    stride = int(_option(options, "stride_data", 1024))
    percent = int(_option(options, "percent", 100))
    if dataset == "cwru":
        with np.load(path, allow_pickle=False) as payload:
            if not payload.files:
                raise ValueError(f"No arrays found in {path}")
            sample_count = int(np.asarray(payload[payload.files[0]]).reshape(-1).shape[0])
        train_end = int(sample_count * 0.60)
        available = max(train_end - required, 0)
        split_length = required + available * percent // 100
        local_limit = max(split_length - required + 1, 0)
        return len(range(0, local_limit, stride))
    with np.load(path, allow_pickle=False) as payload:
        x_raw = np.asarray(payload["x"])
    total_experiments = int(x_raw.shape[0])
    requested = (
        int(_option(options, "pu_train_exps", -1)),
        int(_option(options, "pu_val_exps", -1)),
        int(_option(options, "pu_test_exps", -1)),
    )
    if all(value < 0 for value in requested):
        raw_counts = [total_experiments * ratio for ratio in (0.6, 0.2, 0.2)]
        split_counts = [int(math.floor(value)) for value in raw_counts]
        remainder = total_experiments - sum(split_counts)
        fractional_order = sorted(
            range(3),
            key=lambda index: (raw_counts[index] - split_counts[index], -index),
            reverse=True,
        )
        for index in fractional_order[:remainder]:
            split_counts[index] += 1
        train_count = split_counts[0]
    elif any(value < 0 for value in requested):
        raise ValueError("PU split counts must be all automatic or all explicit")
    else:
        train_count = requested[0]
    group_length = int(x_raw.shape[-1])
    if percent < 100:
        train_count = max(int(math.ceil(train_count * percent / 100.0)), 1)
    local_limit = max(group_length - required + 1, 0)
    if local_limit <= 0:
        return 0
    per_group = int(_option(options, "pu_windows_per_acquisition", 0))
    if per_group > 0:
        per_group = min(per_group, local_limit)
    else:
        per_group = len(range(0, local_limit, stride))
    return train_count * per_group


_TARGET_LABEL_CACHE = {}


def target_labels_from_command(run_dir):
    """Reconstruct non-FLYWHEEL target-train labels only for offline audits."""
    options = _command_options(run_dir)
    model_comment = str(_option(options, "model_comment", "")).upper()
    if model_comment not in {"CWRU", "PU"}:
        return {}
    cache_fields = (
        "root_path",
        "data_path",
        "data_label_map",
        "seq_len",
        "pred_len",
        "stride_data",
        "percent",
        "pu_train_exps",
        "pu_val_exps",
        "pu_test_exps",
        "pu_windows_per_acquisition",
    )
    cache_key = json.dumps(
        {name: _option(options, name) for name in cache_fields},
        sort_keys=True,
        ensure_ascii=True,
    )
    cached = _TARGET_LABEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    dataset = model_comment.lower()
    roots = _split_paths(_option(options, "root_path", ""))
    data_paths = _split_paths(_option(options, "data_path", ""))
    if len(roots) == 1 and len(data_paths) > 1:
        roots *= len(data_paths)
    if len(roots) != len(data_paths) or not data_paths:
        raise ValueError(f"Cannot reconstruct target paths for {run_dir}")
    label_values = _split_paths(_option(options, "data_label_map", ""))
    if label_values:
        labels = [int(value) for value in label_values]
        if len(labels) != len(data_paths):
            raise ValueError(f"Target data_label_map length mismatch for {run_dir}")
    else:
        labels = list(range(len(data_paths)))
    label_scope = ",".join(str(value) for value in labels)
    scope_key = f"train|{'|'.join(roots)}|{'|'.join(data_paths)}|{label_scope}"
    sample_id = int(zlib.crc32(scope_key.encode("utf-8")) & 0x7FFFFFFF) * 10_000_000
    result = {}
    for root, data_path, label in zip(roots, data_paths, labels):
        path = Path(data_path)
        if not path.is_absolute():
            path = Path(root) / path
        count = _window_count_for_file(path, dataset, options)
        for offset in range(count):
            result[str(sample_id + offset)] = int(label)
        sample_id += count
    _TARGET_LABEL_CACHE[cache_key] = result
    return result


def finite(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def f1_score(truth, predicted):
    if not truth:
        return None
    labels = set(truth) | set(predicted)
    scores = []
    for label in labels:
        tp = sum(int(actual == label and guess == label) for actual, guess in zip(truth, predicted))
        fp = sum(int(actual != label and guess == label) for actual, guess in zip(truth, predicted))
        fn = sum(int(actual == label and guess != label) for actual, guess in zip(truth, predicted))
        scores.append(2.0 * tp / max(2 * tp + fp + fn, 1))
    return statistics.fmean(scores) if scores else None


def binary_f1(truth, predicted):
    if not truth:
        return None
    tp = sum(int(actual and guess) for actual, guess in zip(truth, predicted))
    fp = sum(int(not actual and guess) for actual, guess in zip(truth, predicted))
    fn = sum(int(actual and not guess) for actual, guess in zip(truth, predicted))
    return 2.0 * tp / max(2 * tp + fp + fn, 1)


def _quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    index = min(max(int(round((len(ordered) - 1) * fraction)), 0), len(ordered) - 1)
    return ordered[index]


def _ordered_id_hash(values):
    payload = ("\n".join(str(value) for value in values) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def expected_flywheel_trace_ids(run_dir):
    """Rebuild the label-free target stream order from the saved v3 command."""
    options = _command_options(run_dir)
    if str(_option(options, "model_comment", "")).upper() != "FLYWHEEL":
        return None
    profile_sha = str(_option(options, "flywheel_runtime_profile_sha256", "")).strip()
    if not profile_sha:
        return None
    domain = _option(options, "flywheel_target_domain", "")
    if not domain:
        return None
    profile = None
    try:
        profile = load_run_runtime_profile(
            run_dir,
            expected_sha=profile_sha.lower() or None,
            repo_root=REPO_ROOT,
        )
    except FileNotFoundError:
        profile_path = _option(options, "flywheel_runtime_profile", "")
        if profile_path:
            profile = load_runtime_profile(profile_path, repo_root=REPO_ROOT)
    if profile is not None:
        if profile.sha256 != profile_sha.lower():
            raise ValueError(
                f"Runtime profile SHA mismatch in {run_dir}: "
                f"command={profile_sha} actual={profile.sha256}"
            )
        command_interval = int(
            _option(
                options,
                "flywheel_stream_window_interval_hours",
                profile.stream_window_interval_hours,
            )
        )
        if command_interval != profile.stream_window_interval_hours:
            raise ValueError(
                f"Runtime interval mismatch in {run_dir}: "
                f"command={command_interval} profile={profile.stream_window_interval_hours}"
            )
        command_factor = int(
            _option(options, "flywheel_selection_factor", profile.selection_factor)
        )
        if command_factor != profile.selection_factor:
            raise ValueError(
                f"Runtime selection-factor mismatch in {run_dir}: "
                f"command={command_factor} profile={profile.selection_factor}"
            )
        command_policy = str(
            _option(options, "flywheel_selection_policy", "stream_interval")
        ).strip().lower()
        if command_policy != "stream_interval":
            raise ValueError(
                f"Target trace reconstruction requires stream_interval, got {command_policy!r}"
            )
        # The command may contain an absolute path from the original machine.
        # The immutable profile is authoritative after a result tree moves.
        root_path = profile.release_path
    else:
        root_path = _option(options, "root_path", "")
        if not root_path:
            return None
    interval_hours = (
        profile.stream_window_interval_hours
        if profile is not None
        else int(_option(options, "flywheel_stream_window_interval_hours", 6))
    )
    selection_policy = (
        "stream_interval"
        if profile is not None
        else _option(options, "flywheel_selection_policy", "stream_interval")
    )
    dataset = Dataset_Flywheel(
        root_path=root_path,
        flag="train",
        size=(
            int(_option(options, "seq_len", 576)),
            int(_option(options, "label_len", 0)),
            int(_option(options, "pred_len", 576)),
        ),
        flywheel_domain=domain,
        flywheel_period=_option(options, "flywheel_period", "P1"),
        flywheel_dataset_role="target",
        flywheel_balanced_test=False,
        flywheel_max_windows=int(_option(options, "flywheel_max_windows", 0)),
        flywheel_stream_window_interval_hours=int(interval_hours),
        flywheel_runtime_profile_sha256=profile_sha,
        flywheel_selection_policy=selection_policy,
    )
    return [str(int(value)) for value in dataset.sample_ids.tolist()]


def audit_trace(trace_rows, labels, method, expected_ids=None):
    matched = []
    missing_ids = []
    for row in trace_rows:
        sample_id = str(row["sample_id"])
        label = labels.get(sample_id)
        if label is None:
            missing_ids.append(sample_id)
            continue
        matched.append({**row, "true_label": int(label)})

    trace_ids = [str(row["sample_id"]) for row in trace_rows]
    expected_ids = None if expected_ids is None else [str(value) for value in expected_ids]
    expected_set = set(expected_ids or ())
    trace_set = set(trace_ids)
    order_matches = expected_ids is None or trace_ids == expected_ids
    set_matches = expected_ids is None or trace_set == expected_set
    join = {
        "trace_rows": len(trace_rows),
        "matched_rows": len(matched),
        "missing_rows": len(missing_ids),
        "missing_sample_ids": missing_ids[:20],
        "duplicate_sample_ids": len(trace_ids) - len(trace_set),
        "expected_rows": len(expected_ids) if expected_ids is not None else None,
        "expected_ids_set_sha256": (
            _ordered_id_hash(sorted(expected_set, key=lambda value: int(value)))
            if expected_ids is not None
            else None
        ),
        "trace_ids_ordered_sha256": _ordered_id_hash(trace_ids),
        "expected_order_matches": order_matches,
        "expected_set_matches": set_matches,
        "complete": (
            len(trace_rows) > 0
            and not missing_ids
            and (expected_ids is None or (order_matches and set_matches))
        ),
    }
    result = {
        "method": method,
        "applicable": method in FEEDBACK_METHODS,
        "status": "N/A" if method not in FEEDBACK_METHODS else "incomplete",
        "status_reason": (
            "method_not_feedback"
            if method not in FEEDBACK_METHODS
            else "pending_feedback_contract"
        ),
        "feedback_activity": (
            "not_applicable" if method not in FEEDBACK_METHODS else "unknown"
        ),
        "trace_join": join,
        "wfr_weighted": None,
        "efa": None,
        "top30_wfr_weighted": None,
        "low_weight_error_rate": None,
        "reliability_ece": None,
        "reliability_bins": [],
        "events": [],
    }
    for row in matched:
        eta = finite(row.get("eta"))
        q_base = row.get("q_base_top")
        post = row.get("post_update_top")
        source = row.get("source_state")
        result["events"].append(
            {
                **row,
                "q_base_correct": int(q_base == row["true_label"]) if q_base is not None else None,
                "post_update_correct": int(post == row["true_label"]) if post is not None else None,
                "source_correct": int(source == row["true_label"]) if source is not None else None,
                "eta": eta,
            }
        )

    if method not in FEEDBACK_METHODS:
        return result
    eta_values = [finite(row.get("eta")) for row in result["events"]]
    all_eta_zero = bool(eta_values) and all(
        value is not None and abs(float(value)) <= 1e-12
        for value in eta_values
    )
    result["feedback_activity"] = (
        "no_effective_updates" if all_eta_zero else "effective_updates"
    )
    weighted_rows = [row for row in result["events"] if finite(row.get("eta")) is not None and float(row["eta"]) > 0.0]
    if not weighted_rows or not join["complete"]:
        if not join["complete"]:
            result["status_reason"] = "trace_join_incomplete"
        elif all_eta_zero:
            result["status"] = "pass" if method in ZERO_FEEDBACK_ALLOWED_METHODS else "N/A"
            result["status_reason"] = (
                "zero_effective_feedback_allowed"
                if method in ZERO_FEEDBACK_ALLOWED_METHODS
                else "zero_feedback_mass"
            )
        else:
            result["status_reason"] = "no_positive_eta"
        return result
    total_weight = sum(float(row["eta"]) for row in weighted_rows)
    result["wfr_weighted"] = sum(
        float(row["eta"]) * int(not row["q_base_correct"])
        for row in weighted_rows
    ) / max(total_weight, 1e-12)
    step_rows = [
        row
        for row in result["events"]
        if finite(row.get("param_delta_norm")) is not None
        and float(row["param_delta_norm"]) > 0.0
    ]
    if step_rows:
        total_step = sum(float(row["param_delta_norm"]) for row in step_rows)
        result["step_weighted_wfr"] = sum(
            float(row["param_delta_norm"]) * int(not row["q_base_correct"])
            for row in step_rows
        ) / max(total_step, 1e-12)
    else:
        result["step_weighted_wfr"] = None
    result["efa"] = sum(
        float(row["eta"]) * int(bool(row["post_update_correct"]))
        for row in weighted_rows
    ) / max(total_weight, 1e-12)
    top_count = max(1, int(math.ceil(len(weighted_rows) * 0.30)))
    top_rows = sorted(weighted_rows, key=lambda row: float(row["eta"]), reverse=True)[:top_count]
    top_weight = sum(float(row["eta"]) for row in top_rows)
    result["top30_wfr_weighted"] = sum(
        float(row["eta"]) * int(not row["q_base_correct"])
        for row in top_rows
    ) / max(top_weight, 1e-12)
    low_cutoff = _quantile([float(row["eta"]) for row in weighted_rows], 0.30)
    low_rows = [row for row in weighted_rows if float(row["eta"]) <= low_cutoff]
    result["low_weight_error_rate"] = sum(
        int(not row["q_base_correct"]) for row in low_rows
    ) / max(len(low_rows), 1)

    bins = [[] for _ in range(5)]
    for row in result["events"]:
        reliability = finite(row.get("reliability"))
        if reliability is None:
            continue
        index = min(max(int(reliability * 5.0), 0), 4)
        bins[index].append(row)
    total_calibration = sum(len(values) for values in bins)
    ece = 0.0
    for index, values in enumerate(bins):
        mean_reliability = statistics.fmean(float(row["reliability"]) for row in values) if values else None
        accuracy = statistics.fmean(float(row["source_correct"]) for row in values) if values else None
        if values:
            ece += len(values) / max(total_calibration, 1) * abs(mean_reliability - accuracy)
        result["reliability_bins"].append(
            {
                "bin": index,
                "lower": index / 5.0,
                "upper": (index + 1) / 5.0,
                "count": len(values),
                "mean_reliability": mean_reliability,
                "source_state_accuracy": accuracy,
            }
        )
    result["reliability_ece"] = float(ece)
    nonempty_bins = sum(
        int(item["count"] > 0) for item in result["reliability_bins"]
    )
    result["reliability_bins_complete"] = (
        total_calibration >= RELIABILITY_MIN_EVENTS
        and nonempty_bins >= RELIABILITY_MIN_NONEMPTY_BINS
    )
    result["reliability_bin_contract"] = {
        "valid_event_count": total_calibration,
        "minimum_event_count": RELIABILITY_MIN_EVENTS,
        "nonempty_bin_count": nonempty_bins,
        "minimum_nonempty_bins": RELIABILITY_MIN_NONEMPTY_BINS,
    }
    result["status"] = "pass" if join["complete"] else "incomplete"
    result["status_reason"] = (
        "trace_join_complete_with_effective_feedback"
        if join["complete"]
        else "trace_join_incomplete"
    )
    return result


def _note_truth(note, labels):
    metadata = note.get("metadata", {})
    source_label = metadata.get("source_true_label")
    if source_label is not None:
        try:
            value = int(source_label)
            if value >= 0:
                return value
        except (TypeError, ValueError):
            pass
    return labels.get(str(note.get("sample_id", "")))


def audit_graph(graph_path, labels, method):
    is_graph_method = method in GRAPH_METHODS
    if not graph_path.is_file():
        return {
            "status": "not_applicable" if not is_graph_method else "missing",
            "status_reason": (
                "graph_not_required" if not is_graph_method else "graph_missing"
            ),
            "graph_present": False,
            "target_truth_join": {"matched_notes": 0, "missing_notes": 0},
            "target_relation_rule_f1": None,
            "target_support_edge_validity": None,
            "target_contradiction_edge_validity": None,
        }
    if graph_path.suffix == ".gz":
        with gzip.open(graph_path, "rt", encoding="utf-8") as file_obj:
            payload = json.load(file_obj)
    else:
        payload = json.loads(graph_path.read_text(encoding="utf-8"))
    graph = payload.get("graph", payload)
    archive = graph.get("audit_archive", {})
    target_notes = {
        note_id: note
        for note_id, note in archive.items()
        if str(note.get("domain", "")).startswith("target")
    }
    matched_notes = sum(_note_truth(note, labels) is not None for note in target_notes.values())
    missing_notes = len(target_notes) - matched_notes

    relation_truth = []
    relation_predicted = []
    for item in graph.get("relation_audit", []):
        left_domain = str(item.get("left_domain", ""))
        right_domain = str(item.get("right_domain", ""))
        if not (left_domain.startswith("target") or right_domain.startswith("target")):
            continue
        left = archive.get(item.get("left_note_id"), {})
        right = archive.get(item.get("right_note_id"), {})
        if _note_truth(left, labels) is None or _note_truth(right, labels) is None:
            continue
        for name in RELATION_NAMES:
            relation_truth.append(bool(item.get("rule", {}).get(name, False)))
            relation_predicted.append(bool(item.get("predicted", {}).get(name, False)))
    relation_rule_f1 = binary_f1(relation_truth, relation_predicted)

    support_valid = []
    contradiction_valid = []
    seen_edges = set()
    for left_id, neighbors in graph.get("edges", {}).items():
        for right_id, relations in neighbors.items():
            edge_key = tuple(sorted((str(left_id), str(right_id))))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            left = archive.get(left_id, {})
            right = archive.get(right_id, {})
            if not left or not right:
                continue
            if not (
                str(left.get("domain", "")).startswith("target")
                or str(right.get("domain", "")).startswith("target")
            ):
                continue
            left_truth = _note_truth(left, labels)
            right_truth = _note_truth(right, labels)
            if left_truth is None or right_truth is None:
                continue
            left_state = int(left.get("source_state", -1))
            right_state = int(right.get("source_state", -1))
            if finite(relations.get("support")) not in (None, 0.0):
                support_valid.append(
                    bool(left_truth == right_truth and left_truth == left_state == right_state)
                )
            if finite(relations.get("contradiction")) not in (None, 0.0):
                contradiction_valid.append(
                    bool(left_truth != right_truth or left_truth != left_state or right_truth != right_state)
                )
    target_join_complete = missing_notes == 0 and (
        not is_graph_method or matched_notes > 0
    )
    key_metrics = (
        f1_score(relation_truth, relation_predicted),
        sum(support_valid) / len(support_valid) if support_valid else None,
        sum(contradiction_valid) / len(contradiction_valid)
        if contradiction_valid
        else None,
    )
    metric_values = {
        "target_relation_rule_f1": key_metrics[0],
        "target_support_edge_validity": key_metrics[1],
        "target_contradiction_edge_validity": key_metrics[2],
    }
    required_metrics = list(
        GRAPH_REQUIRED_METRICS.get(
            method,
            DEFAULT_GRAPH_REQUIRED_METRICS,
        )
    )
    applicable_metrics = required_metrics
    if graph.get("memory_policy") == "m1_v5":
        # Empty edge categories carry no validity estimate in a causal M1 run.
        applicable_metrics = [name for name in required_metrics if metric_values.get(name) is not None]
    key_metrics_complete = (
        not is_graph_method
        or all(
            metric_values.get(name) is not None
            and math.isfinite(float(metric_values[name]))
            for name in applicable_metrics
        )
    )
    status_reason = "graph_audit_complete"
    if not target_join_complete:
        status_reason = "target_graph_truth_join_incomplete"
    elif not key_metrics_complete:
        status_reason = "required_graph_metric_missing"
    return {
        "status": (
            "pass"
            if target_join_complete and key_metrics_complete
            else "incomplete"
        ),
        "status_reason": status_reason,
        "graph_present": True,
        "target_truth_join": {
            "matched_notes": matched_notes,
            "missing_notes": missing_notes,
            "complete": target_join_complete,
        },
        "target_relation_rule_f1": key_metrics[0],
        "relation_rule_binary_f1": relation_rule_f1,
        "target_support_edge_validity": key_metrics[1],
        "target_contradiction_edge_validity": key_metrics[2],
        "support_edges_audited": len(support_valid),
        "contradiction_edges_audited": len(contradiction_valid),
        "key_metrics_complete": key_metrics_complete,
        "required_metrics": list(required_metrics),
        "method_contract_complete": True,
    }


def validate_acp_feedback_contract(
    method,
    adaptation,
    trace_result,
    trace_rows,
    expected_ids=None,
):
    """Check ACP feedback counts against the recorded target stream."""

    if method not in ZERO_FEEDBACK_ALLOWED_METHODS:
        return {
            "applicable": False,
            "status": "not_applicable",
            "activity": trace_result.get("feedback_activity", "not_applicable"),
            "events": adaptation.get("events"),
            "trace_rows": len(trace_rows),
            "expected_events": len(expected_ids) if expected_ids is not None else None,
            "effective_feedback_events": None,
        }
    expected_events = len(expected_ids) if expected_ids is not None else None
    policy_counts = adaptation.get("policy_counts") or {}
    adaptation_events = finite(adaptation.get("events"))
    prototype_update = finite(policy_counts.get("prototype_update"))
    suppressed = finite(policy_counts.get("suppressed"))
    feedback_mass = finite(adaptation.get("feedback_mass"))
    eta_values = [finite(row.get("eta")) for row in trace_rows]
    positive_count = sum(value is not None and value > 0 for value in eta_values)
    updated_count = sum(row.get("updated") is True for row in trace_rows)
    trace_mass = sum(value for value in eta_values if value is not None)
    counts_match = (
        expected_events is not None
        and adaptation_events is not None
        and int(adaptation_events) == expected_events
        and len(trace_rows) == expected_events
        and bool(trace_result.get("trace_join", {}).get("complete"))
    )
    passed = (
        counts_match
        and all(value is not None and value >= 0 for value in eta_values)
        and all(
            (row.get("updated") is True) == (eta > 0)
            for row, eta in zip(trace_rows, eta_values)
        )
        and prototype_update == positive_count == updated_count
        and suppressed == expected_events - positive_count
        and feedback_mass is not None
        and math.isclose(float(feedback_mass), trace_mass, rel_tol=1e-6, abs_tol=1e-6)
    )
    return {
        "applicable": True,
        "status": "pass" if passed else "incomplete",
        "activity": trace_result.get("feedback_activity", "unknown"),
        "events": adaptation.get("events"),
        "trace_rows": len(trace_rows),
        "expected_events": expected_events,
        "prototype_update": policy_counts.get("prototype_update"),
        "suppressed": policy_counts.get("suppressed"),
        "feedback_mass": feedback_mass,
        "effective_feedback_events": positive_count if passed else None,
        "counts_match": counts_match,
    }


def audit_run(run_dir, labels):
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    method = str(payload.get("method", run_dir.parts[-2]))
    protocol = str(payload.get("protocol", ""))
    adaptation = payload.get("adaptation") or {}
    guard_fired = bool((adaptation.get("corroboration_guard") or {}).get("fired"))
    trace_path = run_dir / "adaptation_trace.jsonl"
    trace_rows = read_trace(trace_path)
    expected_ids = expected_flywheel_trace_ids(run_dir)

    if guard_fired:
        feedback_mass = float(adaptation.get("feedback_mass", 0.0) or 0.0)
        guard_clean = (len(trace_rows) == 0 and abs(feedback_mass) <= 1e-12)
        trace_result = {
            "method": method,
            "applicable": method in FEEDBACK_METHODS,
            "status": "N/A" if guard_clean else "incomplete",
            "status_reason": "corroboration_guard_fired" if guard_clean else "guard_fired_with_nonzero_trace_or_mass",
            "feedback_activity": "guarded_zero_updates",
            "trace_join": {
                "trace_rows": len(trace_rows),
                "matched_rows": 0,
                "missing_rows": 0,
                "missing_sample_ids": [],
                "duplicate_sample_ids": 0,
                "expected_rows": len(expected_ids) if expected_ids is not None else None,
                "expected_ids_set_sha256": None,
                "trace_ids_ordered_sha256": _ordered_id_hash([]),
                "expected_order_matches": True,
                "expected_set_matches": True,
                "complete": guard_clean,
            },
            "wfr_weighted": None,
            "step_weighted_wfr": None,
            "efa": None,
            "top30_wfr_weighted": None,
            "low_weight_error_rate": None,
            "reliability_ece": None,
            "reliability_bins": [],
            "events": [],
        }
    else:
        trace_result = audit_trace(trace_rows, labels, method, expected_ids=expected_ids)

    runtime_protocol = None
    if expected_ids is not None:
        options = _command_options(run_dir)
        profile = load_run_runtime_profile(
            run_dir,
            expected_sha=_option(
                _command_options(run_dir),
                "flywheel_runtime_profile_sha256",
                "",
            ),
            repo_root=REPO_ROOT,
        )
        runtime_protocol = {
            "schema_version": "flywheel-runtime-v3",
            "profile": str(profile.path),
            "profile_sha256": profile.sha256,
            "profile_tag": profile.tag,
            "stream_window_interval_hours": profile.stream_window_interval_hours,
            "selection_factor": profile.selection_factor,
            "selection_policy": "stream_interval",
            "expert_channel_mode": profile.get("expert_channel_mode"),
            "target_test_resolution": profile.get("target_test_resolution"),
        }

    graph_path = find_graph_path(REPO_ROOT, run_dir)
    if guard_fired:
        graph_result = {
            "status": "N/A",
            "status_reason": "corroboration_guard_fired",
            "graph_present": graph_path.is_file(),
            "target_truth_join": {"matched_notes": 0, "missing_notes": 0, "complete": True},
            "target_relation_rule_f1": None,
            "target_support_edge_validity": None,
            "target_contradiction_edge_validity": None,
        }
    elif protocol == "dsteg_v8_head_replay":
        graph_result = {
            "status": "not_applicable",
            "status_reason": "head_replay_no_graph",
            "graph_present": False,
            "target_truth_join": {"matched_notes": 0, "missing_notes": 0, "complete": True},
            "target_relation_rule_f1": None,
            "target_support_edge_validity": None,
            "target_contradiction_edge_validity": None,
        }
    else:
        graph_result = audit_graph(graph_path, labels, method)

    status = trace_result["status"]
    status_reason = trace_result.get("status_reason", "trace_audit")
    if (
        not guard_fired
        and protocol != "dsteg_v8_head_replay"
        and method in GRAPH_METHODS
        and graph_result["status"] in {"missing", "incomplete"}
    ):
        status = "incomplete"
        status_reason = graph_result.get("status_reason", "graph_audit_incomplete")
    runtime = payload.get("runtime") or {}
    frozen_info = attach_runtime_cache_mode(
        payload.get("frozen_inference") or {},
        runtime,
    )
    if method in NO_FROZEN_INFERENCE_METHODS:
        frozen_cache_result = {
            "status": "not_applicable",
            "complete": True,
            "mode": "not_applicable",
            "reason": "method_does_not_use_frozen_inference",
        }
    else:
        expected_cache_roles = (
            ("source", "target")
            if method in {"dann", "cdan", "shot", "tent"}
            else ("default",)
        )
        frozen_cache_result = validate_frozen_inference_info(
            frozen_info,
            expected_roles=expected_cache_roles,
        )
    if not frozen_cache_result.get("complete", False):
        status = "incomplete"
        status_reason = "frozen_inference_contract_incomplete"

    adaptation = payload.get("adaptation") or {}
    feedback_contract = validate_acp_feedback_contract(
        method,
        adaptation,
        trace_result,
        trace_rows,
        expected_ids=expected_ids,
    )
    if method in ZERO_FEEDBACK_ALLOWED_METHODS:
        if feedback_contract["status"] != "pass":
            status = "incomplete"
            status_reason = "acp_feedback_contract_incomplete"
    audit_result = {
        "schema": "target_feedback_audit_v2",
        "method": method,
        "status": status,
        "status_reason": status_reason,
        "run_dir": str(run_dir),
        "runtime": runtime_protocol,
        "frozen_inference": frozen_cache_result,
        "feedback_activity": trace_result.get("feedback_activity", "not_applicable"),
        "feedback_contract": feedback_contract,
        "trace_path": str(trace_path),
        "graph_path": str(graph_path) if graph_path.is_file() else "",
        "events_path": str(run_dir / "target_feedback_events.csv"),
        "target_labels_used_only_offline": True,
        "trace": {key: value for key, value in trace_result.items() if key != "events"},
        "graph": graph_result,
        "wfr_weighted": trace_result["wfr_weighted"],
        "step_weighted_wfr": trace_result.get("step_weighted_wfr"),
        "efa": trace_result["efa"],
        "top30_wfr_weighted": trace_result["top30_wfr_weighted"],
        "low_weight_error_rate": trace_result["low_weight_error_rate"],
        "reliability_ece": trace_result["reliability_ece"],
        "reliability_bins": trace_result["reliability_bins"],
    }
    fields = (
        "step", "method", "sample_id", "source_state", "q_base_top",
        "prediction_top", "pre_update_top", "post_update_top", "eta",
        "reliability", "sufficiency", "updated", "true_label",
        "q_base_correct", "post_update_correct", "source_correct",
    )
    with (run_dir / "target_feedback_events.csv").open("w", newline="", encoding="utf-8-sig") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trace_result["events"])
    (run_dir / "target_feedback_audit.json").write_text(
        json.dumps(audit_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return audit_result, trace_result["events"]


def discover_run_dirs(input_root, dataset="flywheel"):
    input_root = Path(input_root)
    dataset = str(dataset).strip().lower()
    # The independent audit suite lives below ``audits/`` rather than one of
    # the four experiment groups.  It still produces the same metrics,
    # adaptation trace, and graph artifacts and must therefore go through the
    # exact same offline label join.  Keeping the path filter explicit avoids
    # accidentally auditing package copies or unrelated metrics files.
    groups = {
        "proposed",
        "feedback_controls",
        "adaptation_baselines",
        "ablation",
        "audits",
    }
    return sorted(
        path.parent
        for path in input_root.rglob("metrics.json")
        if path.relative_to(input_root).parts
        and path.relative_to(input_root).parts[0] in groups
        and dataset in path.relative_to(input_root).parts
    )


def write_aggregate(input_root, results, events):
    input_root = Path(input_root)
    all_events = input_root / "target_feedback_events.csv"
    fields = (
        "run_dir", "method", "step", "sample_id", "source_state", "q_base_top",
        "prediction_top", "pre_update_top", "post_update_top", "eta",
        "reliability", "sufficiency", "updated", "true_label",
        "q_base_correct", "post_update_correct", "source_correct",
    )
    with all_events.open("w", newline="", encoding="utf-8-sig") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for run_dir, run_events in events:
            for row in run_events:
                writer.writerow({"run_dir": str(run_dir), **row})
    summary = {
        "schema": "target_feedback_audit_v2",
        "run_count": len(results),
        "runs": results,
        "complete": all(
            item["trace"]["trace_join"]["complete"]
            and (item["status"] == "N/A" or item["status"] == "pass")
            for item in results
        ),
    }
    (input_root / "target_feedback_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", default="")
    parser.add_argument("--label_command_dir", default="")
    parser.add_argument("--input_root", default="")
    parser.add_argument("--release", default="")
    parser.add_argument("--label_path", default="evaluation/window_labels.csv")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if not args.run_dir and not args.input_root:
        parser.error("one of --run_dir or --input_root is required")
    repo = Path(__file__).resolve().parents[2]
    audit_dataset = os.getenv("DSTEG_AUDIT_DATASET", "pu").strip().lower()
    if audit_dataset not in {"cwru", "pu", "flywheel"}:
        raise ValueError(f"Unsupported DSTEG_AUDIT_DATASET: {audit_dataset}")
    release = (repo / args.release).resolve()
    label_path = Path(args.label_path)
    if not label_path.is_absolute():
        label_path = release / label_path
    labels = read_labels(label_path) if audit_dataset == "flywheel" else {}
    label_cmd_dir = Path(args.label_command_dir).resolve() if args.label_command_dir else None
    if args.run_dir:
        run_dirs = [Path(args.run_dir).resolve()]
        cmd_source = label_cmd_dir or run_dirs[0]
        try:
            run_options = _command_options(cmd_source)
        except FileNotFoundError:
            run_options = {}
        model_comment = str(_option(run_options, "model_comment", "")).upper()
        if model_comment == "FLYWHEEL" or any(
            "flywheel" in part.lower() for part in run_dirs[0].parts
        ):
            audit_dataset = "flywheel"
            labels = read_labels(label_path)
        elif model_comment in {"CWRU", "PU"}:
            audit_dataset = model_comment.lower()
            labels = {}
    else:
        run_dirs = discover_run_dirs(
            (repo / args.input_root).resolve(),
            audit_dataset,
        )
    results = []
    aggregate_events = []
    for run_dir in run_dirs:
        run_labels = labels
        if not run_labels and audit_dataset != "flywheel":
            run_labels = target_labels_from_command(label_cmd_dir or run_dir)
        result, run_events = audit_run(run_dir, run_labels)
        results.append(result)
        aggregate_events.append((run_dir, run_events))
        print(
            f"[target-audit] {run_dir} method={result['method']} "
            f"status={result['status']} reason={result['status_reason']} "
            f"wfr={result['wfr_weighted']} efa={result['efa']}",
            flush=True,
        )
    if args.input_root:
        write_aggregate((repo / args.input_root).resolve(), results, aggregate_events)
    complete = all(
        item["trace"]["trace_join"]["complete"]
        and (item["status"] in {"N/A", "pass"})
        for item in results
    )
    if args.strict and not complete:
        raise SystemExit("Target feedback audit is incomplete")


if __name__ == "__main__":
    main()
