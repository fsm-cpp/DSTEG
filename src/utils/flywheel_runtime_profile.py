"""Single-source runtime protocol for the FLYWHEEL v3 experiments.

The published NPZ files keep their six-hour window index.  This module only
describes the deterministic runtime view of that index; it never changes the
released CSV/NPZ files and it deliberately does not contain release-specific
window counts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path


SCHEMA_VERSION = "flywheel-runtime-v3"
DEFAULT_PROFILE_RELATIVE = Path("configs") / "flywheel_runtime_v3.json"
BASE_GRID_SECONDS = 300
BASE_WINDOW_STEPS = 576
BASE_WINDOW_STEP_STEPS = 72
VALID_INTERVAL_HOURS = (6, 12, 18, 24)
EXPERT_CHANNEL_MODES = ("all12", "physical4")
SOURCE_PROVIDERS = ("gmm_physical", "random_forest_physical")
SOURCE_DESCRIPTOR_PROFILES = (
    "flywheel",
    "flywheel_source_v2_1",
    "flywheel_source_v2_1_full",
)
RUNTIME_PROFILE_SNAPSHOT_NAME = "runtime_profile.normalized.json"
RUNTIME_PROFILE_SHA_NAME = "runtime_profile.sha256"
FROZEN_INFERENCE_CACHE_MODES = ("off", "run_local", "shared")
DEFAULT_EXECUTION = {
    "frozen_inference_cache": "off",
    "frozen_inference_batch_size": 12,
    "frozen_inference_dtype": "float32",
    "inference_cache_budget_gib": 4,
    "reuse_completed": True,
    "deduplicate_identical_runs": True,
}


def _canonical_json(values):
    return json.dumps(
        values,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_ids(values, *, sort_values=False):
    normalized = [str(int(value)) for value in values]
    if sort_values:
        normalized.sort(key=lambda item: (int(item), item))
    payload = ("\n".join(normalized) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def default_profile_path(repo_root=None):
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    return (root / DEFAULT_PROFILE_RELATIVE).resolve()


def _resolve_path(value, base):
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _positive_int(values, key):
    try:
        result = int(values[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"FLYWHEEL runtime profile field {key!r} must be an integer") from exc
    if result <= 0:
        raise ValueError(f"FLYWHEEL runtime profile field {key!r} must be positive")
    return result


def mark_explicit_cli_options(args, argv=None):
    """Record which CLI options were actually supplied by the operator.

    Profile-derived argparse defaults must not be mistaken for explicit
    overrides.  Matrix commands pass the derived values deliberately, so the
    resolver can reject a stale or contradictory command line immediately.
    """

    values = list(sys.argv[1:] if argv is None else argv)
    options = set()
    for value in values:
        value = str(value)
        if value.startswith("--"):
            options.add(value[2:].split("=", 1)[0])
    setattr(args, "_explicit_cli_options", frozenset(options))
    return args


@dataclass(frozen=True)
class FlywheelRuntimeProfile:
    """Validated, immutable interpretation of one runtime profile."""

    path: Path
    values: dict
    normalized_json: str
    sha256: str
    tag: str
    repo_root: Path
    release_path: Path
    release_manifest_path: Path
    grid_seconds: int
    window_steps: int
    base_window_step_steps: int
    base_interval_hours: int
    stream_window_interval_hours: int
    selection_factor: int

    def __getitem__(self, key):
        return self.values[key]

    def get(self, key, default=None):
        return self.values.get(key, default)

    def execution_config(self):
        """Return the validated execution knobs with backward-compatible defaults.

        Older profile snapshots predate the optional frozen-inference layer.
        They remain readable and safely resolve to ``off`` rather than silently
        changing their numerical execution path.
        """

        values = dict(DEFAULT_EXECUTION)
        raw = self.values.get("execution", {})
        if isinstance(raw, dict):
            values.update(copy.deepcopy(raw))
        return values

    def as_dict(self):
        return copy.deepcopy(self.values)

    def selection_policy(self, role, split, purpose="main", balanced_test=True):
        role = str(role).strip().lower()
        split = str(split).strip().lower()
        purpose = str(purpose).strip().lower()
        if role not in {"source", "target"}:
            raise ValueError(f"Unsupported FLYWHEEL dataset role: {role!r}")
        if split not in {"train", "val", "test", "validation"}:
            raise ValueError(f"Unsupported FLYWHEEL split: {split!r}")
        split = "val" if split == "validation" else split
        if purpose == "source_hypothesis":
            if role != "source":
                raise ValueError("source_hypothesis purpose requires source data")
            return "full_release"
        if (
            role == "target"
            and split == "test"
            and bool(balanced_test)
            and self.get("target_test_resolution") == "frozen_manifest_v002"
        ):
            return "frozen_manifest_v002"
        return "stream_interval"


def load_runtime_profile(profile_path=None, repo_root=None):
    """Load and validate a v3 profile, deriving base interval from release metadata."""

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    root = root.resolve()
    path = default_profile_path(root) if not profile_path else _resolve_path(profile_path, root)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid FLYWHEEL runtime profile JSON: {path}") from exc
    if not isinstance(values, dict):
        raise ValueError("FLYWHEEL runtime profile must be a JSON object")
    values = copy.deepcopy(values)
    if values.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported FLYWHEEL runtime profile schema: {values.get('schema_version')!r}"
        )

    interval = values.get("stream_window_interval_hours")
    if isinstance(interval, bool) or not isinstance(interval, int):
        raise ValueError("stream_window_interval_hours must be an integer")
    if interval not in VALID_INTERVAL_HOURS:
        raise ValueError(
            "stream_window_interval_hours must be one of "
            f"{VALID_INTERVAL_HOURS}, got {interval!r}"
        )
    expert_mode = str(values.get("expert_channel_mode", "")).strip().lower()
    if expert_mode not in EXPERT_CHANNEL_MODES:
        raise ValueError(f"Unsupported expert_channel_mode: {expert_mode!r}")
    values["expert_channel_mode"] = expert_mode
    source_batch = _positive_int(values, "source_batch_size")
    target_batch = _positive_int(values, "target_feedback_batch_size")
    if target_batch != 1:
        raise ValueError("target_feedback_batch_size must remain 1 for the FLYWHEEL protocol")
    provider = str(values.get("source_provider", "")).strip().lower()
    if provider not in SOURCE_PROVIDERS:
        raise ValueError(f"Unsupported FLYWHEEL source_provider: {provider!r}")
    values["source_provider"] = provider
    descriptor = str(values.get("source_descriptor_profile", "")).strip().lower()
    if descriptor not in SOURCE_DESCRIPTOR_PROFILES:
        raise ValueError(f"Unsupported source_descriptor_profile: {descriptor!r}")
    values["source_descriptor_profile"] = descriptor
    resolution = str(values.get("source_hypothesis_resolution", "")).strip().lower()
    if resolution != "full_release":
        raise ValueError("source_hypothesis_resolution must be full_release")
    test_resolution = str(values.get("target_test_resolution", "")).strip().lower()
    if test_resolution != "frozen_manifest_v002":
        raise ValueError("target_test_resolution must be frozen_manifest_v002")

    raw_execution = values.get("execution", {})
    if raw_execution is None:
        raw_execution = {}
    if not isinstance(raw_execution, dict):
        raise ValueError("execution must be a JSON object when provided")
    execution = dict(DEFAULT_EXECUTION)
    execution.update(copy.deepcopy(raw_execution))
    cache_mode = str(execution.get("frozen_inference_cache", "off")).strip().lower()
    if cache_mode not in FROZEN_INFERENCE_CACHE_MODES:
        raise ValueError(
            "execution.frozen_inference_cache must be one of "
            f"{FROZEN_INFERENCE_CACHE_MODES}, got {cache_mode!r}"
        )
    execution["frozen_inference_cache"] = cache_mode
    try:
        frozen_batch = int(execution.get("frozen_inference_batch_size", 12))
    except (TypeError, ValueError) as exc:
        raise ValueError("execution.frozen_inference_batch_size must be positive") from exc
    if frozen_batch <= 0:
        raise ValueError("execution.frozen_inference_batch_size must be positive")
    execution["frozen_inference_batch_size"] = frozen_batch
    dtype = str(execution.get("frozen_inference_dtype", "float32")).strip().lower()
    if dtype != "float32":
        raise ValueError("execution.frozen_inference_dtype must remain float32")
    execution["frozen_inference_dtype"] = dtype
    try:
        budget = float(execution.get("inference_cache_budget_gib", 4))
    except (TypeError, ValueError) as exc:
        raise ValueError("execution.inference_cache_budget_gib must be positive") from exc
    if budget <= 0:
        raise ValueError("execution.inference_cache_budget_gib must be positive")
    execution["inference_cache_budget_gib"] = budget
    for key in ("reuse_completed", "deduplicate_identical_runs"):
        if not isinstance(execution.get(key), bool):
            raise ValueError(f"execution.{key} must be boolean")
    # Store the normalized execution block when the profile declares it.  Do
    # not inject it into legacy snapshots, so their SHA and audit identity stay
    # stable while ``execution_config`` still supplies safe defaults.
    if "execution" in values:
        values["execution"] = execution

    release_path = _resolve_path(values.get("release", ""), root)
    release_manifest_path = release_path / "release_manifest.json"
    if not release_manifest_path.is_file():
        raise FileNotFoundError(release_manifest_path)
    try:
        release_manifest = json.loads(
            release_manifest_path.read_text(encoding="utf-8")
        )
        sampling = release_manifest["sampling"]
        grid_seconds = int(sampling["grid_seconds"])
        window_steps = int(sampling["window_steps"])
        base_window_step_steps = int(sampling["window_step_steps"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Invalid FLYWHEEL release sampling metadata: {release_manifest_path}"
        ) from exc
    if grid_seconds != BASE_GRID_SECONDS:
        raise ValueError(
            f"FLYWHEEL release grid_seconds must be {BASE_GRID_SECONDS}, got {grid_seconds}"
        )
    if window_steps != BASE_WINDOW_STEPS:
        raise ValueError(
            f"FLYWHEEL release window_steps must be {BASE_WINDOW_STEPS}, got {window_steps}"
        )
    if base_window_step_steps <= 0:
        raise ValueError("FLYWHEEL release window_step_steps must be positive")
    base_interval_seconds = base_window_step_steps * grid_seconds
    if base_interval_seconds % 3600:
        raise ValueError("FLYWHEEL release base window interval is not an exact hour count")
    base_interval_hours = base_interval_seconds // 3600
    if base_interval_hours <= 0:
        raise ValueError("FLYWHEEL release base window interval must be positive")
    requested_steps = interval * 3600 // grid_seconds
    if requested_steps * grid_seconds != interval * 3600:
        raise ValueError("FLYWHEEL requested interval is not representable on the grid")
    if requested_steps % base_window_step_steps != 0:
        raise ValueError(
            "stream_window_interval_hours must be an integer multiple of the release "
            f"base interval ({base_interval_hours} hours)"
        )
    selection_factor = requested_steps // base_window_step_steps
    if selection_factor < 1:
        raise ValueError("FLYWHEEL selection factor must be at least one")

    # Hash only the normalized JSON, so whitespace and key order cannot make a
    # semantically identical profile select a different cache namespace.
    normalized_json = _canonical_json(values)
    sha256 = _sha256_text(normalized_json)
    tag = (
        f"{SCHEMA_VERSION.replace('-', '_')}_"
        f"{interval}h_{expert_mode}_{sha256[:8]}"
    )
    return FlywheelRuntimeProfile(
        path=path,
        values=values,
        normalized_json=normalized_json,
        sha256=sha256,
        tag=tag,
        repo_root=root,
        release_path=release_path,
        release_manifest_path=release_manifest_path,
        grid_seconds=grid_seconds,
        window_steps=window_steps,
        base_window_step_steps=base_window_step_steps,
        base_interval_hours=base_interval_hours,
        stream_window_interval_hours=interval,
        selection_factor=selection_factor,
    )


def write_runtime_profile_snapshot(output_dir, profile):
    """Write an immutable, portable copy of ``profile`` into ``output_dir``.

    The normalized JSON intentionally keeps repository-relative release paths;
    no machine-specific absolute profile path is serialized.  Reusing an
    output directory with a different protocol is rejected before a run can
    overwrite any result.
    """

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / RUNTIME_PROFILE_SNAPSHOT_NAME
    sha_path = output_dir / RUNTIME_PROFILE_SHA_NAME
    normalized = profile.normalized_json
    if json_path.exists():
        existing = json_path.read_text(encoding="utf-8").strip()
        if existing != normalized:
            raise ValueError(
                "Runtime profile snapshot conflict: "
                f"{json_path} already belongs to a different profile"
            )
    else:
        json_path.write_text(normalized + "\n", encoding="utf-8")
    if sha_path.exists():
        existing_sha = sha_path.read_text(encoding="utf-8").strip().lower()
        if existing_sha != profile.sha256:
            raise ValueError(
                "Runtime profile SHA snapshot conflict: "
                f"{sha_path} expected={profile.sha256} actual={existing_sha}"
            )
    else:
        sha_path.write_text(profile.sha256 + "\n", encoding="utf-8")
    return json_path


def _profile_path_from_command(run_dir):
    command_path = Path(run_dir) / "command.txt"
    if not command_path.is_file():
        return None
    raw = command_path.read_text(encoding="utf-8").strip()
    match = re.search(
        r"--flywheel_runtime_profile(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|([^\s]+))",
        raw,
    )
    if not match:
        return None
    return next((value for value in match.groups() if value), None)


def load_run_runtime_profile(run_dir, expected_sha=None, repo_root=None):
    """Load a run's profile from its snapshot, then parent snapshot, then legacy command.

    A copied result directory remains auditable as long as its repository and
    release are present; the old absolute path in ``command.txt`` is only a
    compatibility fallback for pre-snapshot results.
    """

    run_dir = Path(run_dir).resolve()
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    expected = str(expected_sha or "").strip().lower()
    candidates = []
    for parent in (run_dir, *run_dir.parents):
        candidate = parent / RUNTIME_PROFILE_SNAPSHOT_NAME
        if candidate.is_file() and candidate not in candidates:
            candidates.append(candidate)
    profile = None
    selected_path = None
    for candidate in candidates:
        profile = load_runtime_profile(candidate, repo_root=root)
        selected_path = candidate
        break
    if profile is None:
        legacy_path = _profile_path_from_command(run_dir)
        if not legacy_path:
            raise FileNotFoundError(
                f"No FLYWHEEL runtime profile snapshot or legacy command profile in {run_dir}"
            )
        profile = load_runtime_profile(legacy_path, repo_root=root)
        selected_path = profile.path

    sidecar = selected_path.with_name(RUNTIME_PROFILE_SHA_NAME)
    if sidecar.is_file():
        sidecar_sha = sidecar.read_text(encoding="utf-8").strip().lower()
        if sidecar_sha != profile.sha256:
            raise ValueError(
                f"Runtime profile SHA sidecar mismatch in {sidecar}: "
                f"sidecar={sidecar_sha} profile={profile.sha256}"
            )
    if expected and expected != profile.sha256:
        raise ValueError(
            f"Runtime profile SHA mismatch in {run_dir}: "
            f"expected={expected} actual={profile.sha256}"
        )
    return profile


def resolve_runtime_profile(args, repo_root=None, *, required=False):
    """Resolve a profile for an argparse namespace and apply derived values.

    CWRU/PU are intentionally returned unchanged.  For legacy FLYWHEEL
    namespaces without a profile argument, the checked-in v3 profile is used
    unless ``required`` is true and the path is absent.
    """

    if str(getattr(args, "model_comment", "")).upper() != "FLYWHEEL":
        return None
    profile_path = getattr(args, "flywheel_runtime_profile", None)
    if required and not str(profile_path or "").strip():
        raise ValueError("FLYWHEEL formal runs require --flywheel_runtime_profile")
    profile = load_runtime_profile(profile_path, repo_root=repo_root)
    expected_sha = str(
        getattr(args, "flywheel_runtime_profile_sha256", "") or ""
    ).strip().lower()
    if expected_sha and expected_sha != profile.sha256:
        raise ValueError(
            "flywheel_runtime_profile_sha256 does not match the profile: "
            f"expected={expected_sha} actual={profile.sha256}"
        )

    explicit_options = getattr(args, "_explicit_cli_options", None)
    if explicit_options is not None:
        explicit_options = set(explicit_options)

    def explicitly_supplied(name):
        return explicit_options is not None and name in explicit_options

    def check_explicit(name, expected, *, normalize=None):
        if not explicitly_supplied(name):
            return
        actual = getattr(args, name, None)
        left = normalize(actual) if normalize is not None else actual
        right = normalize(expected) if normalize is not None else expected
        if left != right:
            raise ValueError(
                f"FLYWHEEL CLI option --{name} conflicts with runtime profile: "
                f"command={actual!r} profile={expected!r}"
            )

    def normalize_manifest(value):
        path = Path(str(value))
        if not path.is_absolute():
            path = profile.release_path / path
        return str(path.resolve()).lower()

    def set_value(name, value):
        setattr(args, name, value)

    profile_values = profile.as_dict()
    check_explicit(
        "batch_size",
        int(profile.get("source_batch_size")),
    )
    check_explicit(
        "flywheel_test_manifest",
        profile.get("test_manifest"),
        normalize=normalize_manifest,
    )
    check_explicit(
        "flywheel_stream_window_interval_hours",
        profile.stream_window_interval_hours,
    )
    check_explicit("flywheel_selection_factor", profile.selection_factor)
    check_explicit(
        "flywheel_expert_channels",
        profile.get("expert_channel_mode"),
    )
    check_explicit(
        "flywheel_target_feedback_batch_size",
        int(profile.get("target_feedback_batch_size")),
    )
    check_explicit(
        "flywheel_source_hypothesis_resolution",
        profile.get("source_hypothesis_resolution"),
    )
    check_explicit(
        "flywheel_target_test_resolution",
        profile.get("target_test_resolution"),
    )
    check_explicit("flywheel_runtime_profile_tag", profile.tag)
    execution = profile.execution_config()
    check_explicit(
        "flywheel_frozen_inference_cache",
        execution["frozen_inference_cache"],
    )
    check_explicit(
        "flywheel_frozen_inference_batch_size",
        int(execution["frozen_inference_batch_size"]),
    )
    check_explicit(
        "flywheel_frozen_inference_dtype",
        execution["frozen_inference_dtype"],
    )
    check_explicit(
        "flywheel_inference_cache_budget_gib",
        float(execution["inference_cache_budget_gib"]),
    )
    if explicitly_supplied("flywheel_selection_policy"):
        check_explicit("flywheel_selection_policy", "stream_interval")

    is_gmm_hs = str(getattr(args, "method", "")).strip().lower() == "gmm_hs"
    source_only_comparison = is_gmm_hs and bool(
        int(getattr(args, "source_hypothesis_only", 0) or 0)
    )
    provider_was_explicit = explicitly_supplied("source_hypothesis_provider")
    descriptor_was_explicit = explicitly_supplied(
        "flywheel_source_descriptor_profile"
    )
    if is_gmm_hs and provider_was_explicit:
        # The independent source-only comparison intentionally reuses the
        # gmm_hs entrypoint while selecting RF/GMM provider variants.
        provider = str(getattr(args, "source_hypothesis_provider", "")).strip().lower()
    else:
        provider = "gmm_physical" if is_gmm_hs else profile.get("source_provider")
        check_explicit("source_hypothesis_provider", provider)
    if is_gmm_hs and descriptor_was_explicit:
        descriptor = str(
            getattr(args, "flywheel_source_descriptor_profile", "")
        ).strip().lower()
    else:
        descriptor = "flywheel" if is_gmm_hs else profile.get(
            "source_descriptor_profile"
        )
        check_explicit("flywheel_source_descriptor_profile", descriptor)

    if not source_only_comparison:
        check_explicit(
            "flywheel_source_recent_steps",
            int(profile.get("source_recent_steps", 144)),
        )
        check_explicit(
            "flywheel_source_extrema_threshold",
            float(profile.get("source_extrema_threshold", 1.0)),
        )
    if provider == "random_forest_physical":
        for name, expected in (
            ("source_rf_n_estimators", int(profile.get("rf_n_estimators", 200))),
            ("source_rf_max_depth", int(profile.get("rf_max_depth", 0))),
            ("source_rf_min_samples_leaf", int(profile.get("rf_min_samples_leaf", 2))),
            ("source_rf_max_features", profile.get("rf_max_features", "sqrt")),
            ("source_rf_criterion", profile.get("rf_criterion", "gini")),
            ("source_rf_n_jobs", int(profile.get("rf_n_jobs", -1))),
        ):
            if not source_only_comparison:
                check_explicit(name, expected)

    set_value("flywheel_runtime_profile", str(profile.path))
    set_value("flywheel_runtime_profile_sha256", profile.sha256)
    set_value("flywheel_runtime_profile_tag", profile.tag)
    set_value("flywheel_stream_window_interval_hours", profile.stream_window_interval_hours)
    set_value("flywheel_selection_factor", profile.selection_factor)
    set_value("flywheel_expert_channels", profile.get("expert_channel_mode"))
    set_value("flywheel_source_hypothesis_resolution", profile.get("source_hypothesis_resolution"))
    set_value("flywheel_target_test_resolution", profile.get("target_test_resolution"))
    set_value("batch_size", int(profile.get("source_batch_size")))
    set_value("flywheel_target_feedback_batch_size", int(profile.get("target_feedback_batch_size")))
    set_value("flywheel_release_root", str(profile.release_path))
    set_value("flywheel_test_manifest", profile.get("test_manifest"))
    set_value(
        "flywheel_source_descriptor_profile",
        descriptor,
    )
    set_value(
        "flywheel_source_recent_steps",
        (
            int(getattr(args, "flywheel_source_recent_steps"))
            if source_only_comparison
            and explicitly_supplied("flywheel_source_recent_steps")
            else int(profile.get("source_recent_steps", 144))
        ),
    )
    set_value(
        "flywheel_source_extrema_threshold",
        (
            float(getattr(args, "flywheel_source_extrema_threshold"))
            if source_only_comparison
            and explicitly_supplied("flywheel_source_extrema_threshold")
            else float(profile.get("source_extrema_threshold", 1.0))
        ),
    )
    set_value(
        "source_hypothesis_provider",
        provider,
    )
    for name, expected in (
        ("source_rf_n_estimators", int(profile.get("rf_n_estimators", 200))),
        ("source_rf_max_depth", int(profile.get("rf_max_depth", 0))),
        ("source_rf_min_samples_leaf", int(profile.get("rf_min_samples_leaf", 2))),
        ("source_rf_max_features", profile.get("rf_max_features", "sqrt")),
        ("source_rf_criterion", profile.get("rf_criterion", "gini")),
        ("source_rf_n_jobs", int(profile.get("rf_n_jobs", -1))),
    ):
        set_value(
            name,
            getattr(args, name)
            if source_only_comparison and explicitly_supplied(name)
            else expected,
        )
    set_value("flywheel_runtime_profile_values", profile_values)
    set_value("flywheel_frozen_inference_cache", execution["frozen_inference_cache"])
    set_value("flywheel_frozen_inference_batch_size", int(execution["frozen_inference_batch_size"]))
    set_value("flywheel_frozen_inference_dtype", execution["frozen_inference_dtype"])
    set_value("flywheel_inference_cache_budget_gib", float(execution["inference_cache_budget_gib"]))
    set_value("flywheel_reuse_completed", bool(execution["reuse_completed"]))
    set_value("flywheel_deduplicate_identical_runs", bool(execution["deduplicate_identical_runs"]))
    # The loader uses one policy for the runtime stream; source-hypothesis and
    # frozen-test exceptions are selected from the purpose/role in the factory.
    set_value("flywheel_selection_policy", "stream_interval")
    return profile


def selection_policy_for(*, profile, role, split, purpose="main", balanced_test=True):
    if profile is None:
        return "full_release"
    return profile.selection_policy(role, split, purpose, balanced_test)


def build_selection_audit(
    *,
    candidate_ids,
    selected_ids,
    candidate_count,
    selected_count,
    selection_policy,
    requested_interval_hours,
    base_interval_hours,
    selection_factor,
    candidate_stream_indices=None,
    selected_stream_indices=None,
    max_windows=0,
    interval_selected_count=None,
):
    """Create one consistent, JSON-safe window-selection audit."""

    candidate_ids = [int(value) for value in candidate_ids]
    selected_ids = [int(value) for value in selected_ids]
    candidate_stream_indices = (
        [] if candidate_stream_indices is None else [int(value) for value in candidate_stream_indices]
    )
    selected_stream_indices = (
        [] if selected_stream_indices is None else [int(value) for value in selected_stream_indices]
    )
    policy = str(selection_policy)
    interval_steps = None
    applied_interval_hours = None
    applied_interval_steps = None
    if policy == "stream_interval":
        interval_steps = int(round(float(requested_interval_hours) * 3600 / BASE_GRID_SECONDS))
        applied_interval_steps = interval_steps
        applied_interval_hours = int(requested_interval_hours)
    elif policy == "full_release":
        applied_interval_steps = int(round(float(base_interval_hours) * 3600 / BASE_GRID_SECONDS))
        applied_interval_hours = int(base_interval_hours)
    audit = {
        "base_interval_hours": int(base_interval_hours),
        "requested_interval_hours": int(requested_interval_hours),
        "requested_interval_steps": (
            int(round(float(requested_interval_hours) * 3600 / BASE_GRID_SECONDS))
        ),
        "applied_interval_hours": applied_interval_hours,
        "applied_interval_steps": applied_interval_steps,
        "selection_factor": int(selection_factor),
        "candidate_count": int(candidate_count),
        "interval_selected_count": int(
            selected_count
            if interval_selected_count is None
            else interval_selected_count
        ),
        "selected_count": int(selected_count),
        "selection_policy": policy,
        "subsampling_applied": bool(policy == "stream_interval" and int(selection_factor) > 1),
        "max_windows": int(max_windows or 0),
        "selected_ids_set_sha256": _hash_ids(selected_ids, sort_values=True),
        "selected_ids_ordered_sha256": _hash_ids(selected_ids, sort_values=False),
        # Compatibility alias retained for older audit readers.
        "selected_ids_sha256": _hash_ids(selected_ids, sort_values=True),
        "candidate_stream_count": len(set(candidate_stream_indices)) if candidate_stream_indices else None,
        "selected_stream_count": len(set(selected_stream_indices)) if selected_stream_indices else None,
    }
    return audit


def profile_output_tag(profile):
    return profile.tag if profile is not None else "legacy"


__all__ = [
    "BASE_GRID_SECONDS",
    "BASE_WINDOW_STEPS",
    "BASE_WINDOW_STEP_STEPS",
    "FlywheelRuntimeProfile",
    "build_selection_audit",
    "default_profile_path",
    "load_runtime_profile",
    "mark_explicit_cli_options",
    "profile_output_tag",
    "load_run_runtime_profile",
    "resolve_runtime_profile",
    "selection_policy_for",
    "write_runtime_profile_snapshot",
]
