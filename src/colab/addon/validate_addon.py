"""Pre-run and post-run gate validator for r20261214_v5_addon."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.addon.addon_config import (
    ADDON_DATA_VERSION,
    ADDON_RELEASE_ID,
    PARENT_V5_RELEASE_ID,
    atomic_write_json,
    build_addon_jobs,
    sha256_file,
)
from colab.addon.run_addon_jobs import is_addon_job_complete, read_frozen_addon_manifest

ADDON_NOTEBOOKS = ("run_addon.ipynb", "run_addon_one_cell.ipynb")
ADDON_ARTIFACTS = (
    "requirements_colab.txt",
    "env_reference_windows.txt",
    "SDALR_README.md",
    "splits.csv",
    "splits_summary.json",
    "target_orders.json",
    "target_orders.sha256",
    "addon_jobs.csv",
    "addon_jobs.sha256",
    "addon_jobs_expected_summary.json",
    "src_bundle.tar.gz",
    "src_bundle.tar.gz.sha256",
    "colab/run_addon.ipynb",
    "colab/run_addon_one_cell.ipynb",
    "wheels/momentfm-0.1.5-py3-none-any.whl",
)

V5_CACHE_SENSITIVE_FILES = (
    "colab/run_sdalr.py",
    "colab/sdalr_core.py",
    "colab/protocol_config.py",
    "data_provider/data_factory.py",
    "data_provider/data_loader.py",
    "models/MomentHierarchical.py",
    "run_dsteg.py",
    "utils/diagnostic_hypothesis.py",
    "utils/dsteg_event.py",
    "utils/evidence_feature_encoder.py",
    "utils/flywheel_runtime_profile.py",
    "utils/reconstruction_objective.py",
    "utils/source_component_cache.py",
)


def _nb_cells(nb: dict) -> list[tuple[str, str]]:
    out = []
    for c in nb["cells"]:
        lines = "".join(c["source"]).splitlines()
        first = next((i for i, l in enumerate(lines) if l.strip()), len(lines))
        last = next((i for i, l in enumerate(reversed(lines)) if l.strip()), 0)
        out.append((c["cell_type"], "\n".join(lines[first : len(lines) - last])))
    return out


def validate_release(
    *,
    release_dir: Path,
    inputs_manifest: Path | None = None,
    v5_completed_dir: Path | None = None,
    v5_artifacts_dir: Path | None = None,
    addon_completed_dir: Path | None = None,
    pre_run_only: bool = False,
    verify_launchers: bool = False,
) -> dict:
    errors: list[str] = []
    manifest = json.loads((release_dir / "release_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("release_id"), manifest.get("parent_release_id"), manifest.get("data_version")) != (
        ADDON_RELEASE_ID, PARENT_V5_RELEASE_ID, ADDON_DATA_VERSION,
    ):
        errors.append("Manifest release/parent/data version mismatch")

    hashes = manifest.get("artifact_sha256") or {}
    if set(hashes) != set(ADDON_ARTIFACTS):
        errors.append("Unexpected artifact set in release_manifest.json")

    src = release_dir / "src"
    for name in ADDON_ARTIFACTS:
        p = (src if name.startswith("colab/") else release_dir) / name
        if not p.is_file() or sha256_file(p) != hashes.get(name):
            errors.append(f"Artifact checksum mismatch or missing: {name}")

    if inputs_manifest is not None and sha256_file(inputs_manifest) != manifest.get("inputs_manifest_sha256"):
        errors.append("External inputs_manifest.json SHA256 mismatch")

    # Verify v5 cache-sensitive files match manifest's recorded v5 SHA256s
    v5_hashes = manifest.get("v5_cache_sensitive_sha256") or {}
    if set(v5_hashes) != set(V5_CACHE_SENSITIVE_FILES):
        errors.append("Missing v5_cache_sensitive_sha256 ledger")
    else:
        for rel in V5_CACHE_SENSITIVE_FILES:
            p = src / rel
            if not p.is_file() or sha256_file(p) != v5_hashes[rel]:
                errors.append(f"Cache-sensitive file drifted from v5: {rel}")

    # Verify src_bundle matches clean src/ tree
    bundle_path = release_dir / "src_bundle.tar.gz"
    with tarfile.open(bundle_path, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        unpacked = sorted(
            p.relative_to(src).as_posix()
            for p in src.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        )
        if names != manifest.get("src_members") or names != unpacked:
            errors.append("src_bundle.tar.gz member list differs from src/")
        else:
            for m in members:
                with tf.extractfile(m) as st:
                    if hashlib.file_digest(st, "sha256").hexdigest() != sha256_file(src / m.name):
                        errors.append(f"src_bundle content mismatch: {m.name}")

    # Verify jobs grid matches exact deterministic recipe
    jobs = read_frozen_addon_manifest(release_dir / "addon_jobs.csv")
    orders = json.loads((release_dir / "target_orders.json").read_text(encoding="utf-8"))["orders"]
    expected_jobs = build_addon_jobs(hashes["splits.csv"], orders)
    if jobs != expected_jobs or len(jobs) != 642 or len({j["run_id"] for j in jobs}) != 642:
        errors.append("addon_jobs.csv does not match exact deterministic 642-job grid")
    by_stage = dict(Counter(j["stage"] for j in jobs))
    if by_stage != {"source_rf": 90, "baselines": 540, "ablation_3x3": 9, "benchmark": 3}:
        errors.append(f"Unexpected stage counts: {by_stage}")

    # Verify notebooks
    for nb_name in ADDON_NOTEBOOKS:
        rel = Path("colab") / nb_name
        canonical = json.loads((src / rel).read_text(encoding="utf-8"))
        if verify_launchers:
            live = json.loads((release_dir / rel).read_text(encoding="utf-8"))
            if _nb_cells(live) != _nb_cells(canonical):
                errors.append(f"Live notebook differs from src copy: {nb_name}")
        code_cells = [c for c in canonical["cells"] if c["cell_type"] == "code"]
        if not code_cells or (nb_name == "run_addon_one_cell.ipynb" and len(canonical["cells"]) != 1):
            errors.append(f"Invalid notebook cell layout: {nb_name}")
        for cell in code_cells:
            compile("".join(cell["source"]), nb_name, "exec")
            if cell.get("outputs") or cell.get("execution_count") is not None:
                errors.append(f"Canonical notebook {nb_name} contains saved execution outputs")

    # Verify v5 read-only caches & completed runs
    v5_cache_counts = {}
    if v5_artifacts_dir is not None:
        for fam in ("dsteg", "sdalr"):
            cnt = len(list((v5_artifacts_dir / fam).glob("*/source_cache.pt")))
            v5_cache_counts[fam] = cnt
            if cnt != 33:
                errors.append(f"Expected 33 v5 {fam} source_cache.pt files, found {cnt}")

    v5_done_count = None
    if v5_completed_dir is not None:
        v5_done_count = sum(
            1 for d in v5_completed_dir.iterdir()
            if d.is_dir() and (d / "run_complete.json").is_file()
        )
        if v5_done_count != 360:
            errors.append(f"Expected 360 v5 completed runs in {v5_completed_dir}, found {v5_done_count}")

    addon_gate = None
    if not pre_run_only and addon_completed_dir is not None:
        splits_sum = json.loads((release_dir / "splits_summary.json").read_text(encoding="utf-8"))
        test_counts = splits_sum["window_counts"]
        done = 0
        invalid = []
        for j in jobs:
            exp_n = int(test_counts[j["dataset"]][j["target"]]["test"])
            ok, reason = is_addon_job_complete(
                addon_completed_dir / j["run_id"],
                job=j,
                expected_test_count=exp_n,
                require_equiv=(v5_completed_dir is not None),
            )
            if ok:
                done += 1
            else:
                invalid.append({"run_id": j["run_id"], "reason": reason})
        addon_gate = {"passed": done == len(jobs) and not invalid, "done": done, "required": len(jobs), "invalid_sample": invalid[:20]}
        if not addon_gate["passed"]:
            errors.append(f"Addon completion incomplete: {done}/{len(jobs)}")

    report = {
        "release_id": ADDON_RELEASE_ID,
        "pre_run_only": bool(pre_run_only),
        "packaging_passed": True,
        "job_cells": len(jobs),
        "by_stage": by_stage,
        "v5_cache_counts": v5_cache_counts,
        "v5_completed_count": v5_done_count,
        "addon_gate": addon_gate,
        "all_passed": len(errors) == 0,
        "errors": errors,
    }
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release_dir", type=Path, required=True)
    p.add_argument("--inputs_manifest", type=Path)
    p.add_argument("--v5_completed_dir", type=Path)
    p.add_argument("--v5_artifacts_dir", type=Path)
    p.add_argument("--addon_completed_dir", type=Path)
    p.add_argument("--out_json", type=Path)
    p.add_argument("--pre_run_only", action="store_true")
    p.add_argument("--verify_launchers", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    report = validate_release(
        release_dir=args.release_dir,
        inputs_manifest=args.inputs_manifest,
        v5_completed_dir=args.v5_completed_dir,
        v5_artifacts_dir=args.v5_artifacts_dir,
        addon_completed_dir=args.addon_completed_dir,
        pre_run_only=args.pre_run_only,
        verify_launchers=args.verify_launchers,
    )
    if args.out_json is not None:
        atomic_write_json(args.out_json, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
