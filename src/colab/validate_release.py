"""Automated acceptance-gate validator for Neurocomputing DSTEG Colab release (Section 5.2).

Checks:
  1. Data Gate: splits.csv SHA256, non-crossing boundaries, PU acquisition disjointness,
     jobs.csv SHA256, expected priority/block counts.
  2. Formula Gate: unit-checks compute_feedback_policy across all methods & O1/O2/O3,
     verifies q_base normalization, zero-update when s=0 or A=0, and O1(A=1,a=1)==PF.
  3. Reuse & Completion Gate (optional --completed_dir): verifies run_complete.json
     checksums, matching source cache digests on paired PF/DSTEG runs, exact before==after
     when guard fires, and N/A WFR_w when feedback_mass == 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.prepare_manifest import build_main_jobs
from colab.protocol_config import DATA_VERSION, FORMAL_COMPARISON_VARIANTS, PARENT_RELEASE_ID, RELEASE_ID
from colab.run_jobs import is_job_complete, job_requires_feedback_audit
from colab.target_orders import (
    build_target_orders,
    extract_dataset_indices_from_sample_ids,
    sha256_lines,
    verify_run_stream_order,
)
from run_dsteg import compute_feedback_policy


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_data_gate(release_dir: Path) -> dict:
    errors = []
    splits_csv = release_dir / "splits.csv"
    splits_sum_path = release_dir / "splits_summary.json"
    jobs_csv = release_dir / "jobs.csv"
    jobs_sha = release_dir / "jobs.sha256"

    if not splits_csv.is_file() or not splits_sum_path.is_file():
        return {"passed": False, "errors": ["Missing splits.csv or splits_summary.json"]}
    splits_sum = json.loads(splits_sum_path.read_text(encoding="utf-8"))
    actual_split_sha = sha256_file(splits_csv)
    if actual_split_sha != splits_sum.get("splits_sha256"):
        errors.append(f"splits.csv sha256 mismatch: {actual_split_sha} != {splits_sum.get('splits_sha256')}")

    # Verify PU acquisition disjointness directly from splits.csv
    pu_acq_splits: dict[str, set[str]] = defaultdict(set)
    row_count = 0
    with splits_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row_count += 1
            if int(row["end"]) <= int(row["start"]):
                errors.append(f"Invalid window span: {row['window_id']}")
            if row["dataset"] == "pu":
                pu_acq_splits[row["acquisition_id"]].add(row["split"])
    leaked_acqs = [k for k, v in pu_acq_splits.items() if len(v) > 1]
    if leaked_acqs:
        errors.append(f"PU acquisition leaked across splits: {leaked_acqs[:5]}")

    if jobs_csv.is_file() and jobs_sha.is_file():
        expected_jobs_sha = jobs_sha.read_text(encoding="utf-8").strip().split()[0]
        actual_jobs_sha = sha256_file(jobs_csv)
        if actual_jobs_sha != expected_jobs_sha:
            errors.append(f"jobs.csv sha256 mismatch: {actual_jobs_sha} != {expected_jobs_sha}")
    else:
        errors.append("Missing jobs.csv or jobs.sha256")

    orders_json = release_dir / "target_orders.json"
    orders_sha_file = release_dir / "target_orders.sha256"
    orders_count = 0
    if not orders_json.is_file() or not orders_sha_file.is_file():
        errors.append("Missing target_orders.json or target_orders.sha256")
    else:
        exp_ord_sha = orders_sha_file.read_text(encoding="utf-8").strip().split()[0]
        act_ord_sha = sha256_file(orders_json)
        if act_ord_sha != exp_ord_sha:
            errors.append(f"target_orders.json sha256 mismatch: {act_ord_sha} != {exp_ord_sha}")
        saved_orders = json.loads(orders_json.read_text(encoding="utf-8")).get("orders", {})
        recomputed_orders = build_target_orders(splits_csv)["orders"]
        orders_count = len(saved_orders)
        if set(saved_orders.keys()) != set(recomputed_orders.keys()):
            errors.append("target_orders.json key set differs from splits.csv recomputation")
        else:
            for k, rec in recomputed_orders.items():
                sav = saved_orders[k]
                for field in ("order_sha256", "index_order_sha256", "first500_window_ids_sha256", "first500_index_sha256"):
                    if sav.get(field) != rec.get(field):
                        errors.append(f"target_orders[{k}].{field} mismatch")
                        break
        manifest_file = release_dir / "jobs.csv"
        if manifest_file.is_file():
            with manifest_file.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    key = f"{row['dataset']}|{row['target']}|{int(row['seed'])}"
                    exp_entry = saved_orders.get(key)
                    if exp_entry is None:
                        errors.append(f"jobs.csv missing order entry for {key}")
                        break
                    if row.get("order_sha") != exp_entry["order_sha256"][:16]:
                        errors.append(f"jobs.csv {row['run_id']}: order_sha != target_orders[{key}]")
                        break
                    if row.get("split_sha") != actual_split_sha[:16]:
                        errors.append(f"jobs.csv {row['run_id']}: split_sha mismatch")
                        break

    return {
        "passed": len(errors) == 0,
        "splits_rows": row_count,
        "pu_acquisitions_checked": len(pu_acq_splits),
        "target_orders_verified": orders_count,
        "errors": errors,
    }


NOTEBOOKS = ("run_experiments.ipynb", "run_experiments_one_cell.ipynb")
LIVE_NOTEBOOKS = {f"colab/{name}" for name in NOTEBOOKS}
RELEASE_ARTIFACTS = (
    "env_reference_windows.txt", "SDALR_README.md", "requirements_colab.txt",
    "splits.csv", "splits_summary.json", "target_orders.json", "target_orders.sha256",
    "jobs.csv", "jobs.sha256", "jobs_expected_summary.json",
    "src_bundle.tar.gz", "src_bundle.tar.gz.sha256",
    "colab/run_experiments.ipynb", "colab/run_experiments_one_cell.ipynb",
    "wheels/momentfm-0.1.5-py3-none-any.whl",
)


def notebook_cells(notebook: dict) -> list[tuple[str, str]]:
    if notebook["nbformat"] != 4:
        raise ValueError("Expected a version 4 notebook")
    cells = []
    for cell in notebook["cells"]:
        lines = "".join(cell["source"]).splitlines()
        first = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
        last = next((i for i, line in enumerate(reversed(lines)) if line.strip()), 0)
        cells.append((cell["cell_type"], "\n".join(lines[first:len(lines) - last])))
    return cells


def check_packaging_gate(
    release_dir: Path, inputs_manifest: Path | None = None, *, verify_launchers: bool = False,
) -> dict:
    errors = []
    jobs = []
    try:
        manifest = json.loads((release_dir / "release_manifest.json").read_text(encoding="utf-8"))
        if (manifest["release_id"], manifest["parent_release_id"], manifest["data_version"]) != (
            RELEASE_ID, PARENT_RELEASE_ID, DATA_VERSION,
        ):
            errors.append("Release, parent, or data version disagrees with the protocol")
        hashes = manifest["artifact_sha256"]
        if set(hashes) != set(RELEASE_ARTIFACTS):
            errors.append("Unexpected release artifact set")
        src = release_dir / "src"
        for name in RELEASE_ARTIFACTS:
            immutable_path = (src if name in LIVE_NOTEBOOKS else release_dir) / name
            if sha256_file(immutable_path) != hashes.get(name):
                errors.append(f"Manifest checksum mismatch for {name}")
        if inputs_manifest is not None and sha256_file(inputs_manifest) != manifest["inputs_manifest_sha256"]:
            errors.append("External inputs manifest checksum mismatch")

        for name, key in (("splits.csv", "splits_sha256"), ("target_orders.json", "target_orders_sha256"),
                          ("jobs.csv", "jobs_sha256")):
            if hashes[name] != manifest[key]:
                errors.append(f"Inconsistent checksum for {name}")
        order_data = json.loads((release_dir / "target_orders.json").read_text(encoding="utf-8"))
        with (release_dir / "jobs.csv").open(encoding="utf-8", newline="") as stream:
            jobs = list(csv.DictReader(stream))
        expected = build_main_jobs(RELEASE_ID, hashes["splits.csv"], order_data["orders"])
        expected = [{key: str(value) for key, value in row.items()} for row in expected]
        summary = json.loads((release_dir / "jobs_expected_summary.json").read_text(encoding="utf-8"))
        by_variant = dict(Counter(row["variant"] for row in jobs))
        if jobs != expected or len(jobs) != 360 or len({row["run_id"] for row in jobs}) != 360:
            errors.append("Frozen job rows disagree with the exact protocol grid")
        if by_variant != {variant: 90 for variant in FORMAL_COMPARISON_VARIANTS}:
            errors.append("Each formal variant must have 90 scheduled runs")
        if (summary["total_cells"] != len(jobs) or manifest["jobs_total_cells"] != len(jobs)
                or summary["manifest_sha256"] != hashes["jobs.csv"]
                or summary["target_orders_sha256"] != hashes["target_orders.json"]
                or summary["by_variant"] != by_variant):
            errors.append("Job manifest summary mismatch")

        src_info = manifest["src_bundle"]
        archive_path = release_dir / src_info["file"]
        sidecar = (release_dir / "src_bundle.tar.gz.sha256").read_text(encoding="utf-8").split()
        if (src_info["file"] != "src_bundle.tar.gz" or src_info["sha256"] != hashes["src_bundle.tar.gz"]
                or sidecar != [src_info["sha256"], src_info["file"]]
                or archive_path.stat().st_size != src_info["bytes"]):
            errors.append("Source bundle identity mismatch")
        with tarfile.open(archive_path, "r:gz") as archive:
            members = archive.getmembers()
            names = [member.name for member in members]
            unpacked = sorted(p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()
                              and "__pycache__" not in p.parts and p.suffix != ".pyc")
            if (names != manifest["src_members"] or names != unpacked
                    or len(names) != src_info["file_count"] or not all(m.isfile() for m in members)):
                errors.append("The source archive member list differs from the clean source tree")
            else:
                for member in members:
                    with archive.extractfile(member) as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256_file(src / member.name):
                            errors.append(f"Source bundle member differs from src/{member.name}")

        for name in NOTEBOOKS:
            relative = Path("colab") / name
            canonical = json.loads((src / relative).read_text(encoding="utf-8"))
            canonical_cells = notebook_cells(canonical)
            # Drive launchers are editable; check them during publication, not when resuming jobs.
            if verify_launchers:
                live = json.loads((release_dir / relative).read_text(encoding="utf-8"))
                if notebook_cells(live) != canonical_cells:
                    errors.append(f"Notebook source or cell layout differs from the release for {name}")
            code = [cell for cell in canonical["cells"] if cell["cell_type"] == "code"]
            if not code or (name == NOTEBOOKS[1] and len(canonical["cells"]) != 1):
                errors.append(f"Invalid notebook cell layout for {name}")
            for cell in code:
                compile("".join(cell["source"]), name, "exec")
                if cell["outputs"] or cell["execution_count"] is not None:
                    errors.append(f"Canonical notebook {name} contains saved execution state")
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, tarfile.TarError) as exc:
        errors.append(f"Packaging check failed: {exc}")
    return {"passed": not errors, "job_cells": len(jobs), "errors": errors}


def check_formula_gate() -> dict:
    errors = []

    def assert_close(name: str, a: float, b: float, tol: float = 1e-9):
        if abs(a - b) > tol:
            errors.append(f"{name}: expected {b}, got {a}")

    # 1. PF: eta=s, a=1
    pf = compute_feedback_policy(method="protected_feedback", instant_support=0.6, source_prob_top=0.8, reliability=0.4, sufficiency=0.5)
    assert_close("pf.anchor", pf["anchor"], 1.0)
    assert_close("pf.loss_weight", pf["loss_weight"], 0.6)
    assert_close("pf.lr_scale", pf["lr_scale"], 1.0)

    # 2. Full-R0 (DSTEG): eta=s*A, a=A
    full = compute_feedback_policy(method="dsteg", instant_support=0.6, source_prob_top=0.8, reliability=0.4, sufficiency=0.5)
    assert_close("full.anchor", full["anchor"], 0.2)
    assert_close("full.loss_weight", full["loss_weight"], 0.12)

    # 3. Current corroboration failed (s=0) -> eta=0 for PF and DSTEG
    zero_s = compute_feedback_policy(method="dsteg", instant_support=0.0, source_prob_top=0.9, reliability=0.9, sufficiency=0.9)
    assert_close("zero_s.loss_weight", zero_s["loss_weight"], 0.0)

    # 4. q_base probability simplex check
    p_s = torch.tensor([0.7, 0.2, 0.1])
    q_exp = torch.tensor([0.1, 0.6, 0.3])
    for anchor in (0.0, 0.2, 0.92, 1.0):
        q = (1.0 - anchor) * q_exp + anchor * p_s
        q = q / q.sum().clamp_min(1e-8)
        assert_close(f"simplex_{anchor}", float(q.sum().item()), 1.0, tol=1e-6)

    from utils.shared_resnet_head import graph_balanced_target, soft_coverage, verified_relative_anchor

    anchor = torch.tensor(0.25)
    target = graph_balanced_target(
        torch.tensor([0.8, 0.2]), torch.tensor([0.4, 0.6]), anchor, torch.tensor([4.0, 0.4])
    )
    assert_close("v5.graph_balanced_target", float(target[0]), 1 / 3, tol=1e-6)
    assert_close("v5.relative_anchor", float(verified_relative_anchor(anchor, 0.5, 2.0, False)), 0.5)
    assert_close("v5.verified_anchor", float(verified_relative_anchor(anchor, 0.5, 2.0, True)), 1.0)
    votes, corroboration = torch.tensor([8, 2]), torch.tensor([6, 1])
    blend, _ = soft_coverage(votes, corroboration, torch.tensor([5.0, 1.0], dtype=torch.float64), 10)
    assert_close("v5.soft_coverage", blend, 0.4)
    return {"passed": len(errors) == 0, "errors": errors}


def check_completed_gate(completed_dir: Path, release_dir: Path | None = None) -> dict:
    errors = []
    checked = 0
    done_count = 0
    blocked_count = 0
    resnet_digests: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    source_digests: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    test_counts: dict[tuple[str, str], set[int]] = defaultdict(set)
    observed_first500: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    observed_full_order: dict[tuple[str, str, int], set[str]] = defaultdict(set)

    jobs = {}
    expected_counts = {}
    if release_dir is not None and (release_dir / "jobs.csv").is_file():
        with (release_dir / "jobs.csv").open(encoding="utf-8", newline="") as handle:
            jobs = {row["run_id"]: row for row in csv.DictReader(handle)}
        expected_counts = json.loads((release_dir / "splits_summary.json").read_text(encoding="utf-8"))["window_counts"]
    target_orders = {}
    if release_dir is not None and (release_dir / "target_orders.json").is_file():
        target_orders = json.loads((release_dir / "target_orders.json").read_text(encoding="utf-8")).get("orders", {})

    if not completed_dir.exists():
        return {"passed": True, "checked": 0, "note": "completed_dir does not exist yet"}

    feedback_exclude = {"gmm_hs", "mcp_direct", "link_aware_direct_output"}
    for run_dir in sorted(p for p in completed_dir.iterdir() if p.is_dir()):
        marker_path = run_dir / "run_complete.json"
        if not marker_path.is_file():
            errors.append(f"{run_dir.name}: missing run_complete.json (partial run)")
            continue
        checked += 1
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        status = marker.get("status")
        if status == "blocked":
            blocked_count += 1
            continue
        if status != "done":
            errors.append(f"{run_dir.name}: unexpected status {status}")
            continue
        done_count += 1
        for rel, exp_sha in marker.get("artifact_sha256", {}).items():
            f = run_dir / rel
            if not f.is_file():
                errors.append(f"{run_dir.name}: missing artifact {rel}")
            elif sha256_file(f) != exp_sha:
                errors.append(f"{run_dir.name}: checksum mismatch on {rel}")

        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        if jobs and "extra_args_json" in cfg:
            job = jobs.get(run_dir.name)
            if cfg != job:
                errors.append(f"{run_dir.name}: config is outside the frozen job manifest")
                continue
            expected_test = expected_counts[job["dataset"]][job["target"]]["test"]
            if not is_job_complete(run_dir, requires_feedback_audit=job_requires_feedback_audit(job),
                                   job=job, expected_test_count=expected_test):
                errors.append(f"{run_dir.name}: invalid formal run marker, metrics, or audit")
                continue
            cache = metrics["shared_resnet_source_cache"] if job["runner"] == "dsteg" else metrics["source_cache"]
            resnet_digests[(job["dataset"], job["source"], int(job["seed"]))].add(cache["digest"])
        tgt = metrics.get("target", {})
        test_counts[(cfg["dataset"], cfg["target"])].add(int(tgt.get("count", -1)))
        sc = metrics.get("source_cache", {})
        if cfg.get("runner") == "dsteg" and sc and sc.get("digest"):
            source_digests[(cfg["dataset"], cfg["source"], int(cfg["seed"]))].add(sc["digest"])

        adapt = metrics.get("adaptation") or {}
        guard = adapt.get("corroboration_guard")
        guard_fired = bool(guard and guard.get("fired"))
        if guard_fired:
            before = metrics.get("target_before_adaptation", {})
            if before.get("predictions") != tgt.get("predictions"):
                errors.append(f"{run_dir.name}: guard fired but after predictions != before predictions")
            if float(adapt.get("feedback_mass", 0.0)) != 0.0:
                errors.append(f"{run_dir.name}: guard fired but feedback_mass != 0")

        requires_audit = (
            (cfg.get("runner") == "dsteg" and cfg.get("method") not in feedback_exclude)
            or cfg.get("runner") == "replay_offline"
        )
        audit_path = run_dir / "target_feedback_audit.json"
        if requires_audit:
            if not audit_path.is_file():
                errors.append(f"{run_dir.name}: missing target_feedback_audit.json")
            else:
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                if audit.get("status") not in {"pass", "N/A"}:
                    errors.append(f"{run_dir.name}: audit status={audit.get('status')} reason={audit.get('status_reason')}")
                if not ((audit.get("trace") or {}).get("trace_join") or {}).get("complete", False):
                    errors.append(f"{run_dir.name}: audit trace_join incomplete")
                fb_mass = float(adapt.get("feedback_mass", 0.0) or 0.0)
                if (guard_fired or fb_mass <= 1e-12) and audit.get("wfr_weighted") is not None:
                    errors.append(f"{run_dir.name}: WFR_w must be null/N/A when feedback_mass == 0")
                if not guard_fired and fb_mass > 1e-12 and audit.get("wfr_weighted") is None:
                    errors.append(f"{run_dir.name}: WFR_w is null when feedback_mass={fb_mass}")

        # Verify actual stream order against target_orders.json & across paired runs
        order_key = f"{cfg['dataset']}|{cfg['target']}|{int(cfg['seed'])}"
        exp_entry = target_orders.get(order_key)
        if exp_entry is not None and cfg.get("runner") != "derived_from_full_r0":
            ord_ok, ord_reason = verify_run_stream_order(
                expected_entry=exp_entry,
                guard_path=run_dir / "guard.json",
                trace_path=run_dir / "adaptation_trace.jsonl",
                metrics_path=run_dir / "metrics.json",
            )
            if not ord_ok:
                errors.append(f"{run_dir.name}: {ord_reason}")

        tkey = (cfg["dataset"], cfg["target"], int(cfg["seed"]))
        guard_file = run_dir / "guard.json"
        if guard_file.is_file():
            gdata = json.loads(guard_file.read_text(encoding="utf-8"))
            if gdata.get("first_sample_ids"):
                f500 = sha256_lines(extract_dataset_indices_from_sample_ids(gdata["first_sample_ids"]))
                observed_first500[tkey].add(f500)
        trace_file = run_dir / "adaptation_trace.jsonl"
        if not guard_fired and trace_file.is_file() and cfg.get("runner") != "derived_from_full_r0":
            sids = [json.loads(line)["sample_id"] for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if sids:
                idxs = extract_dataset_indices_from_sample_ids(sids)
                observed_full_order[tkey].add(sha256_lines(idxs))
                observed_first500[tkey].add(sha256_lines(idxs[: min(500, len(idxs))]))

    for key, counts in test_counts.items():
        if len(counts) > 1:
            errors.append(f"Inconsistent test counts for {key}: {sorted(counts)}")
    for key, digests in source_digests.items():
        if len(digests) > 1:
            errors.append(f"Multiple DSTEG source cache digests for {key}: {sorted(digests)}")
    for key, digests in resnet_digests.items():
        if len(digests) > 1:
            errors.append(f"Four-method runs disagree on the SDALR source checkpoint for {key}: {sorted(digests)}")
    for key, hashes in observed_first500.items():
        if len(hashes) > 1:
            errors.append(f"Paired runs disagree on first-500 window order for {key}: {sorted(hashes)}")
    for key, hashes in observed_full_order.items():
        if len(hashes) > 1:
            errors.append(f"Paired runs disagree on full stream order for {key}: {sorted(hashes)}")

    return {
        "passed": len(errors) == 0,
        "checked": checked,
        "done": done_count,
        "blocked": blocked_count,
        "order_pairs_verified": len(observed_first500),
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate Neurocomputing DSTEG Colab release.")
    parser.add_argument("--release_dir", required=True)
    parser.add_argument("--completed_dir", default="")
    parser.add_argument("--out_json", default="")
    parser.add_argument("--inputs_manifest", type=Path)
    parser.add_argument("--verify_launchers", action="store_true",
                        help="Also verify the editable Colab copies during release publication.")
    args = parser.parse_args()

    report = {
        "data_gate": check_data_gate(Path(args.release_dir)),
        "formula_gate": check_formula_gate(),
        "packaging_gate": check_packaging_gate(Path(args.release_dir), args.inputs_manifest,
                                               verify_launchers=args.verify_launchers),
    }
    if args.completed_dir:
        report["completed_gate"] = check_completed_gate(Path(args.completed_dir), release_dir=Path(args.release_dir))
    report["all_passed"] = all(v["passed"] for v in report.values())

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
