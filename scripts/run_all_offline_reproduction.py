"""One-command CPU-only offline verification, table rebuild, and figure rebuild.

Rebuilds all tables and Figs. 2-6 without GPU, Colab, Google Drive, or raw datasets.
Also builds Fig. 1 when --cwru-mat (official CWRU 100.mat) is provided or placed at
data/raw/cwru/100.mat; otherwise skips Fig. 1 with an explicit external-data notice.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out-dir", type=Path, default=None, help="Output root (default: <repo-root>/outputs)")
    p.add_argument("--cwru-mat", type=Path, default=None, help="Optional path to official CWRU 100.mat for Fig. 1")
    args = p.parse_args()

    repo_root = args.repo_root.resolve()
    out_root = args.out_dir.resolve() if args.out_dir else (repo_root / "outputs")
    scripts = repo_root / "scripts"
    py = sys.executable

    run_step([
        py, str(scripts / "verify_manifest_and_recompute.py"),
        "--repo-root", str(repo_root),
        "--out-json", str(out_root / "verification_summary.json"),
    ])
    run_step([
        py, str(scripts / "rebuild_tables.py"),
        "--repo-root", str(repo_root),
        "--out-dir", str(out_root / "rebuilt_tables"),
    ])
    run_step([
        py, str(scripts / "build_mechanism_figure.py"),
        "--repo-root", str(repo_root),
        "--out-dir", str(out_root / "figures"),
    ])
    run_step([
        py, str(scripts / "build_paper_figures.py"),
        "--repo-root", str(repo_root),
        "--out-dir", str(out_root / "figures"),
    ])

    # Fig. 1 requires official external CWRU 100.mat (never synthesized)
    cand_mat = args.cwru_mat
    if cand_mat is None:
        for default_p in (repo_root / "data/raw/cwru/100.mat", repo_root / "data/raw/cwru/CWRU_100.mat"):
            if default_p.is_file():
                cand_mat = default_p
                break
    if cand_mat is not None and cand_mat.is_file():
        run_step([
            py, str(scripts / "build_architecture_figure.py"),
            "--repo-root", str(repo_root),
            "--cwru-mat", str(cand_mat),
            "--out-dir", str(out_root / "figures"),
        ])
    else:
        print(
            "\n[Notice] Skipped Fig. 1 (fig1_dsteg_architecture_vector.pdf): requires official CWRU 100.mat "
            "(not redistributed in this repository). Download 100.mat from "
            "https://engineering.case.edu/bearingdatacenter and pass --cwru-mat PATH.",
            flush=True,
        )

    print(f"\nOffline CPU verification & reproduction complete -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
