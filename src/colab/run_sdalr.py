"""Run the SDALR native-budget reference or its causal minibatch variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.protocol_config import SDALR_BATCH_SIZE, SDALR_SOURCE_EPOCHS, dataset_protocol, domain_paths_and_labels
from colab.sdalr_core import SDALRNet, adapt, schedule, sgd
from colab.target_orders import extract_dataset_indices_from_sample_ids, sha256_lines
from data_provider.data_factory import data_provider

UPSTREAM = "https://github.com/BdLab405/SDALR/tree/fb9c379cf72d87234a260521300c3c6aab2254b2"
IMPLEMENTATION_VERSION = "sdalr-reference-v1"


class Windows(Dataset):
    def __init__(self, dataset, *, labeled, with_ids=False):
        self.dataset = dataset
        self.labeled = labeled
        self.with_ids = with_ids

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]
        x = torch.as_tensor(row[0], dtype=torch.float32).transpose(0, 1).contiguous()
        if self.labeled:
            return (x, int(row[-2]), int(row[-1])) if self.with_ids else (x, int(row[-2]))
        return x, int(row[-1])


def load_windows(dataset, domain, split, root, seed, batch_size, *, labeled, ordered=False, with_ids=False):
    spec = dataset_protocol(dataset)
    path, files, labels = domain_paths_and_labels(dataset, domain, root)
    args = SimpleNamespace(
        model_comment=spec["model_comment"], root_path=str(path), data_path=files,
        data_label_map=labels, seq_len=spec["seq_len"], pred_len=spec["pred_len"],
        stride_data=spec["stride_data"], features=spec["features"], target=spec["target"],
        batch_size=batch_size, embed="timeF", percent=100, freq="h", label_len=0,
        seasonal_patterns=None, num_workers=0, return_sample_id=1, seed=seed,
        segment_zscore=1, pu_windows_per_acquisition=8, target_stream_ordered=int(ordered),
    )
    ds, ref_loader = data_provider(args, split)
    if not len(ds):
        raise ValueError(f"Empty {dataset}/{domain}/{split}")
    return DataLoader(
        Windows(ds, labeled=labeled, with_ids=with_ids), batch_size=batch_size,
        sampler=ref_loader.sampler if ordered else None,
        shuffle=(split == "train" and not ordered),
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def evaluate(model, loader, classes, device):
    model.eval()
    truth, predictions = [], []
    for windows, labels in loader:
        _, logits = model(windows.to(device))
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite SDALR predictions")
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        truth.extend(labels.tolist())
    matrix = confusion_matrix(truth, predictions, labels=list(range(classes)))
    support = matrix.sum(axis=1)
    recalls = np.divide(matrix.diagonal(), support, out=np.zeros(classes), where=support > 0)
    return {
        "accuracy": float(matrix.trace() / len(truth)),
        "macro_f1": float(f1_score(truth, predictions, labels=list(range(classes)), average="macro", zero_division=0)),
        "labels": truth, "predictions": predictions, "count": len(truth),
        "confusion": matrix.tolist(), "per_class_support": support.tolist(),
        "per_class_recall": recalls.tolist(),
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity(args):
    folder, files, _ = domain_paths_and_labels(args.dataset, args.source, args.data_root)
    return {
        "implementation": IMPLEMENTATION_VERSION, "torch": str(torch.__version__),
        "dataset": args.dataset, "domain": args.source, "seed": args.seed,
        "epochs": args.source_epochs, "batch_size": args.batch_size,
        "data": {name: sha256(folder / name) for name in files.split(",")},
        "code": {file: sha256(REPO_ROOT / file) for file in (
            "colab/run_sdalr.py", "colab/sdalr_core.py", "colab/protocol_config.py",
            "data_provider/data_factory.py", "data_provider/data_loader.py",
        )},
    }


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def source_checkpoint(model, args, classes, device):
    identity = source_identity(args)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    checkpoint = args.source_cache_dir / "sdalr" / key / "source_cache.pt" if args.source_cache_dir else None
    if checkpoint is not None and checkpoint.is_file():
        payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if payload["identity"] != identity:
            raise RuntimeError(f"Invalid SDALR cache identity: {checkpoint}")
        return payload, key, True

    train = load_windows(args.dataset, args.source, "train", args.data_root, args.seed, args.batch_size, labeled=True)
    valid = load_windows(args.dataset, args.source, "val", args.data_root, args.seed, args.batch_size, labeled=True)
    optimizer = sgd(model, 7e-3, target=False)
    steps = args.source_epochs * len(train)
    best_score, selected, step = -1.0, None, 0
    for epoch in range(args.source_epochs):
        model.train()
        for windows, labels in train:
            step += 1
            schedule(optimizer, step, steps)
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(windows.to(device))
            loss = F.cross_entropy(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite source loss at step {step}")
            loss.backward()
            optimizer.step()
        result = evaluate(model, valid, classes, device)
        if result["accuracy"] > best_score:
            best_score = result["accuracy"]
            selected = {
                "identity": identity, "model": snapshot(model), "source_validation": result,
                "source_epoch": epoch + 1, "source_device": str(device),
            }
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=checkpoint.parent, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            torch.save(selected, tmp)
            os.replace(tmp, checkpoint)
        finally:
            tmp.unlink(missing_ok=True)
    return selected, key, False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol_mode", choices=("stream", "native"), required=True)
    parser.add_argument("--dataset", choices=("cwru", "pu", "kaist"), required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--source_cache_dir", type=Path)
    parser.add_argument("--source_epochs", type=int, default=SDALR_SOURCE_EPOCHS)
    parser.add_argument("--target_epochs", type=int)
    parser.add_argument("--batch_size", type=int, default=SDALR_BATCH_SIZE)
    parser.add_argument("--target_eval_split", choices=("test", "val"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.target_epochs is None:
        args.target_epochs = 1 if args.protocol_mode == "stream" else 20
    if args.source == args.target or min(args.source_epochs, args.target_epochs, args.batch_size) < 1:
        parser.error("Use distinct domains and positive epochs/batch size")
    if args.protocol_mode == "stream" and args.target_epochs != 1:
        parser.error("The stream protocol uses exactly one pass")
    return args


def load_source(args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    settings = dataset_protocol(args.dataset)
    classes = settings["num_experts"]
    model = SDALRNet(settings["enc_in"], classes).to(device)
    frozen, key, found = source_checkpoint(model, args, classes, device)
    model.load_state_dict(frozen["model"])
    return model, frozen, key, found


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    started = time.monotonic()
    classes = dataset_protocol(args.dataset)["num_experts"]
    model, frozen, key, found = load_source(args, device)
    print(f"[SDALR] source cache {'hit' if found else 'trained'}: {key[:16]}", flush=True)

    # Dropout must start from the same state whether source training was cached.
    torch.manual_seed(args.seed + 1)
    target_train = load_windows(args.dataset, args.target, "train", args.data_root, args.seed, args.batch_size, labeled=False, ordered=True)
    details, order = adapt(
        model, target_train, mode=args.protocol_mode, epochs=args.target_epochs,
        batch_size=args.batch_size, device=device, rng=torch.Generator().manual_seed(args.seed + 1),
    )
    if sorted(extract_dataset_indices_from_sample_ids(order)) != list(range(len(target_train.dataset))):
        raise RuntimeError("SDALR did not consume the expected target input windows")

    # Evaluation data is opened after the final adapted state has been fixed.
    test = load_windows(args.dataset, args.target, args.target_eval_split, args.data_root, args.seed, args.batch_size, labeled=True)
    after = evaluate(model, test, classes, device)
    model.load_state_dict(frozen["model"])
    before = evaluate(model, test, classes, device)
    details.update({
        "stream_index_order_sha256": sha256_lines(extract_dataset_indices_from_sample_ids(order)),
        "order_meaning": "adaptation_order" if args.protocol_mode == "stream" else "initial_offline_input_collection_order",
        "feedback_mass": None,
    })
    metrics = {
        "method": f"sdalr_{args.protocol_mode}", "protocol": IMPLEMENTATION_VERSION,
        "protocol_mode": args.protocol_mode, "upstream": UPSTREAM,
        "implementation_type": "single_pass_minibatch_adaptation" if args.protocol_mode == "stream" else "native_budget_reference_reimplementation",
        "dataset": args.dataset, "source": args.source, "target_domain": args.target,
        "target_evaluation_split": args.target_eval_split,
        "seed": args.seed, "source_epochs": args.source_epochs, "target_epochs": args.target_epochs,
        "batch_size": args.batch_size, "target_lr": 5e-4,
        "selection": {"source_checkpoint": "source_validation_accuracy", "target_checkpoint": "final_unlabeled_update"},
        "source_cache": {"digest": key, "hit": found}, "source_validation": frozen["source_validation"],
        "target_before_adaptation": before, "target": after, "adaptation": details,
        "elapsed_sec": round(time.monotonic() - started, 3),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "target_input_order.json").write_text(json.dumps(order), encoding="utf-8")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[SDALR {args.protocol_mode}] before={before['accuracy']:.4f} after={after['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
