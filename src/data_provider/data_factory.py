from data_provider.data_loader import Dataset_CWRU, Dataset_Flywheel, Dataset_PU
import zlib

import numpy as np
import torch
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    Sampler,
    SequentialSampler,
    WeightedRandomSampler,
)

data_dict = {
    "CWRU": Dataset_CWRU,
    "PU": Dataset_PU,
    "FLYWHEEL": Dataset_Flywheel,
}


class FixedOrderSampler(Sampler):
    def __init__(self, data_source, seed):
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        self.indices = torch.randperm(
            len(data_source),
            generator=generator,
        ).tolist()

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class LabeledDatasetWrapper(Dataset):
    def __init__(self, original_dataset, label_idx, return_sample_id=False, sample_id_base=0):
        self.dataset = original_dataset
        self.label_idx = int(label_idx)
        self.return_sample_id = bool(return_sample_id)
        self.sample_id_base = int(sample_id_base)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        items = self.dataset[index]
        if self.return_sample_id:
            sample_id = self.sample_id_base + int(index)
            return (*items, self.label_idx, sample_id)
        return (*items, self.label_idx)


def _parse_label_map(raw_value, expected_length):
    text = str(raw_value or "").strip()
    if not text:
        return None
    values = [item.strip() for item in text.split(",") if item.strip()]
    if len(values) != int(expected_length):
        raise ValueError(
            f"data_label_map expects {expected_length} values, got {len(values)}: {text}"
        )
    return [int(item) for item in values]


def _flywheel_data_provider(args, flag, purpose="main"):
    role = str(getattr(args, "flywheel_dataset_role", "source"))
    if role == "source":
        domain = getattr(args, "flywheel_source_domain", None)
    else:
        domain = getattr(args, "flywheel_target_domain", None)
    if not domain:
        raise ValueError(f"Missing FLYWHEEL domain for role={role}")
    explicit_policy = str(
        getattr(args, "flywheel_selection_policy", "") or ""
    ).strip().lower()
    if purpose == "source_hypothesis":
        selection_policy = "full_release"
    elif (
        role == "target"
        and flag == "test"
        and bool(int(getattr(args, "flywheel_balanced_test", 1)))
    ):
        selection_policy = "frozen_manifest_v002"
    elif explicit_policy:
        selection_policy = explicit_policy
    elif hasattr(args, "flywheel_stream_window_interval_hours"):
        selection_policy = "stream_interval"
    else:
        # Direct legacy Dataset/DataFactory callers remain compatible.  Formal
        # runners resolve the v3 profile first and therefore take the branch
        # above with an explicit interval.
        selection_policy = "full_release"
    dataset_kwargs = dict(
        root_path=args.root_path,
        data_path=getattr(args, "data_path", ""),
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=0 if args.embed != "timeF" else 1,
        freq=args.freq,
        percent=args.percent,
        seasonal_patterns=args.seasonal_patterns,
        stride=getattr(args, "stride_data", 576),
        segment_zscore=bool(int(getattr(args, "segment_zscore", 0))),
        flywheel_domain=domain,
        flywheel_period=getattr(args, "flywheel_period", "P1"),
        flywheel_dataset_role=role,
        flywheel_balanced_test=bool(int(getattr(args, "flywheel_balanced_test", 1))),
        flywheel_label_path=getattr(args, "flywheel_label_path", "evaluation/window_labels.csv"),
        flywheel_test_manifest=getattr(
            args,
            "flywheel_test_manifest",
            "evaluation/balanced_test_manifest_v002.csv",
        ),
        flywheel_max_windows=getattr(args, "flywheel_max_windows", 0),
        flywheel_stream_window_interval_hours=getattr(
            args,
            "flywheel_stream_window_interval_hours",
            None,
        ),
        flywheel_runtime_profile_sha256=getattr(
            args,
            "flywheel_runtime_profile_sha256",
            "",
        ),
        flywheel_selection_policy=selection_policy,
    )
    data_set = Dataset_Flywheel(**dataset_kwargs)
    data_set.flywheel_selection_purpose = str(purpose)
    data_set.window_selection_metadata["purpose"] = str(purpose)
    sampler = None
    shuffle = False
    if flag == "train" and role == "source" and purpose != "source_hypothesis":
        labels = np.asarray(data_set.labels, dtype=np.int64)
        if len(labels) == 0 or np.any(labels < 0):
            raise ValueError("FLYWHEEL source train must have non-negative labels")
        counts = np.bincount(labels, minlength=4).astype(np.float64)
        if np.any(counts <= 0):
            raise ValueError(f"FLYWHEEL source train must cover all four classes, counts={counts.tolist()}")
        weights = 1.0 / counts[labels]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(labels),
            replacement=True,
            generator=torch.Generator().manual_seed(int(getattr(args, "seed", 2021))),
        )
    # Target train and all sequential hypothesis/evaluation loaders must not
    # use FixedOrderSampler: it is a seeded random permutation, not a stream
    # order guarantee.
    data_loader = DataLoader(
        data_set,
        batch_size=int(args.batch_size),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=int(args.num_workers),
        pin_memory=True,
        drop_last=False,
    )
    return data_set, data_loader


def data_provider(args, flag, purpose="main"):
    if args.model_comment == "FLYWHEEL":
        return _flywheel_data_provider(args, flag, purpose=purpose)
    Data = data_dict[args.model_comment]
    timeenc = 0 if args.embed != "timeF" else 1
    percent = args.percent

    shuffle_flag = True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq
    if flag == "test":
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    elif flag == "val":
        shuffle_flag = False
    elif flag == "train" and bool(int(getattr(args, "target_stream_ordered", 0))):
        shuffle_flag = False

    data_paths = [p.strip() for p in args.data_path.split(",")]
    root_paths = [p.strip() for p in args.root_path.split(",")]
    if len(root_paths) == 1 and len(data_paths) > 1:
        root_paths = root_paths * len(data_paths)
    label_values = _parse_label_map(getattr(args, "data_label_map", ""), len(data_paths))
    if label_values is None:
        label_values = list(range(len(data_paths)))

    datasets = []
    return_sample_id = bool(int(getattr(args, "return_sample_id", 0))) or bool(
        int(getattr(args, "graph_feedback_enable", 0))
    )
    label_scope = ",".join(str(item) for item in label_values)
    scope_key = f"{flag}|{'|'.join(root_paths)}|{'|'.join(data_paths)}|{label_scope}"
    scope_offset = int(zlib.crc32(scope_key.encode("utf-8")) & 0x7FFFFFFF) * 10_000_000
    sample_id_offset = scope_offset

    for label_idx, (r_path, d_path) in zip(label_values, zip(root_paths, data_paths)):
        dataset_kwargs = dict(
            root_path=r_path,
            data_path=d_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            percent=percent,
            seasonal_patterns=args.seasonal_patterns,
            stride=args.stride_data,
            segment_zscore=bool(int(getattr(args, "segment_zscore", 0))),
        )
        if args.model_comment == "PU":
            dataset_kwargs.update(
                pu_train_exps=getattr(args, "pu_train_exps", -1),
                pu_val_exps=getattr(args, "pu_val_exps", -1),
                pu_test_exps=getattr(args, "pu_test_exps", -1),
                pu_windows_per_acquisition=getattr(
                    args,
                    "pu_windows_per_acquisition",
                    0,
                ),
            )
        data_set = Data(**dataset_kwargs)

        labeled_data_set = LabeledDatasetWrapper(
            data_set,
            label_idx=label_idx,
            return_sample_id=return_sample_id,
            sample_id_base=sample_id_offset,
        )
        datasets.append(labeled_data_set)
        sample_id_offset += len(data_set)

    if len(datasets) == 1:
        combined_dataset = datasets[0]
    else:
        combined_dataset = ConcatDataset(datasets)

    sampler = None
    if flag == "train" and bool(
        int(getattr(args, "target_stream_ordered", 0))
    ):
        sampler = FixedOrderSampler(
            combined_dataset,
            seed=int(getattr(args, "seed", 2021)),
        )

    data_loader = DataLoader(
        combined_dataset,
        batch_size=batch_size,
        shuffle=shuffle_flag if sampler is None else False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    return combined_dataset, data_loader
