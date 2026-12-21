import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from utils.flywheel_runtime_profile import (
    BASE_GRID_SECONDS,
    BASE_WINDOW_STEP_STEPS,
    build_selection_audit,
)


def _decode_key(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


class _WindowedSignalDataset(Dataset):
    def __init__(
        self,
        flag,
        size,
        stride,
        percent,
        scale,
        segment_zscore,
    ):
        if size is None:
            size = (2048, 0, 2048)
        self.seq_len = int(size[0])
        self.label_len = int(size[1])
        self.pred_len = int(size[2])
        self.stride = int(stride)
        self.percent = int(percent)
        self.scale = bool(scale)
        self.segment_zscore = bool(segment_zscore)
        if flag not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {flag}")
        if self.seq_len <= 0 or self.pred_len <= 0 or self.stride <= 0:
            raise ValueError("seq_len, pred_len, and stride must be positive")
        self.flag = flag
        self.scaler = StandardScaler()
        self.data_x = None
        self.data_y = None
        self.window_starts = []

    def _set_data(
        self,
        split_data,
        train_data,
        group_length=None,
        max_windows_per_group=0,
    ):
        split_data = np.asarray(split_data, dtype=np.float32)
        train_data = np.asarray(train_data, dtype=np.float32)
        if split_data.ndim == 1:
            split_data = split_data[:, None]
        if train_data.ndim == 1:
            train_data = train_data[:, None]

        # The formal protocol uses segment-level z-score. Dataset-level scaling
        # remains available only for explicit non-protocol runs.
        if self.scale and not self.segment_zscore:
            self.scaler.fit(train_data)
            split_data = self.scaler.transform(split_data).astype(np.float32)
        self.data_x = split_data
        self.data_y = split_data
        self.enc_in = int(split_data.shape[1])
        required = max(self.seq_len, self.pred_len)

        if group_length is None:
            self.window_starts = list(
                range(0, max(len(split_data) - required + 1, 0), self.stride)
            )
        else:
            self.window_starts = []
            group_length = int(group_length)
            group_count = len(split_data) // group_length
            for group_index in range(group_count):
                group_start = group_index * group_length
                local_limit = group_length - required + 1
                if local_limit <= 0:
                    continue
                if int(max_windows_per_group) > 0:
                    count = min(int(max_windows_per_group), local_limit)
                    offsets = np.rint(
                        np.linspace(0, local_limit - 1, num=count)
                    ).astype(np.int64)
                else:
                    offsets = range(0, local_limit, self.stride)
                self.window_starts.extend(
                    group_start + int(offset)
                    for offset in offsets
                )

    def __len__(self):
        return len(self.window_starts)

    def __getitem__(self, index):
        start = int(self.window_starts[index])
        seq_x = self.data_x[start : start + self.seq_len].copy()
        seq_y = self.data_y[start : start + self.pred_len].copy()
        if self.segment_zscore:
            mean = seq_x.mean(axis=0, keepdims=True)
            std = np.maximum(seq_x.std(axis=0, keepdims=True), 1e-6)
            seq_x = (seq_x - mean) / std
            seq_y = (seq_y - mean) / std
        seq_x_mark = np.zeros((self.seq_len, 1), dtype=np.float32)
        seq_y_mark = np.zeros((self.pred_len, 1), dtype=np.float32)
        return (
            seq_x.astype(np.float32, copy=False),
            seq_y.astype(np.float32, copy=False),
            seq_x_mark,
            seq_y_mark,
        )

    def inverse_transform(self, data):
        if self.scale and not self.segment_zscore:
            return self.scaler.inverse_transform(data)
        return data


class Dataset_Flywheel(Dataset):
    """Mask-aware loader for one FLYWHEEL-SIM-CD domain and period.

    The NPZ contains only model inputs and frozen window coordinates.  Source
    labels are read for supervised source training/evaluation; target
    train/validation never open a truth-bearing manifest.  Target test may
    read the balanced evaluation manifest because that is the frozen test
    protocol.
    """

    _GRID_STEPS = 8064
    _CHANNELS = 12
    _PHYSICAL_CHANNELS = 4
    _WINDOW_STEPS = 576
    _LABELS = {
        "正常": 0,
        "N": 0,
        "F1_趋势失配": 1,
        "F1": 1,
        "F2_周期紊乱": 2,
        "F2": 2,
        "F3_密集毛刺": 3,
        "F3": 3,
    }

    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        flywheel_domain=None,
        flywheel_period="P1",
        flywheel_dataset_role="source",
        flywheel_balanced_test=True,
        flywheel_label_path="evaluation/window_labels.csv",
        flywheel_test_manifest="evaluation/balanced_test_manifest.csv",
        flywheel_max_windows=0,
        flywheel_stream_window_interval_hours=None,
        flywheel_runtime_profile_sha256="",
        flywheel_selection_policy="",
        segment_zscore=False,
        features="MC",
        data_path="",
        target="",
        scale=False,
        timeenc=0,
        freq="h",
        percent=100,
        seasonal_patterns=None,
        stride=576,
        **kwargs,
    ):
        del features, data_path, target, scale, timeenc, freq, percent
        del seasonal_patterns, stride, kwargs
        if flag not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported FLYWHEEL split: {flag}")
        if flywheel_domain is None or not str(flywheel_domain).strip():
            raise ValueError("flywheel_domain is required")
        if str(flywheel_period) not in {"P0", "P1"}:
            raise ValueError(f"Unsupported flywheel_period: {flywheel_period}")
        if str(flywheel_dataset_role) not in {"source", "target"}:
            raise ValueError(f"Unsupported flywheel_dataset_role: {flywheel_dataset_role}")
        if bool(segment_zscore):
            raise ValueError("FLYWHEEL protocol forbids segment_zscore")

        requested_size = (576, 0, 576) if size is None else tuple(int(v) for v in size)
        if len(requested_size) != 3:
            raise ValueError(f"FLYWHEEL size must have three values, got {requested_size}")
        if requested_size[0] != self._WINDOW_STEPS or requested_size[2] != self._WINDOW_STEPS:
            raise ValueError(
                "FLYWHEEL protocol requires seq_len=pred_len=576, "
                f"got {requested_size[0]} and {requested_size[2]}"
            )
        self.seq_len, self.label_len, self.pred_len = requested_size
        self.enc_in = self._CHANNELS
        self.flag = flag
        self.flywheel_domain = str(flywheel_domain)
        self.flywheel_period = str(flywheel_period)
        self.flywheel_dataset_role = str(flywheel_dataset_role)
        self.root_path = Path(root_path).expanduser().resolve()
        self.flywheel_runtime_profile_sha256 = str(
            flywheel_runtime_profile_sha256 or ""
        ).strip().lower()
        requested_selection_policy = str(
            flywheel_selection_policy or ""
        ).strip().lower()
        balanced_target_test = bool(
            self.flywheel_dataset_role == "target"
            and flag == "test"
            and bool(flywheel_balanced_test)
        )
        # Legacy direct Dataset callers used an empty/full-release policy while
        # still expecting the balanced test manifest.  Preserve that contract,
        # but make the effective v3 policy explicit in the audit.  Formal
        # factories already pass frozen_manifest_v002 directly.
        if balanced_target_test and requested_selection_policy in {"", "full_release"}:
            requested_selection_policy = "frozen_manifest_v002"
        self.flywheel_selection_policy = requested_selection_policy or "full_release"
        if self.flywheel_selection_policy not in {
            "full_release",
            "stream_interval",
            "frozen_manifest_v002",
        }:
            raise ValueError(
                "Unsupported FLYWHEEL selection policy: "
                f"{self.flywheel_selection_policy!r}"
            )
        if flywheel_stream_window_interval_hours is None:
            requested_interval_hours = 6
        else:
            try:
                requested_interval_hours = int(flywheel_stream_window_interval_hours)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "flywheel_stream_window_interval_hours must be an integer"
                ) from exc
        if requested_interval_hours <= 0:
            raise ValueError(
                "flywheel_stream_window_interval_hours must be positive"
            )
        requested_steps = requested_interval_hours * 3600 // BASE_GRID_SECONDS
        if requested_steps * BASE_GRID_SECONDS != requested_interval_hours * 3600:
            raise ValueError(
                "flywheel_stream_window_interval_hours is not representable on the 5-minute grid"
            )
        if requested_steps % BASE_WINDOW_STEP_STEPS != 0:
            raise ValueError(
                "flywheel_stream_window_interval_hours must be an integer multiple "
                "of the release's six-hour base interval"
            )
        selection_factor = requested_steps // BASE_WINDOW_STEP_STEPS

        split_name = {"train": "train", "val": "validation", "test": "test"}[flag]
        npz_path = self.root_path / "processed" / self.flywheel_period / self.flywheel_domain / f"{split_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path, allow_pickle=False) as payload:
            for key in payload.files:
                if payload[key].dtype.hasobject:
                    raise ValueError(f"Object array is not allowed in {npz_path}:{key}")
            self.grid_x = np.asarray(payload["grid_x"], dtype=np.float32).copy()
            self.grid_mask = np.asarray(payload["grid_mask"], dtype=np.uint8).copy()
            self._window_sample_id = np.asarray(payload["window_sample_id"], dtype=np.int64).copy()
            self._window_stream_index = np.asarray(payload["window_stream_index"], dtype=np.int64).copy()
            self._window_start_step = np.asarray(payload["window_start_step"], dtype=np.int64).copy()
            self._window_end_step = np.asarray(payload["window_end_step"], dtype=np.int64).copy()

        if self.grid_x.ndim != 3 or self.grid_x.shape[1:] != (self._GRID_STEPS, self._CHANNELS):
            raise ValueError(f"Expected grid_x [stream,8064,12], got {self.grid_x.shape}")
        if self.grid_mask.shape != (self.grid_x.shape[0], self._GRID_STEPS, self._PHYSICAL_CHANNELS):
            raise ValueError(f"Expected grid_mask [stream,8064,4], got {self.grid_mask.shape}")
        if not np.array_equal(self.grid_mask, self.grid_x[:, :, 4:8].astype(np.uint8)):
            raise ValueError(f"grid_mask does not match grid_x[:, :, 4:8] in {npz_path}")
        window_lengths = self._window_end_step - self._window_start_step
        if len(window_lengths) == 0 or not np.all(window_lengths == self._WINDOW_STEPS):
            raise ValueError("FLYWHEEL NPZ windows must all have length 576")
        if not np.all((self._window_stream_index >= 0) & (self._window_stream_index < self.grid_x.shape[0])):
            raise ValueError("FLYWHEEL window stream indices are out of range")
        if not np.all((self._window_start_step >= 0) & (self._window_end_step <= self._GRID_STEPS)):
            raise ValueError("FLYWHEEL window coordinates are out of range")
        if len(np.unique(self._window_sample_id)) != len(self._window_sample_id):
            raise ValueError("FLYWHEEL window sample IDs must be unique")

        candidate_positions = np.arange(
            len(self._window_sample_id), dtype=np.int64
        )
        candidate_count = int(len(candidate_positions))
        candidate_stream_indices = self._window_stream_index.copy()
        candidate_labels = np.full(candidate_count, -1, dtype=np.int64)
        selected_positions = candidate_positions.copy()
        labels = candidate_labels.copy()
        if self.flywheel_dataset_role == "source":
            labels_by_id = self._read_source_labels(flywheel_label_path, split_name)
            candidate_labels = self._labels_for_ids(
                self._window_sample_id,
                labels_by_id,
                require_all=True,
            )
            labels = candidate_labels.copy()
        elif flag == "test" and bool(flywheel_balanced_test):
            selected_positions, labels = self._read_balanced_test_selection(
                flywheel_test_manifest,
            )

        if self.flywheel_selection_policy == "frozen_manifest_v002":
            if not (
                self.flywheel_dataset_role == "target"
                and flag == "test"
                and bool(flywheel_balanced_test)
            ):
                raise ValueError(
                    "frozen_manifest_v002 is only valid for balanced target test"
                )
            # The manifest's selection_order is part of the frozen protocol;
            # do not reorder those IDs by NPZ position.
            interval_selected_positions = selected_positions.copy()
            interval_selected_stream_indices = self._window_stream_index[
                interval_selected_positions
            ]
        else:
            if self.flywheel_selection_policy == "full_release":
                selected_positions = candidate_positions.copy()
            elif self.flywheel_selection_policy == "stream_interval":
                selected_chunks = []
                for stream_index in np.unique(self._window_stream_index):
                    positions = np.flatnonzero(
                        self._window_stream_index == stream_index
                    )
                    order = np.lexsort(
                        (
                            positions,
                            self._window_start_step[positions],
                        )
                    )
                    ordered_positions = positions[order]
                    selected_chunks.append(ordered_positions[::selection_factor])
                if selected_chunks:
                    # Restore the original NPZ global order after selecting
                    # independently inside every stream.  This is critical
                    # for the ordered target feedback trace.
                    selected_positions = np.sort(
                        np.concatenate(selected_chunks).astype(np.int64)
                    )
                else:
                    selected_positions = np.empty(0, dtype=np.int64)
            labels = candidate_labels[selected_positions]
            interval_selected_positions = selected_positions.copy()
            interval_selected_stream_indices = self._window_stream_index[
                interval_selected_positions
            ]

        interval_selected_count = int(len(interval_selected_positions))
        max_windows = int(flywheel_max_windows or 0)
        if max_windows > 0:
            if self.flywheel_dataset_role == "source" and flag == "train":
                # Keep the smoke cap representative enough for the source
                # provider's four-class contract.
                local_chunks = []
                base_quota, remainder = divmod(max_windows, 4)
                for label in range(4):
                    positions = np.flatnonzero(labels == label)
                    quota = base_quota + int(label < remainder)
                    if len(positions) < quota:
                        raise ValueError(
                            "FLYWHEEL smoke cap cannot cover all source classes"
                        )
                    local_chunks.append(positions[:quota])
                # ``labels`` is indexed in the interval-selected view, while
                # ``selected_positions`` still contains original NPZ rows.
                # Convert the quota result back through that mapping before
                # slicing any NPZ-backed arrays.
                local_positions = np.sort(
                    np.concatenate(local_chunks).astype(np.int64)
                )
                selected_positions = selected_positions[local_positions]
                labels = labels[local_positions]
            else:
                selected_positions = selected_positions[:max_windows]
                labels = labels[:max_windows]
        selected_positions = np.asarray(selected_positions, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64)
        if len(selected_positions) != len(labels):
            raise AssertionError(
                "FLYWHEEL selected positions and labels must have equal length"
            )
        if len(np.unique(selected_positions)) != len(selected_positions):
            raise AssertionError("FLYWHEEL selected positions must be unique")
        interval_selected_ids = set(
            int(value) for value in self._window_sample_id[interval_selected_positions]
        )
        selected_ids = set(
            int(value) for value in self._window_sample_id[selected_positions]
        )
        if not selected_ids.issubset(interval_selected_ids):
            raise AssertionError(
                "FLYWHEEL max_windows selection escaped the interval-selected view"
            )
        # Target train/validation intentionally keep -1 and do not load any
        # truth-bearing CSV.  Target test labels are only used for final
        # evaluation, after adaptation is complete.

        self.window_sample_ids = self._window_sample_id[selected_positions].copy()
        self.window_stream_index = self._window_stream_index[selected_positions].copy()
        self.window_start_step = self._window_start_step[selected_positions].copy()
        self.window_end_step = self._window_end_step[selected_positions].copy()
        self.sample_ids = self.window_sample_ids.copy()
        self.labels = np.asarray(labels, dtype=np.int64).copy()
        self.window_sample_ids.setflags(write=False)
        self.sample_ids.setflags(write=False)
        self.labels.setflags(write=False)
        self.window_stream_index.setflags(write=False)
        self.window_start_step.setflags(write=False)
        self.window_end_step.setflags(write=False)
        self.window_selection_metadata = build_selection_audit(
            candidate_ids=self._window_sample_id,
            selected_ids=self.window_sample_ids,
            candidate_count=candidate_count,
            selected_count=len(self.window_sample_ids),
            interval_selected_count=interval_selected_count,
            selection_policy=self.flywheel_selection_policy,
            requested_interval_hours=requested_interval_hours,
            base_interval_hours=6,
            selection_factor=selection_factor,
            candidate_stream_indices=candidate_stream_indices,
            selected_stream_indices=self.window_stream_index,
            max_windows=max_windows,
        )
        self.window_selection_metadata.update(
            {
                "runtime_profile_sha256": self.flywheel_runtime_profile_sha256 or None,
                "domain": self.flywheel_domain,
                "period": self.flywheel_period,
                "split": split_name,
                "role": self.flywheel_dataset_role,
                "purpose": "unknown",
                "original_windows": candidate_count,
                "selected_windows": int(len(self.window_sample_ids)),
                "streams": int(len(np.unique(candidate_stream_indices))),
                "selected_streams": int(len(np.unique(self.window_stream_index)))
                if len(self.window_stream_index)
                else 0,
            }
        )
        # A small alias makes the metadata easy to consume from older reports.
        self.selection_audit = self.window_selection_metadata

    def _resolve_manifest(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.root_path / path

    @classmethod
    def _health_label(cls, value):
        key = str(value).strip()
        if key not in cls._LABELS:
            raise ValueError(f"Unknown FLYWHEEL health_state: {value!r}")
        return cls._LABELS[key]

    def _read_source_labels(self, label_path, split_name):
        path = self._resolve_manifest(label_path)
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, encoding="utf-8-sig")
        required = {"sample_id", "domain", "period", "split", "health_state"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing source label columns {sorted(missing)} in {path}")
        selected = frame[
            (frame["domain"].astype(str) == self.flywheel_domain) &
            (frame["period"].astype(str) == self.flywheel_period) &
            (frame["split"].astype(str) == split_name)
        ].copy()
        if selected["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate source sample IDs in {path}")
        return {
            int(row["sample_id"]): self._health_label(row["health_state"])
            for row in selected.to_dict("records")
        }

    @staticmethod
    def _labels_for_ids(sample_ids, labels_by_id, require_all):
        labels = []
        missing = []
        for sample_id in sample_ids.tolist():
            if int(sample_id) not in labels_by_id:
                missing.append(int(sample_id))
                labels.append(-1)
            else:
                labels.append(int(labels_by_id[int(sample_id)]))
        if require_all and missing:
            raise ValueError(f"Missing labels for {len(missing)} FLYWHEEL windows; first IDs={missing[:5]}")
        return np.asarray(labels, dtype=np.int64)

    def _read_balanced_test_selection(self, manifest_path):
        path = self._resolve_manifest(manifest_path)
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, encoding="utf-8-sig")
        required = {"sample_id", "domain", "period", "split", "health_state"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing balanced manifest columns {sorted(missing)} in {path}")
        selected = frame[
            (frame["domain"].astype(str) == self.flywheel_domain) &
            (frame["period"].astype(str) == self.flywheel_period) &
            (frame["split"].astype(str) == "test")
        ].copy()
        if "selection_order" in selected.columns:
            selected = selected.sort_values("selection_order", kind="stable")
        if selected.empty:
            raise ValueError(f"Balanced manifest has no rows for {self.flywheel_domain}/{self.flywheel_period}")
        if selected["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate balanced sample IDs in {path}")
        index_by_id = {int(value): index for index, value in enumerate(self._window_sample_id.tolist())}
        missing_ids = [int(value) for value in selected["sample_id"].tolist() if int(value) not in index_by_id]
        if missing_ids:
            raise ValueError(f"Balanced manifest IDs are absent from test NPZ: {missing_ids[:5]}")
        positions = np.asarray([index_by_id[int(value)] for value in selected["sample_id"].tolist()], dtype=np.int64)
        labels = np.asarray([self._health_label(value) for value in selected["health_state"].tolist()], dtype=np.int64)
        return positions, labels

    def __len__(self):
        return int(len(self.window_sample_ids))

    def __getitem__(self, index):
        index = int(index)
        stream = int(self.window_stream_index[index])
        start = int(self.window_start_step[index])
        end = int(self.window_end_step[index])
        seq_x = self.grid_x[stream, start:end].copy()
        seq_y = seq_x.copy()
        seq_x_mark = np.zeros((self.seq_len, 1), dtype=np.float32)
        seq_y_mark = np.zeros((self.pred_len, 1), dtype=np.float32)
        return (
            seq_x.astype(np.float32, copy=False),
            seq_y.astype(np.float32, copy=False),
            seq_x_mark,
            seq_y_mark,
            int(self.labels[index]),
            int(self.sample_ids[index]),
        )


class Dataset_CWRU(_WindowedSignalDataset):
    """CWRU NPZ loader for the formal DSTEG protocol."""

    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        features="S",
        data_path="",
        target="DE",
        scale=True,
        timeenc=0,
        freq="h",
        percent=100,
        seasonal_patterns=None,
        stride=1024,
        segment_zscore=True,
    ):
        del timeenc, freq, seasonal_patterns
        super().__init__(
            flag=flag,
            size=size,
            stride=stride,
            percent=percent,
            scale=scale,
            segment_zscore=segment_zscore,
        )
        path = os.path.join(root_path, data_path)
        with np.load(path) as npz:
            columns = {
                _decode_key(key): np.asarray(npz[key]).reshape(-1)
                for key in npz.files
            }
        if not columns:
            raise ValueError(f"No signal arrays found in {path}")
        lengths = {len(values) for values in columns.values()}
        if len(lengths) != 1:
            raise ValueError(f"CWRU channels have inconsistent lengths in {path}")
        if features == "S":
            if target not in columns:
                raise KeyError(f"Target channel {target!r} not found in {path}")
            full_data = columns[target][:, None]
        else:
            full_data = np.column_stack([columns[key] for key in columns])

        sample_count = len(full_data)
        train_end = int(sample_count * 0.60)
        validation_end = train_end + int(sample_count * 0.20)
        borders = {
            "train": (0, train_end),
            "val": (train_end, validation_end),
            "test": (validation_end, sample_count),
        }
        start, end = borders[flag]
        if flag == "train":
            available = max(end - start - self.seq_len, 0)
            end = start + self.seq_len + available * self.percent // 100
        self._set_data(full_data[start:end], full_data[:train_end])


class Dataset_PU(_WindowedSignalDataset):
    """PU loader with acquisition-level 60/20/20 splitting."""

    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        features="S",
        data_path="",
        target="Vibration_1",
        scale=True,
        timeenc=0,
        freq="h",
        percent=100,
        seasonal_patterns=None,
        stride=1024,
        pu_train_exps=-1,
        pu_val_exps=-1,
        pu_test_exps=-1,
        pu_windows_per_acquisition=0,
        segment_zscore=True,
    ):
        del timeenc, freq, seasonal_patterns
        super().__init__(
            flag=flag,
            size=size,
            stride=stride,
            percent=percent,
            scale=scale,
            segment_zscore=segment_zscore,
        )
        path = os.path.join(root_path, data_path)
        with np.load(path) as npz:
            x_raw = np.asarray(npz["x"], dtype=np.float32)
            x_keys = [_decode_key(value) for value in npz["x_keys"]]
        if x_raw.ndim != 3:
            raise ValueError(f"Expected PU x with shape [experiment, channel, time], got {x_raw.shape}")
        if x_raw.shape[1] != len(x_keys):
            raise ValueError(f"PU channel metadata mismatch in {path}")

        total_experiments = int(x_raw.shape[0])
        requested_counts = (
            int(pu_train_exps),
            int(pu_val_exps),
            int(pu_test_exps),
        )
        if all(count < 0 for count in requested_counts):
            raw_counts = [total_experiments * ratio for ratio in (0.6, 0.2, 0.2)]
            split_counts = [int(np.floor(value)) for value in raw_counts]
            remainder = total_experiments - sum(split_counts)
            fractional_order = sorted(
                range(len(raw_counts)),
                key=lambda index: (
                    raw_counts[index] - split_counts[index],
                    -index,
                ),
                reverse=True,
            )
            for index in fractional_order[:remainder]:
                split_counts[index] += 1
            train_count, validation_count, test_count = split_counts
        elif any(count < 0 for count in requested_counts):
            raise ValueError(
                "PU split counts must be all automatic (-1) or all explicit"
            )
        else:
            train_count, validation_count, test_count = requested_counts
        if train_count + validation_count + test_count != total_experiments:
            raise ValueError(
                "PU split must consume all acquisition experiments: "
                f"{train_count}+{validation_count}+{test_count}!={total_experiments}"
            )
        split_ranges = {
            "train": (0, train_count),
            "val": (train_count, train_count + validation_count),
            "test": (train_count + validation_count, total_experiments),
        }
        start, end = split_ranges[flag]
        if features == "S":
            if target not in x_keys:
                raise KeyError(f"Target channel {target!r} not found in {path}")
            channel_indices = [x_keys.index(target)]
        else:
            channel_indices = list(range(len(x_keys)))

        selected_channels = x_raw[:, channel_indices, :]
        selected = selected_channels[start:end]
        source_train = selected_channels[:train_count]
        group_length = int(selected_channels.shape[-1])
        split_data = selected.transpose(0, 2, 1).reshape(-1, len(channel_indices))
        train_data = source_train.transpose(0, 2, 1).reshape(
            -1, len(channel_indices)
        )
        if flag == "train" and self.percent < 100:
            retained_groups = max(
                int(np.ceil(selected.shape[0] * self.percent / 100.0)),
                1,
            )
            split_data = split_data[: retained_groups * group_length]
        self._set_data(
            split_data,
            train_data,
            group_length=group_length,
            max_windows_per_group=pu_windows_per_acquisition,
        )
