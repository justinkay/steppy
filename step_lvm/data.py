from dataclasses import dataclass, replace
import math
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from step_lvm.defaults import MOVEBENCH_DATA_ROOT
from step_lvm.taxonomy import TAXONOMY_RANKS, TaxonomyVocabulary

os.environ.setdefault("MOVEBENCH_DATA_ROOT", MOVEBENCH_DATA_ROOT)

from movebench import Study, paths
from movebench.bench import config as bench_config
from movebench.datasets.chips import ChipDataset
from movebench.layers import REGISTRY
from movebench.layers.config import load_layers_config
from movebench.study import resolve_study_selection
from movebench.trajectories import INDIVIDUAL_COL, POINT_ID_COL


TAXON_COL = "individual-taxon-canonical-name"


@dataclass(frozen=True)
class StepRecord:
    chip_idx: int
    row_idx: int
    split_key: str
    point_id_start: int
    point_id_end: int
    timestamp_ns: int


def time_features(timestamps):
    ts = pd.to_datetime(timestamps, utc=True, errors="raise")
    doy = ts.dt.dayofyear.to_numpy(dtype=np.float64)
    hour_frac = (
        ts.dt.hour.to_numpy(dtype=np.float64)
        + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
        + ts.dt.second.to_numpy(dtype=np.float64) / 3600.0
    )
    return torch.from_numpy(
        np.stack(
            [
                np.sin(2.0 * math.pi * hour_frac / 24.0),
                np.cos(2.0 * math.pi * hour_frac / 24.0),
                np.sin(2.0 * math.pi * doy / 365.25),
                np.cos(2.0 * math.pi * doy / 365.25),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
    )


def linked_chains(records, *, step_time_ns, max_time_error_ns=None):
    if max_time_error_ns is None:
        max_time_error_ns = int(step_time_ns) / 3

    ordered = sorted(records, key=lambda r: (r.timestamp_ns, r.point_id_start))
    preds_by_end = {}
    for idx, record in enumerate(ordered):
        preds_by_end.setdefault(record.point_id_end, []).append(idx)

    predecessor = [-1] * len(ordered)
    successor = [-1] * len(ordered)
    for idx, record in enumerate(ordered):
        desired_prev_ts = int(record.timestamp_ns) - int(step_time_ns)
        candidates = [
            cand_idx
            for cand_idx in preds_by_end.get(record.point_id_start, [])
            if ordered[cand_idx].timestamp_ns < record.timestamp_ns
            and abs(int(ordered[cand_idx].timestamp_ns) - desired_prev_ts) <= max_time_error_ns
        ]
        if not candidates:
            continue
        best_idx = min(
            candidates,
            key=lambda cand_idx: (
                abs(int(ordered[cand_idx].timestamp_ns) - desired_prev_ts),
                -int(ordered[cand_idx].timestamp_ns),
                int(ordered[cand_idx].point_id_start),
            ),
        )
        predecessor[idx] = best_idx
        if successor[best_idx] != -1:
            raise ValueError("Chain construction produced multiple successors")
        successor[best_idx] = idx

    chains = []
    visited = set()
    for root_idx, pred_idx in enumerate(predecessor):
        if pred_idx != -1:
            continue
        chain = []
        idx = root_idx
        while idx != -1 and idx not in visited:
            visited.add(idx)
            chain.append(ordered[idx])
            idx = successor[idx]
        if chain:
            chains.append(chain)
    return chains


def windows_for_chain(chain, *, sequence_len, target_split, window_mode):
    windows = []
    if window_mode == "sliding":
        if len(chain) >= sequence_len:
            starts = range(len(chain) - sequence_len + 1)
            slices = [chain[start : start + sequence_len] for start in starts]
        else:
            slices = [chain]
        for window in slices:
            loss_offsets = [idx for idx, record in enumerate(window) if record.split_key == target_split]
            if loss_offsets:
                windows.append((window, loss_offsets, [None] * len(window)))
        return windows

    if window_mode == "target_last":
        for target_idx, record in enumerate(chain):
            if record.split_key != target_split:
                continue
            start = max(0, target_idx - sequence_len + 1)
            window = chain[start : target_idx + 1]
            windows.append((window, [len(window) - 1], [None] * len(window)))
        return windows

    raise ValueError(f"Unknown window_mode={window_mode!r}")


@dataclass(frozen=True)
class WindowItem:
    records: list
    loss_offsets: list[int]
    prev_records: list


class AllStudyStepSequenceDataset(Dataset):
    def __init__(
        self,
        *,
        studies,
        timescale_key,
        split,
        sequence_len,
        output_hw,
        taxonomy: TaxonomyVocabulary,
        context_splits=None,
        window_mode="sliding",
    ):
        self.target_split = str(split)
        self.context_splits = list(dict.fromkeys([str(x) for x in (context_splits or [split])]))
        if self.target_split not in self.context_splits:
            self.context_splits.append(self.target_split)
        self.sequence_len = int(sequence_len)
        self.output_hw = tuple(output_hw)
        self.window_mode = str(window_mode)
        self.taxonomy = taxonomy
        self.study_ids = []
        self.chips = []
        self.meta = []
        self.windows = []
        self.skipped = []
        self.band_ids = None

        for study_id in resolve_study_selection(studies):
            study = Study(study_id)
            timescale = bench_config.resolve_timescale(timescale_key, study_id=study_id)
            step_time_ns = int(timescale["step_time_s"]) * 1_000_000_000
            base_config = load_layers_config(paths.repo_root() / str(timescale["layers_config"]))
            alphaearth_config = replace(base_config, layers=["alphaearth_embeddings"])
            plan = REGISTRY.resolve(alphaearth_config)
            records_by_group = {}

            for split_key in self.context_splits:
                try:
                    chips = ChipDataset(
                        study_dir=study.study_dir,
                        trajectories_path=study.trajectories_path,
                        split=split_key,
                        selected_splits=self.context_splits,
                        plan=plan,
                        output_hw=self.output_hw,
                        normalize=False,
                        mode="steps",
                    )
                except ValueError as exc:
                    msg = str(exc)
                    if (
                        "No valid step starts" in msg
                        or "No rows found" in msg
                        or "requires a non-empty train split" in msg
                        or "No valid interval step lengths computed" in msg
                    ):
                        continue
                    raise

                band_ids = plan.band_ids_in_order()
                if self.band_ids is None:
                    self.band_ids = band_ids
                elif band_ids != self.band_ids:
                    raise ValueError(f"AlphaEarth band ids differ for study {study_id}")

                steps = chips.step_starts_df.reset_index(drop=True).copy()
                taxon_by_point = chips.df.drop_duplicates(POINT_ID_COL).set_index(POINT_ID_COL)[TAXON_COL]
                steps["taxon_name"] = steps["point_id_start"].map(taxon_by_point).astype(str).str.strip()
                missing_taxa = sorted(set(steps["taxon_name"]) - set(self.taxonomy.by_input))
                if missing_taxa:
                    raise KeyError(f"taxonomy vocabulary missing taxa for {study_id}: {missing_taxa}")

                node_rows, rank_rows, known_rows = [], [], []
                for taxon_name in steps["taxon_name"]:
                    node_ids, rank_ids, known = self.taxonomy.encode(taxon_name)
                    node_rows.append(node_ids)
                    rank_rows.append(rank_ids)
                    known_rows.append(known)

                chip_idx = len(self.chips)
                self.chips.append(chips)
                self.meta.append(
                    {
                        "study_id": study_id,
                        "split_key": split_key,
                        "time_features": time_features(steps["timestamp"]),
                        "taxon_node_ids": torch.stack(node_rows),
                        "taxon_rank_ids": torch.stack(rank_rows),
                        "taxon_known_mask": torch.stack(known_rows),
                        "individual_id": steps[INDIVIDUAL_COL].astype(str).tolist(),
                        "taxon_name": steps["taxon_name"].tolist(),
                    }
                )

                for row_idx, row in steps.iterrows():
                    record = StepRecord(
                        chip_idx=chip_idx,
                        row_idx=int(row_idx),
                        split_key=split_key,
                        point_id_start=int(row["point_id_start"]),
                        point_id_end=int(row["point_id_end"]),
                        timestamp_ns=int(pd.Timestamp(row["timestamp"]).value),
                    )
                    key = (str(row[INDIVIDUAL_COL]), int(row["burst_id"]))
                    records_by_group.setdefault(key, []).append(record)

            study_windows = []
            for records in records_by_group.values():
                for chain in linked_chains(records, step_time_ns=step_time_ns):
                    prev_by_record = {id(record): None for record in chain}
                    for i in range(1, len(chain)):
                        prev_by_record[id(chain[i])] = chain[i - 1]
                    for window, loss_offsets, _prevs in windows_for_chain(
                        chain,
                        sequence_len=self.sequence_len,
                        target_split=self.target_split,
                        window_mode=self.window_mode,
                    ):
                        study_windows.append(
                            WindowItem(
                                records=window,
                                loss_offsets=loss_offsets,
                                prev_records=[prev_by_record[id(record)] for record in window],
                            )
                        )

            if not study_windows:
                self.skipped.append((study_id, f"no {self.target_split} {self.window_mode} windows"))
                continue

            self.study_ids.append(study_id)
            self.windows.extend(study_windows)

        if not self.windows:
            raise ValueError(f"No {self.target_split!r} sequence windows found for studies={studies!r}")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        item = self.windows[int(idx)]
        window = item.records
        loss_offsets = item.loss_offsets
        n = len(window)
        pad = self.sequence_len - n

        rows = [self.chips[record.chip_idx][record.row_idx] for record in window]
        env = torch.stack([row[0] for row in rows])
        y = torch.stack([row[2] for row in rows])

        if pad:
            env = torch.cat([env, torch.zeros((pad, *env.shape[1:]), dtype=env.dtype)])
            y = torch.cat([y, torch.zeros((pad, *y.shape[1:]), dtype=y.dtype)])

        time = torch.zeros((self.sequence_len, 4), dtype=torch.float32)
        movement_features = torch.zeros((self.sequence_len, 4), dtype=torch.float32)
        taxon_node_ids = torch.zeros((self.sequence_len, len(TAXONOMY_RANKS)), dtype=torch.long)
        taxon_rank_ids = torch.arange(len(TAXONOMY_RANKS), dtype=torch.long).expand(self.sequence_len, -1).clone()
        taxon_known_mask = torch.zeros((self.sequence_len, len(TAXONOMY_RANKS)), dtype=torch.bool)
        individual_id = []
        taxon_name = []

        for t, record in enumerate(window):
            meta = self.meta[record.chip_idx]
            row_idx = int(record.row_idx)
            step_row = self.chips[record.chip_idx].step_starts_df.iloc[row_idx]
            prev_record = item.prev_records[t]
            if prev_record is None:
                prev_length_m = 0.0
                prev_duration_s = 0.0
            else:
                prev_row = self.chips[prev_record.chip_idx].step_starts_df.iloc[int(prev_record.row_idx)]
                prev_length_m = float(prev_row["step_length_m"])
                prev_duration_s = float(prev_row["actual_step_time_s"])
            movement_features[t] = torch.tensor(
                [
                    math.sin(float(step_row["start_bearing"])),
                    math.cos(float(step_row["start_bearing"])),
                    math.log1p(prev_length_m),
                    math.log1p(prev_duration_s),
                ],
                dtype=torch.float32,
            )
            time[t] = meta["time_features"][row_idx]
            taxon_node_ids[t] = meta["taxon_node_ids"][row_idx]
            taxon_rank_ids[t] = meta["taxon_rank_ids"][row_idx]
            taxon_known_mask[t] = meta["taxon_known_mask"][row_idx]
            individual_id.append(meta["individual_id"][row_idx])
            taxon_name.append(meta["taxon_name"][row_idx])

        individual_id += [""] * pad
        taxon_name += [""] * pad
        real_mask = torch.zeros((self.sequence_len,), dtype=torch.bool)
        real_mask[:n] = True
        loss_positions = torch.zeros((self.sequence_len,), dtype=torch.bool)
        loss_positions[loss_offsets] = True
        target_valid = real_mask & y.reshape(self.sequence_len, -1).sum(dim=1).eq(1.0)
        loss_mask = target_valid & loss_positions
        target_loc_rowmajor = y.reshape(self.sequence_len, -1).argmax(dim=1).long()
        target_loc_rowmajor[~target_valid] = 0

        return {
            "x": env.contiguous(),
            "target_loc_rowmajor": target_loc_rowmajor,
            "loss_mask": loss_mask,
            "time_features": time,
            "movement_features": movement_features,
            "scale_features": torch.tensor(
                [math.log(float(self.chips[window[0].chip_idx].pixel_size_m))],
                dtype=torch.float32,
            ),
            "taxon_node_ids": taxon_node_ids,
            "taxon_rank_ids": taxon_rank_ids,
            "taxon_known_mask": taxon_known_mask,
            "study_id": self.meta[window[0].chip_idx]["study_id"],
            "individual_id": individual_id,
            "taxon_name": taxon_name,
            "band_ids": list(self.band_ids),
        }


def collate_step_sequences(items):
    tensor_keys = [
        "x",
        "target_loc_rowmajor",
        "loss_mask",
        "time_features",
        "movement_features",
        "scale_features",
        "taxon_node_ids",
        "taxon_rank_ids",
        "taxon_known_mask",
    ]
    batch = {key: torch.stack([item[key] for item in items]) for key in tensor_keys}
    batch["study_id"] = [item["study_id"] for item in items]
    batch["individual_id"] = [item["individual_id"] for item in items]
    batch["taxon_name"] = [item["taxon_name"] for item in items]
    batch["band_ids"] = items[0]["band_ids"]
    return batch
