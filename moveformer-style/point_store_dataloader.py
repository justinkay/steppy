from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyproj import Transformer
from torch.utils.data import DataLoader, Dataset

from movebench.features.manifest import read_manifest
from movebench.features.points import PointStoreReader, point_store_train_stats_path


TRAIN_SPLIT = "train"
VAL_SPLIT = "test_temporal"
WGS84_TO_METERS = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)


def format_step_time_s(step_time_s: int) -> str:
    step_time_s = int(step_time_s)
    if step_time_s % 86400 == 0:
        return f"{step_time_s // 86400}d"
    if step_time_s % 3600 == 0:
        return f"{step_time_s // 3600}h"
    if step_time_s % 60 == 0:
        return f"{step_time_s // 60}m"
    return f"{step_time_s}s"


def candidate_offsets_m(start_lon, start_lat, candidate_lon, candidate_lat):
    start_lon = start_lon.cpu().numpy().astype(np.float64)
    start_lat = start_lat.cpu().numpy().astype(np.float64)
    candidate_lon = candidate_lon.cpu().numpy().astype(np.float64)
    candidate_lat = candidate_lat.cpu().numpy().astype(np.float64)

    start_x, start_y = WGS84_TO_METERS.transform(start_lon, start_lat)
    cand_x, cand_y = WGS84_TO_METERS.transform(candidate_lon.reshape(-1), candidate_lat.reshape(-1))

    start_x = torch.from_numpy(np.asarray(start_x, dtype=np.float32))
    start_y = torch.from_numpy(np.asarray(start_y, dtype=np.float32))
    cand_x = torch.from_numpy(np.asarray(cand_x, dtype=np.float32).reshape(candidate_lon.shape))
    cand_y = torch.from_numpy(np.asarray(cand_y, dtype=np.float32).reshape(candidate_lat.shape))
    return cand_x - start_x[:, None], cand_y - start_y[:, None], start_x, start_y


def cyclic_time_features(timestamp_ns):
    ts = pd.to_datetime(timestamp_ns.cpu().numpy().astype(np.int64))
    hour = (ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0 + ts.second.to_numpy() / 3600.0) / 24.0
    doy = (ts.dayofyear.to_numpy() - 1) / 365.25
    return torch.from_numpy(
        np.stack(
            [
                np.sin(2.0 * np.pi * hour),
                np.cos(2.0 * np.pi * hour),
                np.sin(2.0 * np.pi * doy),
                np.cos(2.0 * np.pi * doy),
            ],
            axis=-1,
        ).astype(np.float32)
    )


def local_mean_time_features(timestamp_ns, longitude):
    ts = pd.to_datetime(timestamp_ns.cpu().numpy().astype(np.int64))
    hour = (ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0 + ts.second.to_numpy() / 3600.0) / 24.0
    longitude = longitude.cpu().numpy().astype(np.float64)
    lmt = 2.0 * np.pi * (hour + longitude / 360.0)
    return torch.from_numpy(
        np.stack(
            [
                np.sin(lmt),
                np.cos(lmt),
            ],
            axis=-1,
        ).astype(np.float32)
    )


@dataclass(frozen=True)
class _StoreSpec:
    study_dir: Path
    store_dir: Path
    manifest_path: Path
    study_id: str
    split: str
    step_time_s: int
    rasters_hash: str
    sampler_hash: str
    points_per_step: int
    choice_policy: str
    band_ids: tuple[str, ...]
    categorical_band_ids: frozenset[str]
    manifest: object


def _load_store_specs(manifest_paths):
    specs = []
    for manifest_path in manifest_paths:
        manifest_path = Path(manifest_path)
        manifest = read_manifest(manifest_path)
        specs.append(
            _StoreSpec(
                study_dir=manifest_path.parents[5],
                store_dir=manifest_path.parent,
                manifest_path=manifest_path,
                study_id=str(manifest.study_id),
                split=str(manifest.split),
                step_time_s=int(manifest.extraction["step_time_s"]),
                rasters_hash=str(manifest.rasters_hash),
                sampler_hash=str(manifest.sampler_hash),
                points_per_step=int(manifest.points_per_step),
                choice_policy=str(manifest.extraction.get("choice_policy", "")),
                band_ids=tuple(
                    str(band_id)
                    for layer in manifest.layers.values()
                    for band_id in layer["band_ids"]
                ),
                categorical_band_ids=frozenset(
                    str(band_id)
                    for band_id, meta in manifest.bands.items()
                    if bool(meta["categorical"])
                ),
                manifest=manifest,
            )
        )
    return specs


def _build_band_schema(specs):
    all_band_ids = []
    seen = set()
    categorical_band_ids = set()
    for spec in specs:
        for band_id in spec.band_ids:
            if band_id not in seen:
                seen.add(band_id)
                all_band_ids.append(band_id)
        categorical_band_ids |= spec.categorical_band_ids
    return {
        "all_band_ids": all_band_ids,
        "continuous_band_ids": [band_id for band_id in all_band_ids if band_id not in categorical_band_ids],
        "categorical_band_ids": [band_id for band_id in all_band_ids if band_id in categorical_band_ids],
    }


def _compute_continuous_norm_stats(train_specs, continuous_band_ids):
    if not continuous_band_ids:
        return torch.zeros(0, dtype=torch.float32), torch.ones(0, dtype=torch.float32), 0

    stats_train_specs = []
    skipped_train_specs = 0
    for spec in train_specs:
        stats_path = point_store_train_stats_path(
            study_dir=spec.study_dir,
            rasters_hash=spec.rasters_hash,
            sampler_hash=spec.sampler_hash,
        )
        if stats_path.exists():
            stats_train_specs.append(spec)
        else:
            skipped_train_specs += 1

    if skipped_train_specs:
        print(f"Skipping {skipped_train_specs} train stores when computing global normalization stats")
    if not stats_train_specs:
        raise ValueError("No train point stores with train_stats.json were found for this timescale.")

    weighted_sum = torch.zeros(len(continuous_band_ids), dtype=torch.float64)
    weighted_second_moment = torch.zeros(len(continuous_band_ids), dtype=torch.float64)
    total_count = torch.zeros(len(continuous_band_ids), dtype=torch.float64)

    for spec in stats_train_specs:
        stats_path = point_store_train_stats_path(
            study_dir=spec.study_dir,
            rasters_hash=spec.rasters_hash,
            sampler_hash=spec.sampler_hash,
        )
        with open(stats_path, "r", encoding="utf-8") as handle:
            band_stats = json.load(handle).get("band_stats", {})

        for band_idx, band_id in enumerate(continuous_band_ids):
            stats = band_stats.get(band_id)
            if stats is None or float(stats.get("count", 0)) <= 0:
                continue
            count = float(stats["count"])
            mean = float(stats["mean"])
            std = float(stats["std"])
            weighted_sum[band_idx] += count * mean
            weighted_second_moment[band_idx] += count * (std * std + mean * mean)
            total_count[band_idx] += count

    mean = torch.zeros(len(continuous_band_ids), dtype=torch.float64)
    std = torch.ones(len(continuous_band_ids), dtype=torch.float64)
    valid = total_count > 0
    mean[valid] = weighted_sum[valid] / total_count[valid]
    std[valid] = (weighted_second_moment[valid] / total_count[valid] - mean[valid] ** 2).clamp_min(1e-6).sqrt()
    return mean.float(), std.float(), skipped_train_specs


@dataclass(frozen=True)
class _ChainRef:
    store_idx: int
    individual_id: str
    burst_id: int
    row_idxs: np.ndarray


@dataclass(frozen=True)
class _WindowRef:
    chain_idx: int
    start: int
    stop: int


def _build_chains(store_idx: int, store: PointStoreReader):
    shared = store.load_shared_rows(
        keys=["individual_id", "burst_id", "timestamp_ns"],
        row_idxs=np.arange(store.n_rows, dtype=np.int64),
    )
    by_key = defaultdict(list)
    for row_idx, (individual_id, burst_id, timestamp_ns) in enumerate(
        zip(
            shared["individual_id"].tolist(),
            shared["burst_id"].to(torch.int64).tolist(),
            shared["timestamp_ns"].to(torch.int64).tolist(),
        )
    ):
        by_key[(str(individual_id), int(burst_id))].append((int(timestamp_ns), int(row_idx)))

    chains = []
    for (individual_id, burst_id), refs in sorted(by_key.items()):
        refs.sort()
        chains.append(
            _ChainRef(
                store_idx=store_idx,
                individual_id=individual_id,
                burst_id=burst_id,
                row_idxs=np.asarray([row_idx for _timestamp_ns, row_idx in refs], dtype=np.int64),
            )
        )
    return chains


def _build_window_catalog(chains, seq_len: int, split: str):
    windows = []
    for chain_idx, chain in enumerate(chains):
        n_steps = len(chain.row_idxs)
        if n_steps == 0:
            continue
        if split == TRAIN_SPLIT:
            if n_steps <= seq_len:
                windows.append(_WindowRef(chain_idx=chain_idx, start=0, stop=n_steps))
            else:
                for start in range(0, n_steps - seq_len + 1):
                    windows.append(_WindowRef(chain_idx=chain_idx, start=start, stop=start + seq_len))
        else:
            for start in range(0, n_steps, seq_len):
                windows.append(_WindowRef(chain_idx=chain_idx, start=start, stop=min(n_steps, start + seq_len)))
    return windows


def _subsample_windows_by_study(windows, chains, specs, *, max_windows_per_study: int, seed: int):
    grouped_indices = defaultdict(list)
    for window_idx, window in enumerate(windows):
        chain = chains[window.chain_idx]
        grouped_indices[specs[chain.store_idx].study_id].append(window_idx)

    selected = []
    for study_id in sorted(grouped_indices):
        study_window_idxs = np.asarray(grouped_indices[study_id], dtype=np.int64)
        if study_window_idxs.size <= max_windows_per_study:
            selected.extend(int(idx) for idx in study_window_idxs.tolist())
            continue

        seed_bytes = f"{int(seed)}::{study_id}".encode("utf-8")
        study_seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], byteorder="big", signed=False)
        rng = np.random.default_rng(study_seed)
        sampled = np.sort(rng.choice(study_window_idxs, size=int(max_windows_per_study), replace=False))
        selected.extend(int(idx) for idx in sampled.tolist())

    selected.sort()
    return [windows[window_idx] for window_idx in selected]


class PointWindowDataset(Dataset):
    def __init__(
        self,
        specs,
        *,
        split,
        seq_len,
        band_schema,
        continuous_mean,
        continuous_std,
        max_windows_per_study=None,
        sample_seed=0,
    ):
        self.specs = list(specs)
        self.split = split
        self.seq_len = int(seq_len)
        self.max_windows_per_study = None if max_windows_per_study is None else int(max_windows_per_study)
        self.sample_seed = int(sample_seed)
        self.all_band_ids = list(band_schema["all_band_ids"])
        self.continuous_band_ids = list(band_schema["continuous_band_ids"])
        self.categorical_band_ids = list(band_schema["categorical_band_ids"])
        self.cont_idx = torch.tensor([self.all_band_ids.index(band_id) for band_id in self.continuous_band_ids], dtype=torch.long)
        self.cat_idx = torch.tensor([self.all_band_ids.index(band_id) for band_id in self.categorical_band_ids], dtype=torch.long)
        self.continuous_mean = continuous_mean.float()
        self.continuous_std = continuous_std.float()
        self.target_idx = self.specs[0].points_per_step - 1
        self.candidate_count = self.specs[0].points_per_step

        self.stores = [
            PointStoreReader(store_dir=spec.store_dir, manifest=spec.manifest)
            for spec in self.specs
        ]
        band_pos = {band_id: idx for idx, band_id in enumerate(self.all_band_ids)}
        self.store_band_ids = []
        self.store_band_pos = []
        for spec in self.specs:
            present = [band_id for band_id in self.all_band_ids if band_id in set(spec.band_ids)]
            self.store_band_ids.append(present)
            self.store_band_pos.append(torch.tensor([band_pos[band_id] for band_id in present], dtype=torch.long))

        self.chains = [chain for store_idx, store in enumerate(self.stores) for chain in _build_chains(store_idx, store)]
        self.windows = _build_window_catalog(self.chains, seq_len=self.seq_len, split=self.split)
        self.full_window_count = len(self.windows)
        if self.max_windows_per_study is not None:
            self.windows = _subsample_windows_by_study(
                self.windows,
                self.chains,
                self.specs,
                max_windows_per_study=self.max_windows_per_study,
                seed=self.sample_seed,
            )
        self.sampled_window_count = len(self.windows)

        self.token_feature_names = [
            "start_x_m",
            "start_y_m",
            "start_lon",
            "start_lat",
            "prev_dx_m",
            "prev_dy_m",
            "prev_step_length_m",
            "prev_turn_angle_rad",
            "sin_hour",
            "cos_hour",
            "sin_doy",
            "cos_doy",
            "time_lmt_sin",
            "time_lmt_cos",
            "tgt_sin_hour",
            "tgt_cos_hour",
            "tgt_sin_doy",
            "tgt_cos_doy",
            "tgt_time_lmt_sin",
            "tgt_time_lmt_cos",
            "delta_time_s",
            *[f"prev_cont::{band_id}" for band_id in self.continuous_band_ids],
            *[f"prev_cat::{band_id}" for band_id in self.categorical_band_ids],
            *[f"prev_cont_valid::{band_id}" for band_id in self.continuous_band_ids],
            *[f"prev_cat_valid::{band_id}" for band_id in self.categorical_band_ids],
            "has_prev_step",
        ]
        self.candidate_feature_names = [
            "cand_dx_m",
            "cand_dy_m",
            "cand_step_length_m",
            "cand_turn_angle_rad",
            *[f"cand_cont::{band_id}" for band_id in self.continuous_band_ids],
            *[f"cand_cat::{band_id}" for band_id in self.categorical_band_ids],
        ]
        self.candidate_raster_valid_feature_names = [
            *[f"cand_cont_valid::{band_id}" for band_id in self.continuous_band_ids],
            *[f"cand_cat_valid::{band_id}" for band_id in self.categorical_band_ids],
        ]
        self.candidate_proposal_feature_names = ["cand_log_q"]

    def __len__(self):
        return len(self.windows)

    def _load_env_valid(self, store_idx, row_idxs):
        band_ids = self.store_band_ids[store_idx]
        if len(band_ids) == len(self.all_band_ids):
            return self.stores[store_idx].load_env_valid_rows(band_ids=band_ids, row_idxs=row_idxs)

        env0, valid0 = self.stores[store_idx].load_env_valid_rows(band_ids=band_ids, row_idxs=row_idxs)
        env = torch.zeros((env0.shape[0], len(self.all_band_ids), env0.shape[2]), dtype=env0.dtype)
        valid = torch.zeros((valid0.shape[0], len(self.all_band_ids), valid0.shape[2]), dtype=valid0.dtype)
        pos = self.store_band_pos[store_idx]
        env[:, pos] = env0
        valid[:, pos] = valid0
        return env, valid

    def _split_and_normalize_env(self, env, valid):
        env = env.float()
        valid = valid.bool()

        if self.cont_idx.numel():
            cont_env = env.index_select(1, self.cont_idx)
            cont_valid = valid.index_select(1, self.cont_idx)
            cont_env = torch.where(
                cont_valid,
                (cont_env - self.continuous_mean[None, :, None]) / self.continuous_std[None, :, None],
                torch.zeros_like(cont_env),
            )
            cont_valid = cont_valid.float()
        else:
            cont_env = env.new_zeros((env.shape[0], 0, env.shape[2]))
            cont_valid = env.new_zeros((env.shape[0], 0, env.shape[2]))

        if self.cat_idx.numel():
            cat_env = env.index_select(1, self.cat_idx)
            cat_valid = valid.index_select(1, self.cat_idx)
            cat_env = torch.where(cat_valid, cat_env, torch.zeros_like(cat_env))
            cat_valid = cat_valid.float()
        else:
            cat_env = env.new_zeros((env.shape[0], 0, env.shape[2]))
            cat_valid = env.new_zeros((env.shape[0], 0, env.shape[2]))

        return cont_env, cont_valid, cat_env, cat_valid

    def _proposal_log_q(self, spec, step_length, turn_angle):
        sampler = getattr(spec.manifest, "sampler", {})
        gamma = sampler.get("gamma") if isinstance(sampler.get("gamma"), dict) else None
        vonmises = sampler.get("vonmises") if isinstance(sampler.get("vonmises"), dict) else None
        gamma_params = gamma.get("params") if gamma is not None else None
        vonmises_params = vonmises.get("params") if vonmises is not None else None
        is_parametric = str(sampler.get("type", "")) == "parametric"
        has_gamma = bool(gamma and gamma.get("used", False)) and isinstance(gamma_params, list) and gamma_params
        has_vonmises = bool(vonmises and vonmises.get("used", False)) and isinstance(vonmises_params, list) and vonmises_params
        if not (is_parametric and has_gamma and has_vonmises):
            return torch.zeros_like(step_length)
        gamma_shape, _gamma_loc, gamma_scale = (float(x) for x in gamma_params)
        vm_kappa, vm_loc, vm_scale = (float(x) for x in vonmises_params)
        gamma_log_norm = math.lgamma(gamma_shape) + gamma_shape * math.log(gamma_scale)
        vm_log_norm = math.log(2.0 * math.pi * vm_scale) + (
            torch.log(torch.special.i0e(torch.tensor(vm_kappa, dtype=torch.float64)))
            + abs(vm_kappa)
        ).item()

        step_length = step_length.to(torch.float64)
        turn_angle = turn_angle.to(torch.float64)
        log_q_len = torch.full_like(step_length, -50.0)
        valid_step_length = step_length > 0
        if bool(valid_step_length.any()):
            x = step_length[valid_step_length]
            log_q_len[valid_step_length] = (
                (gamma_shape - 1.0) * torch.log(x)
                - x / gamma_scale
                - gamma_log_norm
            )
        z = (turn_angle - vm_loc) / vm_scale
        log_q_turn = vm_kappa * torch.cos(z) - vm_log_norm
        return torch.nan_to_num(
            (log_q_len + log_q_turn).to(torch.float32),
            nan=0.0,
            posinf=50.0,
            neginf=-50.0,
        )

    def __getitem__(self, idx):
        window = self.windows[idx]
        chain = self.chains[window.chain_idx]
        store = self.stores[chain.store_idx]
        spec = self.specs[chain.store_idx]
        row_idxs = chain.row_idxs[window.start:window.stop]

        shared = store.load_shared_rows(
            keys=["candidate_lon", "candidate_lat", "step_length_m", "turn_angle_rad", "start_lon", "start_lat", "point_id_start", "timestamp_ns", "timestamp_end_ns"],
            row_idxs=row_idxs,
        )
        env, valid = self._load_env_valid(chain.store_idx, row_idxs)

        prev_shared = prev_env = prev_valid = None
        if window.start > 0:
            prev_row_idxs = chain.row_idxs[window.start - 1 : window.start]
            prev_shared = store.load_shared_rows(
                keys=["candidate_lon", "candidate_lat", "step_length_m", "turn_angle_rad", "start_lon", "start_lat"],
                row_idxs=prev_row_idxs,
            )
            prev_env, prev_valid = self._load_env_valid(chain.store_idx, prev_row_idxs)

        cand_dx, cand_dy, start_x, start_y = candidate_offsets_m(
            shared["start_lon"],
            shared["start_lat"],
            shared["candidate_lon"],
            shared["candidate_lat"],
        )
        step_length = shared["step_length_m"].float()
        turn_angle = shared["turn_angle_rad"].float()
        cont_env, cont_valid, cat_env, cat_valid = self._split_and_normalize_env(env, valid)
        cand_cont = cont_env.transpose(1, 2)
        cand_cont_valid = cont_valid.transpose(1, 2)
        cand_cat = cat_env.transpose(1, 2)
        cand_cat_valid = cat_valid.transpose(1, 2)
        seq_len = len(row_idxs)
        candidate_features = torch.cat(
            [
                torch.stack([cand_dx, cand_dy, step_length, turn_angle], dim=-1),
                cand_cont,
                cand_cat,
            ],
            dim=-1,
        )
        candidate_raster_valid = torch.cat([cand_cont_valid, cand_cat_valid], dim=-1)
        candidate_proposal_features = self._proposal_log_q(spec, step_length, turn_angle).unsqueeze(-1)
        candidate_mask = torch.ones((seq_len, self.candidate_count), dtype=torch.bool)
        prev_dx = torch.zeros(seq_len, dtype=torch.float32)
        prev_dy = torch.zeros(seq_len, dtype=torch.float32)
        prev_step_length = torch.zeros(seq_len, dtype=torch.float32)
        prev_turn_angle = torch.zeros(seq_len, dtype=torch.float32)
        prev_cont = torch.zeros((seq_len, len(self.continuous_band_ids)), dtype=torch.float32)
        prev_cat = torch.zeros((seq_len, len(self.categorical_band_ids)), dtype=torch.float32)
        prev_cont_valid = torch.zeros((seq_len, len(self.continuous_band_ids)), dtype=torch.float32)
        prev_cat_valid = torch.zeros((seq_len, len(self.categorical_band_ids)), dtype=torch.float32)
        has_prev_step = torch.zeros((seq_len, 1), dtype=torch.float32)

        if seq_len > 1:
            prev_dx[1:] = cand_dx[:-1, self.target_idx]
            prev_dy[1:] = cand_dy[:-1, self.target_idx]
            prev_step_length[1:] = step_length[:-1, self.target_idx]
            prev_turn_angle[1:] = turn_angle[:-1, self.target_idx]
            if self.cont_idx.numel():
                prev_cont[1:] = cand_cont[:-1, self.target_idx]
                prev_cont_valid[1:] = cand_cont_valid[:-1, self.target_idx]
            if self.cat_idx.numel():
                prev_cat[1:] = cand_cat[:-1, self.target_idx]
                prev_cat_valid[1:] = cand_cat_valid[:-1, self.target_idx]
            has_prev_step[1:, 0] = 1.0

        if prev_shared is not None:
            prev_cand_dx, prev_cand_dy, _prev_x, _prev_y = candidate_offsets_m(
                prev_shared["start_lon"],
                prev_shared["start_lat"],
                prev_shared["candidate_lon"],
                prev_shared["candidate_lat"],
            )
            prev_step_length[0] = prev_shared["step_length_m"][0, self.target_idx]
            prev_turn_angle[0] = prev_shared["turn_angle_rad"][0, self.target_idx]
            prev_dx[0] = prev_cand_dx[0, self.target_idx]
            prev_dy[0] = prev_cand_dy[0, self.target_idx]
            prev_cont_env, prev_cont_valid0, prev_cat_env, prev_cat_valid0 = self._split_and_normalize_env(prev_env, prev_valid)
            if self.cont_idx.numel():
                prev_cont[0] = prev_cont_env[0, :, self.target_idx]
                prev_cont_valid[0] = prev_cont_valid0[0, :, self.target_idx]
            if self.cat_idx.numel():
                prev_cat[0] = prev_cat_env[0, :, self.target_idx]
                prev_cat_valid[0] = prev_cat_valid0[0, :, self.target_idx]
            has_prev_step[0, 0] = 1.0

        target_lon = shared["candidate_lon"][:, self.target_idx]
        time_features = cyclic_time_features(shared["timestamp_ns"])
        time_lmt = local_mean_time_features(shared["timestamp_ns"], shared["start_lon"])
        target_time_features = cyclic_time_features(shared["timestamp_end_ns"])
        target_time_lmt = local_mean_time_features(shared["timestamp_end_ns"], target_lon)
        delta_time_s = ((shared["timestamp_end_ns"] - shared["timestamp_ns"]).to(torch.float32) / 1_000_000_000.0).unsqueeze(-1)

        token_features = torch.cat(
            [
                torch.stack([start_x - start_x[0], start_y - start_y[0]], dim=-1),
                torch.stack([shared["start_lon"].float(), shared["start_lat"].float()], dim=-1),
                torch.stack([prev_dx, prev_dy, prev_step_length, prev_turn_angle], dim=-1),
                time_features,
                time_lmt,
                target_time_features,
                target_time_lmt,
                delta_time_s,
                prev_cont,
                prev_cat,
                prev_cont_valid,
                prev_cat_valid,
                has_prev_step,
            ],
            dim=-1,
        )

        return {
            "token_features": token_features,
            "candidate_features": candidate_features,
            "candidate_raster_valid": candidate_raster_valid,
            "candidate_proposal_features": candidate_proposal_features,
            "candidate_mask": candidate_mask,
            "target_index": torch.full((seq_len,), self.target_idx, dtype=torch.long),
            "step_mask": torch.ones(seq_len, dtype=torch.bool),
            "point_id_start": shared["point_id_start"].long(),
            "timestamp_ns": shared["timestamp_ns"].long(),
            "study_id": spec.study_id,
            "split": spec.split,
            "individual_id": chain.individual_id,
            "burst_id": torch.tensor(chain.burst_id, dtype=torch.long),
        }


def collate_point_windows(examples):
    batch_size = len(examples)
    max_len = max(example["token_features"].shape[0] for example in examples)
    candidate_count = examples[0]["candidate_features"].shape[1]
    token_dim = examples[0]["token_features"].shape[1]
    candidate_dim = examples[0]["candidate_features"].shape[2]
    candidate_valid_dim = examples[0]["candidate_raster_valid"].shape[2]
    candidate_proposal_dim = examples[0]["candidate_proposal_features"].shape[2]

    token_features = torch.zeros((batch_size, max_len, token_dim), dtype=torch.float32)
    candidate_features = torch.zeros((batch_size, max_len, candidate_count, candidate_dim), dtype=torch.float32)
    candidate_raster_valid = torch.zeros((batch_size, max_len, candidate_count, candidate_valid_dim), dtype=torch.float32)
    candidate_proposal_features = torch.zeros((batch_size, max_len, candidate_count, candidate_proposal_dim), dtype=torch.float32)
    candidate_mask = torch.zeros((batch_size, max_len, candidate_count), dtype=torch.bool)
    target_index = torch.full((batch_size, max_len), -1, dtype=torch.long)
    step_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    point_id_start = torch.full((batch_size, max_len), -1, dtype=torch.long)
    timestamp_ns = torch.zeros((batch_size, max_len), dtype=torch.long)
    burst_id = torch.zeros(batch_size, dtype=torch.long)
    study_id, split, individual_id = [], [], []

    for batch_idx, example in enumerate(examples):
        seq_len = example["token_features"].shape[0]
        token_features[batch_idx, :seq_len] = example["token_features"]
        candidate_features[batch_idx, :seq_len] = example["candidate_features"]
        candidate_raster_valid[batch_idx, :seq_len] = example["candidate_raster_valid"]
        candidate_proposal_features[batch_idx, :seq_len] = example["candidate_proposal_features"]
        candidate_mask[batch_idx, :seq_len] = example["candidate_mask"]
        target_index[batch_idx, :seq_len] = example["target_index"]
        step_mask[batch_idx, :seq_len] = example["step_mask"]
        point_id_start[batch_idx, :seq_len] = example["point_id_start"]
        timestamp_ns[batch_idx, :seq_len] = example["timestamp_ns"]
        burst_id[batch_idx] = example["burst_id"]
        study_id.append(example["study_id"])
        split.append(example["split"])
        individual_id.append(example["individual_id"])

    return {
        "token_features": token_features,
        "candidate_features": candidate_features,
        "candidate_raster_valid": candidate_raster_valid,
        "candidate_proposal_features": candidate_proposal_features,
        "candidate_mask": candidate_mask,
        "target_index": target_index,
        "step_mask": step_mask,
        "point_id_start": point_id_start,
        "timestamp_ns": timestamp_ns,
        "study_id": study_id,
        "split": split,
        "individual_id": individual_id,
        "burst_id": burst_id,
    }


def build_timescale_bundle(
    manifest_paths,
    *,
    seq_len=64,
    batch_size=8,
    num_workers=0,
    loader_prefetch_factor=2,
    train_split=TRAIN_SPLIT,
    val_split=VAL_SPLIT,
    val_max_windows_per_study=100,
    val_sample_seed=0,
):
    specs = _load_store_specs(manifest_paths)
    if not specs:
        raise ValueError("Need at least one manifest path for a timescale bundle.")
    if len({spec.step_time_s for spec in specs}) != 1:
        raise ValueError("All manifest paths in a bundle must share the same step_time_s.")
    if len({spec.points_per_step for spec in specs}) != 1:
        raise ValueError("All manifest paths in a bundle must share the same points_per_step.")
    if len({spec.choice_policy for spec in specs}) != 1:
        raise ValueError("All manifest paths in a bundle must share the same choice_policy.")
    if specs[0].choice_policy != "last_is_true":
        raise ValueError(f"This notebook assumes the true endpoint is the last candidate, got choice_policy={specs[0].choice_policy!r}.")

    train_specs = [spec for spec in specs if spec.split == train_split]
    val_specs = [spec for spec in specs if spec.split == val_split]
    if not train_specs:
        raise ValueError("Need at least one train point store to build a bundle.")

    band_schema = _build_band_schema(train_specs + val_specs)
    continuous_mean, continuous_std, skipped_train_specs = _compute_continuous_norm_stats(
        train_specs,
        band_schema["continuous_band_ids"],
    )

    train_dataset = PointWindowDataset(
        train_specs,
        split=train_split,
        seq_len=seq_len,
        band_schema=band_schema,
        continuous_mean=continuous_mean,
        continuous_std=continuous_std,
    )
    val_dataset = None if not val_specs else PointWindowDataset(
        val_specs,
        split=val_split,
        seq_len=seq_len,
        band_schema=band_schema,
        continuous_mean=continuous_mean,
        continuous_std=continuous_std,
        max_windows_per_study=val_max_windows_per_study,
        sample_seed=val_sample_seed,
    )

    prefetch_factor = None if int(num_workers) <= 0 else int(loader_prefetch_factor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_point_windows,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(num_workers),
        prefetch_factor=prefetch_factor,
    )
    val_loader = None if val_dataset is None else DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_point_windows,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(num_workers),
        prefetch_factor=prefetch_factor,
    )

    return {
        "step_time_s": specs[0].step_time_s,
        "timescale": format_step_time_s(specs[0].step_time_s),
        "band_schema": band_schema,
        "continuous_mean": continuous_mean,
        "continuous_std": continuous_std,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "token_feature_names": train_dataset.token_feature_names,
        "candidate_feature_names": train_dataset.candidate_feature_names,
        "candidate_raster_valid_feature_names": train_dataset.candidate_raster_valid_feature_names,
        "candidate_proposal_feature_names": train_dataset.candidate_proposal_feature_names,
        "skipped_train_stores_missing_stats": skipped_train_specs,
    }


def describe_bundle(bundle):
    train_dataset = bundle["train_dataset"]
    val_dataset = bundle["val_dataset"]
    return {
        "timescale": bundle["timescale"],
        "candidate_count": train_dataset.candidate_count,
        "token_dim": len(bundle["token_feature_names"]),
        "candidate_dim": len(bundle["candidate_feature_names"]),
        "train_studies": len({spec.study_id for spec in train_dataset.specs}),
        "val_studies": 0 if val_dataset is None else len({spec.study_id for spec in val_dataset.specs}),
        "train_chains": len(train_dataset.chains),
        "val_chains": 0 if val_dataset is None else len(val_dataset.chains),
        "train_windows": len(train_dataset),
        "val_windows": 0 if val_dataset is None else len(val_dataset),
        "val_windows_full": 0 if val_dataset is None else val_dataset.full_window_count,
        "continuous_bands": len(bundle["band_schema"]["continuous_band_ids"]),
        "categorical_bands": len(bundle["band_schema"]["categorical_band_ids"]),
        "skipped_train_stores_missing_stats": bundle["skipped_train_stores_missing_stats"],
    }
