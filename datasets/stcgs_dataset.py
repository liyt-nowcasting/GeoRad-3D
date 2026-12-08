import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


GEOM_IDX = np.array([0, 1, 2, 9, 10, 11, 12, 13, 14, 15], dtype=np.int64)
RAD_IDX = np.array([3, 4, 5, 6, 7, 8], dtype=np.int64)


RAD_KEYS = ["Z_H", "SW", "AzShr", "Div", "Z_DR", "K_DP"]
RAD_SCALE = np.array([70, 20, 0.02, 0.02, 20, 50], dtype=np.float32).reshape(-1, 1, 1, 1)


def seq_str(seq_name: str) -> str:
    # nexrad_3d_v4_2_20220305T180000Z
    seq_text = seq_name.split("_")[-1]
    return seq_text[0:8] + seq_text[9:13]


class GaussiansDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        json_path: str,
        mode: str,
        seq_len: int = 25,
        hdf_path: str = "",
        return_dict: bool = True,
    ) -> None:
        super().__init__()
        assert mode in ["train", "val", "test"]

        with open(json_path, "r") as f:
            data = json.load(f)
            self.seqs = data[mode]

        dataset_dir = Path(dataset_dir)
        self.indices_path = dataset_dir / "sorted_indices.hdf5"
        statistic = np.load(dataset_dir / "statistics.npz")
        self.statistic = {
            "mean": torch.from_numpy(statistic["mean"]).float(),
            "std": torch.from_numpy(statistic["std"]).float(),
            "delta_mean": torch.from_numpy(statistic["delta_mean"]).float(),
            "delta_std": torch.from_numpy(statistic["delta_std"]).float(),
        }
        self.dataset_dir = dataset_dir
        self.mode = mode
        self.seq_len = seq_len
        self.hdf_path = hdf_path
        self.return_dict = return_dict
        self.load_raw = bool(hdf_path)
        self.M = get_vertical_interpolation_matrix()

        self.geom_idx = torch.from_numpy(GEOM_IDX).long()
        self.rad_idx = torch.from_numpy(RAD_IDX).long()
        self.geom_mean = self.statistic["mean"][self.geom_idx]
        self.geom_std = self.statistic["std"][self.geom_idx]
        self.rad_mean = self.statistic["mean"][self.rad_idx]
        self.rad_std = self.statistic["std"][self.rad_idx]
        self.geom_step_mean = self.statistic["delta_mean"][self.geom_idx]
        self.geom_step_std = self.statistic["delta_std"][self.geom_idx]
        self.rad_step_mean = self.statistic["delta_mean"][self.rad_idx]
        self.rad_step_std = self.statistic["delta_std"][self.rad_idx]

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, index: int):
        seq = self.seqs[index]
        seq_data = self._load_gaussian_sequence(seq)
        raw = self._load_raw_sequence(seq) if self.load_raw else None

        if not self.return_dict:
            if self.mode == "test":
                return seq_data, raw, seq
            return seq_data

        item: Dict[str, Union[torch.Tensor, List[str], str, int]] = {
            "points": seq_data,
            "seq": seq,
            "sample_index": int(index),
            "sequence_id": f"{seq_str(seq[0])}-{seq_str(seq[-1])}",
            "first_timestamp": seq[0],
            "last_timestamp": seq[-1],
        }
        if raw is not None:
            item["raw"] = raw
        return item

    def _load_gaussian_sequence(self, seq: List[str]) -> torch.Tensor:
        with h5py.File(self.indices_path, "r") as indice_f:
            indices = indice_f[f"{seq_str(seq[0])}-{seq_str(seq[-1])}"]
            hdf_file = os.path.join(self.dataset_dir, f"sequence_{seq_str(seq[0])}-{seq_str(seq[-1])}.hdf5")
            with h5py.File(hdf_file, "r") as data_f:
                seq_data = []
                for idx in range(self.seq_len):
                    try:
                        data = data_f[f"seq_{idx:0>2d}"][:]
                        data = data[indices]
                        seq_data.append(data)
                    except Exception as e:
                        print(f"Read seq_idx {idx} in {seq_str(seq[0])}-{seq_str(seq[-1])} failed, with error {str(e)}")
                        break

        if len(seq_data) > 1:
            seq_data = np.stack(seq_data, axis=0)
        else:
            seq_data = seq_data[0]
        return torch.from_numpy(seq_data).float()

    def _load_raw_sequence(self, seq: List[str]) -> torch.Tensor:
        data_list = []
        with h5py.File(self.hdf_path, "r") as f:
            for item_name in seq:
                group = f[item_name]
                data = np.stack([group[key][:] for key in RAD_KEYS], axis=0)
                data = data[:, 2:]
                data = data / RAD_SCALE
                data = np.tensordot(self.M, data, axes=([1], [1]))
                data = np.clip(data, -1, 1).transpose(1, 0, 2, 3).astype(np.float32)
                data_list.append(data)

        data = np.stack(data_list, axis=0)
        return torch.from_numpy(data).float()

    # ------------------------------------------------------------------
    # Full state helpers
    # ------------------------------------------------------------------
    def norm_points(self, data: torch.Tensor) -> torch.Tensor:
        return (data - self.statistic["mean"].to(data.device)) / self.statistic["std"].to(data.device)

    def denorm_points(self, data: torch.Tensor) -> torch.Tensor:
        return data * self.statistic["std"].to(data.device) + self.statistic["mean"].to(data.device)

    def norm_delta(self, data: torch.Tensor) -> torch.Tensor:
        return (data - self.statistic["delta_mean"].to(data.device)) / self.statistic["delta_std"].to(data.device)

    def denorm_delta(self, data: torch.Tensor) -> torch.Tensor:
        return data * self.statistic["delta_std"].to(data.device) + self.statistic["delta_mean"].to(data.device)

    # ------------------------------------------------------------------
    # Factorized state helpers
    # ------------------------------------------------------------------
    def split_state(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        geom = torch.cat([points[..., :3], points[..., 9:]], dim=-1)
        rad = points[..., 3:9]
        return geom, rad

    def compose_state(self, geom: torch.Tensor, rad: torch.Tensor) -> torch.Tensor:
        xyz = geom[..., :3]
        scale_rot = geom[..., 3:]
        return torch.cat([xyz, rad, scale_rot], dim=-1)

    def norm_geom(self, geom: torch.Tensor) -> torch.Tensor:
        return (geom - self.geom_mean.to(geom.device)) / self.geom_std.to(geom.device)

    def denorm_geom(self, geom: torch.Tensor) -> torch.Tensor:
        return geom * self.geom_std.to(geom.device) + self.geom_mean.to(geom.device)

    def norm_rad(self, rad: torch.Tensor) -> torch.Tensor:
        return (rad - self.rad_mean.to(rad.device)) / self.rad_std.to(rad.device)

    def denorm_rad(self, rad: torch.Tensor) -> torch.Tensor:
        return rad * self.rad_std.to(rad.device) + self.rad_mean.to(rad.device)

    def norm_geom_step(self, geom_step: torch.Tensor) -> torch.Tensor:
        return (geom_step - self.geom_step_mean.to(geom_step.device)) / self.geom_step_std.to(geom_step.device)

    def denorm_geom_step(self, geom_step: torch.Tensor) -> torch.Tensor:
        return geom_step * self.geom_step_std.to(geom_step.device) + self.geom_step_mean.to(geom_step.device)

    def norm_rad_step(self, rad_step: torch.Tensor) -> torch.Tensor:
        return (rad_step - self.rad_step_mean.to(rad_step.device)) / self.rad_step_std.to(rad_step.device)

    def denorm_rad_step(self, rad_step: torch.Tensor) -> torch.Tensor:
        return rad_step * self.rad_step_std.to(rad_step.device) + self.rad_step_mean.to(rad_step.device)

    def split_geom_components(self, geom: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return geom[..., :3], geom[..., 3:]

    def normalize_z_for_field(self, z: torch.Tensor) -> torch.Tensor:
        z_mean = self.geom_mean[2].to(z.device)
        z_std = self.geom_std[2].to(z.device)
        z_norm = (z - z_mean) / (3.0 * z_std.clamp_min(1e-6))
        return torch.clamp(z_norm, -1.0, 1.0)



def get_vertical_interpolation_matrix() -> np.ndarray:
    idx2hight = {
        0: 1.5,
        1: 2,
        2: 2.5,
        3: 3,
        4: 3.5,
        5: 4,
        6: 4.5,
        7: 5,
        8: 5.5,
        9: 6,
        10: 6.5,
        11: 7,
        12: 8,
        13: 9,
        14: 10,
        15: 11,
        16: 12,
        17: 13,
        18: 14,
        19: 15,
        20: 16,
        21: 17,
        22: 18,
        23: 19,
        24: 20,
        25: 21,
        26: 22,
    }

    original_heights = np.array(list(idx2hight.values()))
    target_heights = np.arange(1.5, 19.5, 0.5)

    lower_indices = np.searchsorted(original_heights, target_heights, side="right") - 1
    upper_indices = lower_indices + 1
    lower_indices = np.clip(lower_indices, 0, len(original_heights) - 1)
    upper_indices = np.clip(upper_indices, 0, len(original_heights) - 1)

    lower_heights = original_heights[lower_indices]
    upper_heights = original_heights[upper_indices]
    epsilon = 1e-10
    heights_diff = upper_heights - lower_heights
    heights_diff[heights_diff == 0] = epsilon
    upper_weight = (target_heights - lower_heights) / heights_diff
    lower_weight = 1 - upper_weight

    M = np.zeros((len(target_heights), len(original_heights)))
    M[np.arange(len(target_heights)), upper_indices] = upper_weight
    M[np.arange(len(target_heights)), lower_indices] = lower_weight
    return M.astype(np.float32)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from tqdm import tqdm

    parser = ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="")
    parser.add_argument("--json_path", type=str, default="")
    parser.add_argument("--hdf_path", type=str, default="")
    args = parser.parse_args()

    dataset = GaussiansDataset(args.dataset_dir, args.json_path, mode="train", hdf_path=args.hdf_path)
    print(len(dataset))
    item = dataset[0]
    data = item["points"] if isinstance(item, dict) else item
    L, N, C = data.shape
    norm_data = dataset.norm_points(data)
    denorm_data = dataset.denorm_points(norm_data)
    print(f"Data shape: {data.shape}")
    print(f"Check norm and denorm: {(denorm_data - data).abs().max() < 1e-5}")
    for _ in tqdm(dataset):
        pass
