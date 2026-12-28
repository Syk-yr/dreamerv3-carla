"""Bench2Drive 0.0.4 PyTorch Datasets for DinoDrift-HR Stage-1 & Stage-2 (zero World4Scorer).

Provides:
  * ``split_clips_by_route``: Strict route-level train/val split (42,925 train / 4,508 val, zero leakage).
  * ``B2DCachedStage1Dataset`` + ``collate_stage1`` + ``gpu_decode_four_view``:
    High-throughput GPU-decoded dataset reading raw 4-Cam JPEG bytes, precomputed ``sidecar_route_tp.npz``,
    ``boxes_sidecar.npz``, ``drivable_sidecar.npy``, ``b2d_bank_f2s.pt``, and packed ``hr_v2_bev18_cache``.
  * ``Bench2DriveHRDataset``: On-the-fly fallback dataset (builds BEV from ``.h5`` maps if cache absent).
"""
from collections import OrderedDict
import gzip
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2 as cv
import numpy as np
import torch
from torch.utils.data import Dataset

from .b2d_bev_builder import OfflineHRv2BEVBuilder, extract_aux_bev_32x32_from_bits, unpack_bev18_bits
from .config import B2D_CAMERA_ORDER, B2D_MODEL_SIZE
from .encoder import preprocess_four_view_rgb

_TOWN_RE = re.compile(r"_(Town\d+(?:HD)?)_")
_ROUTE_RE = re.compile(r"_(Town\d+(?:HD)?)_(Route\d+)_")


def extract_town(clip: str) -> str:
    m = _TOWN_RE.search(clip)
    return m.group(1) if m else clip.split("_")[1]


def extract_scenario(clip: str) -> str:
    m = _TOWN_RE.search(clip)
    return clip[: m.start()] if m else clip.split("_")[0]


def extract_route_key(clip: str) -> str:
    m = _ROUTE_RE.search(clip)
    return f"{m.group(1)}_{m.group(2)}" if m else clip


def split_clips_by_route(
    clips: Iterable[str],
    val_every: int = 20,
    stratify_by_scenario: bool = True,
) -> Tuple[Set[str], Set[str]]:
    """Deterministic route-level train/val split (42,925 train / 4,508 val, zero route leakage)."""
    unique_clips = sorted(set(clips))
    route_to_clips: Dict[str, List[str]] = {}
    for c in unique_clips:
        route_to_clips.setdefault(extract_route_key(c), []).append(c)

    val_routes: Set[str] = set()
    if stratify_by_scenario:
        by_scenario: Dict[str, List[str]] = {}
        for rk, clist in sorted(route_to_clips.items()):
            by_scenario.setdefault(extract_scenario(clist[0]), []).append(rk)
        for scen in sorted(by_scenario):
            rks = sorted(by_scenario[scen])
            picked = rks[::val_every] if len(rks) >= val_every else [rks[0]]
            val_routes.update(picked)
    else:
        rks = sorted(route_to_clips)
        val_routes.update(rks[::val_every])

    val_clips = {c for rk in val_routes for c in route_to_clips[rk]}
    train_clips = set(unique_clips) - val_clips
    return train_clips, val_clips


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def command_to_onehot(cmd: int) -> np.ndarray:
    mapping = {
        0: [1.0, 0.0, 0.0, 0.0],
        1: [0.0, 0.0, 1.0, 0.0],
        2: [0.0, 1.0, 0.0, 0.0],
        3: [0.0, 1.0, 0.0, 0.0],
    }
    return np.array(mapping.get(int(cmd), [0.0, 1.0, 0.0, 0.0]), dtype=np.float32)


def _ego_xy_math(anno: Dict[str, Any]) -> Tuple[float, float]:
    for box in anno.get("bounding_boxes", ()):
        if box.get("class") == "ego_vehicle":
            c = box["center"]
            return float(c[0]), -float(c[1])
    return float(anno["x"]), -float(anno["y"])


def _ego_heading_math(anno: Dict[str, Any]) -> float:
    return math.pi / 2.0 - float(anno["theta"])


def _load_anno(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def build_ego_13d(anno: Dict[str, Any], target_pt: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    speed = float(anno.get("speed", 0.0))
    acc = anno.get("acceleration", [0.0, 0.0, 0.0])
    cmd = int(anno.get("command_near", 4)) - 1
    pose = np.zeros(3, dtype=np.float32)
    vel_local = np.array([speed, 0.0], dtype=np.float32)
    acc_local = np.array([float(acc[0]), -float(acc[1])], dtype=np.float32)
    onehot = command_to_onehot(cmd)
    tp = np.array([float(target_pt[0]), float(target_pt[1])], dtype=np.float32)
    return np.concatenate([pose, vel_local, acc_local, onehot, tp]).astype(np.float32)


class _ClipBEVCacheLRU:
    """Process-local bounded LRU cache for packed ``hr_v2_bev18_cache/<clip>.npz`` files."""

    def __init__(self, cache_dir: Path, max_clips: int = 32):
        self.cache_dir = cache_dir
        self.max_clips = int(max_clips)
        self._store: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def get_frame(self, clip: str, frame_t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        entry = self._store.get(clip)
        if entry is None:
            p = self.cache_dir / f"{clip}.npz"
            with np.load(p, allow_pickle=False) as d:
                fids = d["frame_ids"]
                entry = {
                    "bev_bits": d["bev_bits"],
                    "state": d["state"],
                    "action": d["action"],
                    "idx_map": {int(fid): i for i, fid in enumerate(fids.tolist())},
                }
            self._store[clip] = entry
            if len(self._store) > self.max_clips:
                self._store.popitem(last=False)
        else:
            self._store.move_to_end(clip)
        pos = entry["idx_map"][int(frame_t)]
        return entry["bev_bits"][pos], entry["state"][pos], entry["action"][pos]


class B2DCachedStage1Dataset(Dataset):
    """High-throughput Bench2Drive 0.0.4 dataset for Stage-1 zero-W4S + 42m BEV aux supervision.

    Reads raw JPEG bytes on CPU workers for fast GPU decoding via ``gpu_decode_four_view``.
    Enforces strict route-level train/val split (42,925 train / 4,508 val, zero leakage).
    """

    def __init__(
        self,
        raw_root: str,
        processed_root: str,
        *,
        bev_cache_dir: Optional[str] = None,
        val: bool = False,
        val_every: int = 20,
        stratify_by_scenario: bool = True,
        aux_bev_channels: Sequence[int] = (0, 1, 4, 5, 13, 17),
        load_full_bev: bool = False,
        load_f2s_bank: bool = True,
        lru_clips: int = 32,
        max_samples: Optional[int] = None,
    ):
        self.raw_root = Path(raw_root)
        self.processed_root = Path(processed_root)
        self.aux_bev_channels = tuple(int(c) for c in aux_bev_channels)
        self.load_full_bev = bool(load_full_bev)

        rows = [json.loads(line) for line in open(self.processed_root / "samples.jsonl", encoding="utf-8")]
        sc = np.load(self.processed_root / "sidecar_route_tp.npz", allow_pickle=False)
        self.ego = sc["ego"].astype(np.float32)
        self.fut = sc["fut"].astype(np.float32)
        self.ok = sc["ok"].astype(bool)
        self.tokens = sc["tokens"]
        self.rows = rows

        bz = np.load(self.processed_root / "boxes_sidecar.npz", allow_pickle=False)
        self.boxes = bz["boxes"]
        self.bmask = bz["bmask"]
        self.drivable = np.load(self.processed_root / "drivable_sidecar.npy", mmap_mode="r")

        self.future_bank: Optional[Dict[str, torch.Tensor]] = None
        if load_f2s_bank:
            bp = self.processed_root / "b2d_bank_f2s.pt"
            if bp.is_file():
                self.future_bank = torch.load(bp, map_location="cpu", weights_only=True)

        cache_path = Path(bev_cache_dir) if bev_cache_dir else (self.processed_root / "hr_v2_bev18_cache")
        if not cache_path.is_dir():
            raise FileNotFoundError(f"BEV18 cache directory not found: {cache_path}")
        self._bev_cache_dir = cache_path
        self._lru_clips = int(lru_clips)
        self._bev_lru: Optional[_ClipBEVCacheLRU] = None

        train_clips, val_clips = split_clips_by_route(
            (r["clip"] for r in rows), val_every=val_every, stratify_by_scenario=stratify_by_scenario
        )
        keep = val_clips if val else train_clips
        self.idx = [i for i, r in enumerate(rows) if r["clip"] in keep and bool(self.ok[i])]
        if max_samples is not None:
            self.idx = self.idx[: int(max_samples)]

    def __len__(self) -> int:
        return len(self.idx)

    def _get_lru(self) -> _ClipBEVCacheLRU:
        if self._bev_lru is None:
            self._bev_lru = _ClipBEVCacheLRU(self._bev_cache_dir, max_clips=self._lru_clips)
        return self._bev_lru

    def __getitem__(self, j: int) -> Dict[str, Any]:
        i = self.idx[j]
        r = self.rows[i]
        clip, t = r["clip"], int(r["t"])

        jpgs = []
        cam_root = self.raw_root / clip / "camera"
        for cam in B2D_CAMERA_ORDER:
            with open(cam_root / cam / f"{t:05d}.jpg", "rb") as f:
                jpgs.append(torch.frombuffer(bytearray(f.read()), dtype=torch.uint8))

        bev_bits, hr_state, _ = self._get_lru().get_frame(clip, t)
        aux_32 = extract_aux_bev_32x32_from_bits(bev_bits, self.aux_bev_channels)  # [6, 32, 32] uint8

        item: Dict[str, Any] = {
            "jpgs": jpgs,
            "ego_status": torch.from_numpy(self.ego[i].copy()),              # [13]
            "gt_trajectory": torch.from_numpy(self.fut[i].copy()),           # [8, 3]
            "boxes": torch.from_numpy(np.array(self.boxes[i], copy=True)),   # [9, 24, 5] fp16
            "bmask": torch.from_numpy(np.array(self.bmask[i], copy=True)),   # [9, 24] bool
            "drivable": torch.from_numpy(np.array(self.drivable[i], copy=True)),  # [120, 100] uint8
            "aux_bev_32x32": torch.from_numpy(aux_32),                       # [6, 32, 32] uint8
            "hr_state": torch.from_numpy(hr_state.copy()),                   # [10]
        }
        if self.load_full_bev:
            item["bev_image"] = torch.from_numpy(unpack_bev18_bits(bev_bits))

        if self.future_bank is not None:
            tok = str(self.tokens[i])
            emb = self.future_bank.get(tok)
            if isinstance(emb, torch.Tensor) and emb.shape == (384,):
                e = emb.detach().to(dtype=torch.float16, copy=True)
                valid = bool(e.isfinite().all() and e.float().norm() > 1e-6)
                item["future_dino_2s"] = e if valid else torch.zeros(384, dtype=torch.float16)
                item["future_dino_valid"] = torch.tensor(valid, dtype=torch.bool)
            else:
                item["future_dino_2s"] = torch.zeros(384, dtype=torch.float16)
                item["future_dino_valid"] = torch.tensor(False, dtype=torch.bool)
        return item


def collate_stage1(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"jpgs": [b["jpgs"] for b in batch]}
    for k in batch[0]:
        if k == "jpgs":
            continue
        out[k] = torch.stack([b[k] for b in batch])
    return out


def gpu_decode_four_view(
    jpgs: List[List[torch.Tensor]],
    device: torch.device,
    image_size: Tuple[int, int] = B2D_MODEL_SIZE,
    clamp_val: Optional[float] = 5.0,
) -> torch.Tensor:
    """Decode raw 4-view JPEG bytes on GPU and apply unified ``preprocess_four_view_rgb``."""
    from torchvision.io import decode_jpeg

    flat = [c for sample in jpgs for c in sample]
    try:
        imgs = decode_jpeg(flat, device=device)
    except Exception:
        imgs = [decode_jpeg(b).to(device) for b in flat]
    B = len(jpgs)
    stacked = torch.stack(imgs).view(B, 4, *imgs[0].shape)
    return preprocess_four_view_rgb(stacked, image_size=image_size, clamp_val=clamp_val)


class Bench2DriveHRDataset(Dataset):
    """On-the-fly Bench2Drive 0.0.4 dataset (builds BEV from .h5 maps when cache is not used)."""

    def __init__(
        self,
        raw_root: str,
        processed_root: str,
        map_dirs: Sequence[str],
        *,
        image_size: Tuple[int, int] = B2D_MODEL_SIZE,
        max_samples: Optional[int] = None,
        load_prev_keyframe: bool = True,
        load_sidecars: bool = True,
        load_f2s_bank: bool = False,
    ):
        self.raw_root = Path(raw_root)
        self.processed_root = Path(processed_root)
        self.image_size = image_size
        self.load_prev_keyframe = bool(load_prev_keyframe)
        self.bev_builder = OfflineHRv2BEVBuilder([Path(d) for d in map_dirs])

        index_path = self.processed_root / "samples.jsonl"
        with open(index_path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f]
        if max_samples is not None:
            self.rows = self.rows[: int(max_samples)]

        self.boxes = self.bmask = self.drivable = self.route_tp = None
        if load_sidecars:
            boxes_p = self.processed_root / "boxes_sidecar.npz"
            if boxes_p.is_file():
                d = np.load(boxes_p)
                self.boxes = d["boxes"]
                self.bmask = d["bmask"]
            driv_p = self.processed_root / "drivable_sidecar.npy"
            if driv_p.is_file():
                self.drivable = np.load(driv_p, mmap_mode="r")
            tp_p = self.processed_root / "sidecar_route_tp.npz"
            if tp_p.is_file():
                d_tp = np.load(tp_p)
                self.route_tp = d_tp[list(d_tp.keys())[0]]

        self.f2s_bank: Optional[Dict[str, torch.Tensor]] = None
        if load_f2s_bank:
            bank_p = self.processed_root / "b2d_bank_f2s.pt"
            if bank_p.is_file():
                self.f2s_bank = torch.load(bank_p, map_location="cpu", weights_only=True)
        self._route_cache: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _get_clip_route_carla(self, clip: str) -> np.ndarray:
        if clip in self._route_cache:
            return self._route_cache[clip]
        adir = self.raw_root / clip / "anno"
        frames = sorted(int(p.stem.split(".")[0]) for p in adir.glob("*.json.gz"))
        pts: List[Tuple[float, float]] = []
        for t in frames[::5]:
            a = _load_anno(adir / f"{t:05d}.json.gz")
            nx, ny = float(a.get("x_command_near", a["x"])), float(a.get("y_command_near", a["y"]))
            if not pts or math.hypot(nx - pts[-1][0], ny - pts[-1][1]) > 1.5:
                pts.append((nx, ny))
        if frames:
            a_last = _load_anno(adir / f"{frames[-1]:05d}.json.gz")
            pts.append((float(a_last.get("x_command_far", a_last["x"])), float(a_last.get("y_command_far", a_last["y"]))))
        arr = np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)
        self._route_cache[clip] = arr
        return arr

    def _load_four_cam(self, clip: str, frame_t: int) -> torch.Tensor:
        imgs = []
        for cam in B2D_CAMERA_ORDER:
            p = self.raw_root / clip / "camera" / cam / f"{frame_t:05d}.jpg"
            bgr = cv.imread(str(p), cv.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(str(p))
            imgs.append(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
        raw = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2)
        return preprocess_four_view_rgb(raw, image_size=self.image_size, clamp_val=5.0)

    def _load_gt_trajectory(self, clip: str, frame_t: int, a0: Dict[str, Any]) -> np.ndarray:
        x0, y0 = _ego_xy_math(a0)
        th0 = _ego_heading_math(a0)
        c, s = math.cos(th0), math.sin(th0)
        traj = np.zeros((8, 3), dtype=np.float32)
        for k in range(1, 9):
            ak = _load_anno(self.raw_root / clip / "anno" / f"{frame_t + 5 * k:05d}.json.gz")
            xk, yk = _ego_xy_math(ak)
            thk = _ego_heading_math(ak)
            dx, dy = xk - x0, yk - y0
            traj[k - 1, 0] = c * dx + s * dy
            traj[k - 1, 1] = -s * dx + c * dy
            traj[k - 1, 2] = wrap_angle(thk - th0)
        return traj

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        clip, t = row["clip"], int(row["t"])
        town = extract_town(clip)
        clip_dir = self.raw_root / clip
        a0 = _load_anno(clip_dir / "anno" / f"{t:05d}.json.gz")
        route_carla = self._get_clip_route_carla(clip)

        tp = (0.0, 0.0)
        if self.route_tp is not None and idx < len(self.route_tp):
            tp = (float(self.route_tp[idx, 0]), float(self.route_tp[idx, 1]))
        ego_13d = build_ego_13d(a0, target_pt=tp)
        image = self._load_four_cam(clip, t)
        gt_traj = self._load_gt_trajectory(clip, t, a0)
        bev_cur, hr_state_cur = self.bev_builder.build_frame_from_clip(clip_dir, town, t, route_carla)

        sample: Dict[str, torch.Tensor] = {
            "image": image,
            "ego_status": torch.from_numpy(ego_13d),
            "gt_trajectory": torch.from_numpy(gt_traj),
            "bev_image": torch.from_numpy(bev_cur),
            "hr_state": torch.from_numpy(hr_state_cur),
            "is_first": torch.tensor(1.0 if t < 5 else 0.0, dtype=torch.float32),
        }
        if self.load_prev_keyframe and t >= 5:
            t_prev = t - 5
            bev_prev, hr_state_prev = self.bev_builder.build_frame_from_clip(clip_dir, town, t_prev, route_carla)
            actions_5 = np.zeros((5, 2), dtype=np.float32)
            for k in range(5):
                ak = _load_anno(clip_dir / "anno" / f"{t_prev + k:05d}.json.gz")
                actions_5[k, 0] = float(ak.get("throttle", 0.0)) - float(ak.get("brake", 0.0))
                actions_5[k, 1] = float(ak.get("steer", 0.0))
            sample["prev_bev_image"] = torch.from_numpy(bev_prev)
            sample["prev_hr_state"] = torch.from_numpy(hr_state_prev)
            sample["actions_10hz"] = torch.from_numpy(actions_5)
        if self.boxes is not None and idx < len(self.boxes):
            sample["boxes"] = torch.from_numpy(self.boxes[idx].astype(np.float32))
            sample["bmask"] = torch.from_numpy(self.bmask[idx].astype(bool))
        if self.drivable is not None and idx < len(self.drivable):
            sample["drivable"] = torch.from_numpy(np.array(self.drivable[idx], copy=True))
        if self.f2s_bank is not None:
            key = f"{clip}_{t:05d}"
            if key in self.f2s_bank:
                sample["future_dino_2s"] = self.f2s_bank[key].float()
        return sample


class B2DFrozenStage1CacheDataset(Dataset):
    """High-speed Stage-2 dataset loading frozen Stage-1 FP16 outputs + packed 42m BEV18 cache.

    Eliminates 4-view 1148x672 JPEG decoding and frozen DINOv2-S/14 + planner forward during Stage-2
    MR-CMBD + CLIV-Scorer training (>10x epoch speedup on RTX 5070 Ti).
    """

    def __init__(
        self,
        processed_root: str,
        stage1_cache_dir: str,
        *,
        bev_cache_dir: Optional[str] = None,
        val: bool = False,
        lru_clips: int = 64,
        max_samples: Optional[int] = None,
        seq_len: int = 2,
    ):
        self.processed_root = Path(processed_root)
        self.cache_dir = Path(stage1_cache_dir)
        self.bev_cache_dir = Path(bev_cache_dir) if bev_cache_dir else (self.processed_root / "hr_v2_bev18_cache")

        self.rows = [json.loads(line) for line in open(self.processed_root / "samples.jsonl", encoding="utf-8")]
        sc = np.load(self.processed_root / "sidecar_route_tp.npz", allow_pickle=False)
        self.ego = sc["ego"].astype(np.float32)
        self.fut = sc["fut"].astype(np.float32)
        bz = np.load(self.processed_root / "boxes_sidecar.npz", allow_pickle=False)
        self.boxes = bz["boxes"]
        self.bmask = bz["bmask"]
        self.drivable = np.load(self.processed_root / "drivable_sidecar.npy", mmap_mode="r")

        self.scene = np.load(self.cache_dir / "scene.npy", mmap_mode="r")
        self.candidates = np.load(self.cache_dir / "candidates.npy", mmap_mode="r")
        self.phys_probs = np.load(self.cache_dir / "phys_probs.npy", mmap_mode="r")
        self.sample_idx = np.load(self.cache_dir / "sample_idx.npy")
        self.prev_cache_idx = np.load(self.cache_dir / "prev_cache_idx.npy")
        is_val = np.load(self.cache_dir / "is_val.npy").astype(bool)

        mask = is_val if val else ~is_val
        self.cache_rows = np.flatnonzero(mask).tolist()
        if max_samples is not None:
            self.cache_rows = self.cache_rows[: int(max_samples)]
        self.seq_len = max(1, int(seq_len))
        self._lru_clips = int(lru_clips)
        self._bev_lru: Optional[_ClipBEVCacheLRU] = None

    def __len__(self) -> int:
        return len(self.cache_rows)

    def _get_lru(self) -> _ClipBEVCacheLRU:
        if self._bev_lru is None:
            self._bev_lru = _ClipBEVCacheLRU(self.bev_cache_dir, max_clips=self._lru_clips)
        return self._bev_lru

    def _trace_chain(self, c_row: int, lru: _ClipBEVCacheLRU) -> Tuple[List[int], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """Trace up to ``self.seq_len`` strictly contiguous same-clip 2Hz keyframes ending at ``c_row``."""
        s_idx = int(self.sample_idx[c_row])
        r_cur = self.rows[s_idx]
        clip = r_cur["clip"]
        t_cur = int(r_cur["t"])
        b_cur, st_cur, _ = lru.get_frame(clip, t_cur)

        chain_rows: List[int] = [c_row]
        chain_bits: List[np.ndarray] = [b_cur]
        chain_states: List[np.ndarray] = [st_cur]
        trans_acts: List[np.ndarray] = []

        cur_row = c_row
        cur_t = t_cur
        for _ in range(self.seq_len - 1):
            p_row = int(self.prev_cache_idx[cur_row])
            if p_row < 0 or cur_t < 5:
                break
            p_sidx = int(self.sample_idx[p_row])
            r_prev = self.rows[p_sidx]
            if r_prev["clip"] != clip or (cur_t - int(r_prev["t"])) != 5:
                break
            p_t = int(r_prev["t"])
            try:
                p_bits, p_state, _ = lru.get_frame(clip, p_t)
                acts5 = np.stack([lru.get_frame(clip, p_t + k)[2] for k in range(5)], axis=0).astype(np.float32)
            except KeyError:
                break
            chain_rows.append(p_row)
            chain_bits.append(p_bits)
            chain_states.append(p_state)
            trans_acts.append(acts5)
            cur_row = p_row
            cur_t = p_t

        chain_rows.reverse()
        chain_bits.reverse()
        chain_states.reverse()
        trans_acts.reverse()
        return chain_rows, chain_bits, chain_states, trans_acts

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        c_row = self.cache_rows[idx]
        s_idx = int(self.sample_idx[c_row])
        r = self.rows[s_idx]
        clip, t = r["clip"], int(r["t"])
        lru = self._get_lru()

        if self.seq_len <= 2:
            bev_bits, hr_state, _ = lru.get_frame(clip, t)
            p_row = int(self.prev_cache_idx[c_row])
            has_prev = p_row >= 0 and t >= 5
            if has_prev:
                p_sidx = int(self.sample_idx[p_row])
                if self.rows[p_sidx]["clip"] != clip or (t - int(self.rows[p_sidx]["t"])) != 5:
                    has_prev = False
            if has_prev:
                try:
                    p_bits, p_state, _ = lru.get_frame(clip, t - 5)
                    acts5 = np.stack([lru.get_frame(clip, t - 5 + k)[2] for k in range(5)], axis=0).astype(np.float32)
                    p_scene = np.array(self.scene[p_row], copy=True)
                    p_ego = self.ego[int(self.sample_idx[p_row])].copy()
                except KeyError:
                    has_prev = False

            if not has_prev:
                p_bits, p_state = bev_bits, hr_state
                acts5 = np.zeros((5, 2), dtype=np.float32)
                p_scene = np.array(self.scene[c_row], copy=True)
                p_ego = self.ego[s_idx].copy()

            return {
                "scene": torch.from_numpy(np.array(self.scene[c_row], copy=True)),           # [64, 256] fp16
                "candidates": torch.from_numpy(np.array(self.candidates[c_row], copy=True)), # [20, 8, 3] fp16
                "phys_probs": torch.from_numpy(np.array(self.phys_probs[c_row], copy=True)), # [20, 5] fp16
                "prev_scene": torch.from_numpy(p_scene),                                     # [64, 256] fp16
                "prev_ego_status": torch.from_numpy(p_ego),                                  # [13] fp32
                "ego_status": torch.from_numpy(self.ego[s_idx].copy()),                      # [13] fp32
                "gt_trajectory": torch.from_numpy(self.fut[s_idx].copy()),                   # [8, 3] fp32
                "bev_image": torch.from_numpy(unpack_bev18_bits(bev_bits)),                  # [128, 128, 18] uint8
                "hr_state": torch.from_numpy(hr_state.copy()),                               # [10] fp32
                "prev_bev_image": torch.from_numpy(unpack_bev18_bits(p_bits)),               # [128, 128, 18] uint8
                "prev_hr_state": torch.from_numpy(p_state.copy()),                           # [10] fp32
                "actions_10hz": torch.from_numpy(acts5),                                     # [5, 2] fp32
                "is_first": torch.tensor(0.0 if has_prev else 1.0, dtype=torch.float32),
                "boxes": torch.from_numpy(np.array(self.boxes[s_idx], copy=True)),           # [9, 24, 5] fp16
                "bmask": torch.from_numpy(np.array(self.bmask[s_idx], copy=True)),           # [9, 24] bool
                "drivable": torch.from_numpy(np.array(self.drivable[s_idx], copy=True)),     # [120, 100] uint8
            }

        # Multi-step (seq_len > 2, e.g. L=4): left-pad with earliest valid in-clip frame,
        # mark seq_is_first=1.0 on [0..pad] and seq_valid=0.0 on [0..pad-1] -> zero cross-clip leakage!
        L = self.seq_len
        chain_rows, chain_bits, chain_states, trans_acts = self._trace_chain(c_row, lru)
        K = len(chain_rows)
        pad = L - K

        full_rows = [chain_rows[0]] * pad + chain_rows
        full_bits = [chain_bits[0]] * pad + chain_bits
        full_states = [chain_states[0]] * pad + chain_states
        zero_acts = np.zeros((5, 2), dtype=np.float32)
        full_acts = [zero_acts] * pad + trans_acts  # length L - 1

        seq_scene = np.stack([np.array(self.scene[rw], copy=True) for rw in full_rows], axis=0)            # [L, 64, 256] fp16
        seq_ego = np.stack([self.ego[int(self.sample_idx[rw])].copy() for rw in full_rows], axis=0)        # [L, 13] fp32
        seq_bev_bits = np.stack([b.copy() for b in full_bits], axis=0)                                     # [L, 128, 128, 3] uint8
        seq_hr_state = np.stack([st.copy() for st in full_states], axis=0)                                 # [L, 10] fp32
        seq_actions = np.stack(full_acts, axis=0)                                                          # [L-1, 5, 2] fp32
        seq_is_first = np.array([1.0 if i <= pad else 0.0 for i in range(L)], dtype=np.float32)            # [L]
        seq_valid = np.array([0.0 if i < pad else 1.0 for i in range(L)], dtype=np.float32)                # [L]

        return {
            "scene": torch.from_numpy(seq_scene[-1].copy()),                               # [64, 256] fp16
            "candidates": torch.from_numpy(np.array(self.candidates[c_row], copy=True)),   # [20, 8, 3] fp16
            "phys_probs": torch.from_numpy(np.array(self.phys_probs[c_row], copy=True)),   # [20, 5] fp16
            "ego_status": torch.from_numpy(seq_ego[-1].copy()),                            # [13] fp32
            "gt_trajectory": torch.from_numpy(self.fut[s_idx].copy()),                     # [8, 3] fp32
            "bev_image": torch.from_numpy(unpack_bev18_bits(chain_bits[-1])),              # [128, 128, 18] uint8
            "hr_state": torch.from_numpy(chain_states[-1].copy()),                         # [10] fp32
            "seq_scene": torch.from_numpy(seq_scene),                                      # [L, 64, 256] fp16
            "seq_ego_status": torch.from_numpy(seq_ego),                                   # [L, 13] fp32
            "seq_bev_bits": torch.from_numpy(seq_bev_bits),                                # [L, 128, 128, 3] uint8
            "seq_hr_state": torch.from_numpy(seq_hr_state),                                # [L, 10] fp32
            "seq_actions_10hz": torch.from_numpy(seq_actions),                             # [L-1, 5, 2] fp32
            "seq_is_first": torch.from_numpy(seq_is_first),                                # [L] fp32
            "seq_valid": torch.from_numpy(seq_valid),                                      # [L] fp32
            "is_first": torch.tensor(float(seq_is_first[-1]), dtype=torch.float32),
            "boxes": torch.from_numpy(np.array(self.boxes[s_idx], copy=True)),             # [9, 24, 5] fp16
            "bmask": torch.from_numpy(np.array(self.bmask[s_idx], copy=True)),             # [9, 24] bool
            "drivable": torch.from_numpy(np.array(self.drivable[s_idx], copy=True)),       # [120, 100] uint8
        }
