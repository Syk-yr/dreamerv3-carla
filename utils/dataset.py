import pathlib
import re
import numpy as np
import os
import collections
import io
from concurrent.futures import ThreadPoolExecutor

from utils.risk import annotate_episode, score_from_distance
from utils.b2d import label_episode


def pack_binary_image(image):
    """Bit-pack multi-channel (>3) strictly binary {0, 255} uint8 BEV masks along last axis."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8 or arr.ndim < 3 or arr.shape[-1] <= 3:
        return arr, None
    if not np.all((arr == 0) | (arr == 255)):
        raise ValueError(
            f"pack_binary_bev requires strictly binary {{0, 255}} uint8 images, "
            f"got unique values {np.unique(arr)[:10]}"
        )
    return np.packbits(arr > 0, axis=-1), int(arr.shape[-1])


def unpack_binary_image(packed, channels, out=None, pool=None):
    """Losslessly unpack bit-packed binary BEV masks back to {0, 255} uint8."""
    packed = np.asarray(packed, dtype=np.uint8)
    channels = int(channels)
    if out is None:
        out = np.empty((*packed.shape[:-1], channels), dtype=np.uint8)
    if pool is not None and packed.ndim >= 2 and packed.shape[0] >= 4:
        n = packed.shape[0]
        workers = min(getattr(pool, "_max_workers", 8), n)
        step = (n + workers - 1) // workers
        ranges = [(s, min(s + step, n)) for s in range(0, n, step)]

        def _work(se):
            s, e = se
            u = np.unpackbits(packed[s:e], axis=-1, count=channels)
            np.multiply(u, np.uint8(255), out=out[s:e])

        list(pool.map(_work, ranges))
    else:
        u = np.unpackbits(packed, axis=-1, count=channels)
        np.multiply(u, np.uint8(255), out=out)
    return out


def convert(value, precision=32):
    value = np.array(value)
    if np.issubdtype(value.dtype, np.floating):
        dtype = {16: np.float16, 32: np.float32, 64: np.float64}[precision]
    elif np.issubdtype(value.dtype, np.signedinteger):
        dtype = {16: np.int16, 32: np.int32, 64: np.int64}[precision]
    elif np.issubdtype(value.dtype, np.uint8):
        dtype = np.uint8
    elif np.issubdtype(value.dtype, bool):
        dtype = bool
    else:
        raise NotImplementedError(value.dtype)
    return value.astype(dtype)


def add_to_cache(cache, id, transition, pack_binary_bev=False):
    if id not in cache:
        cache[id] = dict()
        for key, val in transition.items():
            conv = convert(val)
            if pack_binary_bev and key == "image":
                packed, orig_c = pack_binary_image(conv)
                if orig_c is not None:
                    conv = packed
                    cache[id]["_image_channels"] = np.int32(orig_c)
            cache[id][key] = [conv]
    else:
        for key, val in transition.items():
            conv = convert(val)
            if pack_binary_bev and key == "image":
                packed, orig_c = pack_binary_image(conv)
                if orig_c is not None:
                    conv = packed
                    cache[id]["_image_channels"] = np.int32(orig_c)
            if key not in cache[id]:
                # fill missing data(action, etc.) at second time
                cache[id][key] = [convert(0 * conv)]
                cache[id][key].append(conv)
            else:
                cache[id][key].append(conv)


def erase_over_episodes(cache, dataset_size):
    step_in_dataset = 0
    for key, ep in reversed(sorted(cache.items(), key=lambda x: x[0])):
        if (
            not dataset_size
            or step_in_dataset + (len(ep["reward"]) - 1) <= dataset_size
        ):
            step_in_dataset += len(ep["reward"]) - 1
        else:
            # Never discard an in-flight episode on another CARLA worker.
            if bool(ep.get("is_last", [True])[-1]):
                del cache[key]
    return step_in_dataset


def sample_episodes(episodes, length, seed=0, risk_event_fraction=0.0,
                    risk_event_threshold=0.4, terminal_fraction=0.0):
    if not 0 <= risk_event_fraction <= 1 or not 0 < risk_event_threshold <= 1:
        raise ValueError("Invalid risk replay mixture or score threshold.")
    if not 0 <= terminal_fraction <= 1 - risk_event_fraction:
        raise ValueError("Terminal and risk replay fractions must sum to at most one.")
    np_random = np.random.RandomState(seed)
    while True:
        size = 0
        ret = None
        image_channels = None
        # Live episodes do not yet have retrospective collision targets.
        ready = [ep for ep in episodes.values()
                 if len(ep["reward"]) >= 2 and bool(ep.get("is_last", [True])[-1])]
        if not ready:
            raise ValueError("Replay needs at least one completed episode before training.")
        p = np.array([len(ep["reward"]) for ep in ready], dtype=np.float64)
        p = p / np.sum(p)
        event_windows = []
        draw = np_random.rand() if risk_event_fraction or terminal_fraction else 1.
        # Uniformly pick an episode end for the termination branch. Sampling
        # uniformly by frame would overweight long waits at lights.
        terminal_window = draw < terminal_fraction
        if terminal_fraction <= draw < terminal_fraction + risk_event_fraction:
            for ep in ready:
                annotate_episode(ep)
                if "risk" in ep:
                    event = np.flatnonzero((ep["risk_valid"] > 0) &
                                           (score_from_distance(ep["risk"]) >= risk_event_threshold))
                    if event.size:
                        event_windows.append((ep, event))
        while size < length:
            if not ret and terminal_window:
                episode = ready[np_random.randint(len(ready))]
                start = max(0, len(episode["reward"]) - length)
            elif not ret and event_windows:
                counts = np.array([len(events) for _, events in event_windows], dtype=float)
                episode, events = event_windows[np_random.choice(len(event_windows), p=counts/counts.sum())]
                anchor = int(np_random.choice(events))
                start = max(0, anchor - int(np_random.randint(length)))
                start = min(start, len(episode["reward"]) - 2)
            else:
                episode = ready[np_random.choice(len(ready), p=p)]
                start = int(np_random.randint(0, len(episode["reward"]) - 1))
            # episodes loaded from disk may predate `risk_dist`; annotate once
            # (in place) instead of recomputing per training step
            annotate_episode(episode)
            total = len(episode["reward"])
            # make sure at least one transition included
            if total < 2:
                continue
            if "_image_channels" in episode:
                image_channels = int(episode["_image_channels"])
            if not ret:
                index = start
                ret = {
                    k: np.asarray(v[index : min(index + length, total)]).copy()
                    for k, v in episode.items()
                    if "log_" not in k and k != "b2d_raw" and not k.startswith("_")
                }
                if "is_first" in ret:
                    ret["is_first"][0] = True
            else:
                # 'is_first' comes after 'is_last'
                index = 0
                possible = length - size
                ret = {
                    k: np.append(
                        ret[k], v[index : min(index + possible, total)], axis=0
                    )
                    for k, v in episode.items()
                    if "log_" not in k and k != "b2d_raw" and not k.startswith("_")
                }
                if "is_first" in ret:
                    ret["is_first"][size] = True
            size = len(ret["reward"])
        if image_channels is not None and "image" in ret:
            ret["image"] = unpack_binary_image(ret["image"], image_channels)
        yield ret


def load_episodes(directory, limit=None, reverse=True, pack_binary_bev=False):
    directory = pathlib.Path(directory).expanduser()
    episodes = collections.OrderedDict()
    total = 0
    if not directory.exists():
        print(f"[load_episodes] Directory does not exist: {directory}, start from empty.")
        return episodes

    files = list(sorted(directory.glob("*.npz")))
    if reverse:
        files = list(reversed(files))
    for filename in files:
        try:
            with filename.open("rb") as f:
                raw = np.load(f)
                episode = {k: raw[k] for k in raw.keys()}
        except Exception as e:
            print(f"Could not load episode: {e}")
            continue
        if pack_binary_bev and "image" in episode and "_image_channels" not in episode:
            packed, orig_c = pack_binary_image(episode["image"])
            if orig_c is not None:
                episode["image"] = packed
                episode["_image_channels"] = np.int32(orig_c)
        ep_key = str(os.path.splitext(os.path.basename(filename))[0]) if reverse else str(filename)
        episodes[ep_key] = episode
        total += len(episode["reward"]) - 1
        if limit and total >= limit:
            break
    return episodes


def save_episodes(directory, episodes):
    directory = pathlib.Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    for filename, episode in episodes.items():
        # one pass over the finished episode: the only place where the whole
        # future is known, so this is where `risk_dist` is built
        annotate_episode(episode)
        if "b2d_raw" in episode:
            episode["b2d"] = label_episode(episode)
        for key, values in episode.items():
            if isinstance(values, list):
                episode[key] = np.asarray(values)
        length = len(episode["reward"])
        filename = directory / f"{filename}-{length}.npz"
        with io.BytesIO() as f1:
            np.savez_compressed(f1, **episode)
            f1.seek(0)
            partial = filename.with_suffix(".partial")
            with partial.open("wb") as f2:
                f2.write(f1.getbuffer())
            partial.replace(filename)
    return True


def from_generator(generator, batch_size):
    while True:
        batch = []
        for _ in range(batch_size):
            batch.append(next(generator))
        data = {}
        for key in batch[0].keys():
            data[key] = []
            for i in range(batch_size):
                data[key].append(batch[i][key])
            data[key] = np.stack(data[key], 0)
        yield data


def sample_batches(episodes, batch_size, length, seed=0, risk_event_fraction=0.0,
                   risk_event_threshold=0.4, terminal_fraction=0.0):
    """Fill pre-allocated batch buffers in place; bit-unpack packed binary BEV masks per batch."""
    if not 0 <= risk_event_fraction <= 1 or not 0 < risk_event_threshold <= 1:
        raise ValueError("Invalid risk replay mixture or score threshold.")
    if not 0 <= terminal_fraction <= 1 - risk_event_fraction:
        raise ValueError("Terminal and risk replay fractions must sum to at most one.")
    np_random = np.random.RandomState(seed)
    bufs = None
    packed_img_buf = None
    image_channels = None
    keys = None
    pool = None
    try:
        while True:
            ready = [ep for ep in episodes.values()
                     if len(ep["reward"]) >= 2 and bool(ep.get("is_last", [True])[-1])]
            if not ready:
                raise ValueError("Replay needs at least one completed episode before training.")
            p = np.array([len(ep["reward"]) for ep in ready], dtype=np.float64)
            p /= np.sum(p)
            if bufs is None:
                annotate_episode(ready[0])
                keys = [k for k in ready[0].keys()
                        if "log_" not in k and k != "b2d_raw" and not k.startswith("_")]
                if "_image_channels" in ready[0] and "image" in keys:
                    image_channels = int(ready[0]["_image_channels"])
                    img_arr = np.asarray(ready[0]["image"])
                    packed_img_buf = np.empty((batch_size, length, *img_arr.shape[1:]), dtype=np.uint8)
                    bufs = {}
                    for k in keys:
                        if k == "image":
                            bufs[k] = np.empty(
                                (batch_size, length, *img_arr.shape[1:-1], image_channels),
                                dtype=np.uint8,
                            )
                        else:
                            arr = np.asarray(ready[0][k])
                            bufs[k] = np.empty((batch_size, length, *arr.shape[1:]), dtype=arr.dtype)
                    if batch_size >= 4:
                        pool = ThreadPoolExecutor(max_workers=min(8, batch_size))
                else:
                    bufs = {
                        k: np.empty((batch_size, length, *np.asarray(ready[0][k]).shape[1:]),
                                    dtype=np.asarray(ready[0][k]).dtype)
                        for k in keys
                    }
            event_windows = None
            for bi in range(batch_size):
                draw = np_random.rand() if risk_event_fraction or terminal_fraction else 1.0
                terminal_window = draw < terminal_fraction
                use_event = terminal_fraction <= draw < terminal_fraction + risk_event_fraction
                if use_event and event_windows is None:
                    event_windows = []
                    for ep in ready:
                        annotate_episode(ep)
                        if "risk" in ep:
                            event = np.flatnonzero((ep["risk_valid"] > 0) &
                                                   (score_from_distance(ep["risk"]) >= risk_event_threshold))
                            if event.size:
                                event_windows.append((ep, event))
                pos = 0
                while pos < length:
                    if pos == 0 and terminal_window:
                        episode = ready[np_random.randint(len(ready))]
                        start = max(0, len(episode["reward"]) - length)
                    elif pos == 0 and use_event and event_windows:
                        counts = np.array([len(ev) for _, ev in event_windows], dtype=float)
                        episode, events = event_windows[np_random.choice(len(event_windows), p=counts / counts.sum())]
                        anchor = int(np_random.choice(events))
                        start = max(0, anchor - int(np_random.randint(length)))
                        start = min(start, len(episode["reward"]) - 2)
                    else:
                        episode = ready[np_random.choice(len(ready), p=p)]
                        start = int(np_random.randint(0, len(episode["reward"]) - 1)) if pos == 0 else 0
                    annotate_episode(episode)
                    total = len(episode["reward"])
                    if total < 2:
                        continue
                    take = min(length - pos, total - start)
                    for k in keys:
                        if k == "image" and packed_img_buf is not None:
                            packed_img_buf[bi, pos : pos + take] = episode[k][start : start + take]
                        else:
                            bufs[k][bi, pos : pos + take] = episode[k][start : start + take]
                    if "is_first" in bufs:
                        bufs["is_first"][bi, pos] = True
                    pos += take
            if packed_img_buf is not None:
                unpack_binary_image(packed_img_buf, image_channels, out=bufs["image"], pool=pool)
            yield bufs
    finally:
        if pool is not None:
            pool.shutdown(wait=False)


def make_dataset(episodes, config):
    if getattr(config, "b2d_scale", 0) > 0:
        if any(ep["is_last"][-1] and "b2d" not in ep for ep in episodes.values()):
            raise ValueError("B2D labels are missing. Use a separate B2D replay directory.")
    return sample_batches(
        episodes, config.batch_size, config.batch_length, seed=config.seed,
        risk_event_fraction=getattr(config, "risk_event_fraction", 0.0),
        risk_event_threshold=getattr(config, "risk_event_threshold", 0.4),
        terminal_fraction=getattr(config, "terminal_fraction", 0.0),
    )
