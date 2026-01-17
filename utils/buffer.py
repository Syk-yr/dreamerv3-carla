from utils.tools import convert
import pathlib
import io
import numpy as np
import collections
import os


def add_to_cache(cache, id, transition):
    if id not in cache:
        cache[id] = dict()
        for key, val in transition.items():
            cache[id][key] = [convert(val)]
    else:
        for key, val in transition.items():
            if key not in cache[id]:
                # fill missing data(action, etc.) at second time
                cache[id][key] = [convert(0 * val)]
                cache[id][key].append(convert(val))
            else:
                cache[id][key].append(convert(val))

def up_step_penalty(episodes):
    collision_penalty = [0.01236, 0.0184, 0.0275, 0.041, 0.061, 0.091, 0.136, 0.204, 0.303, 0.451, 0.6735, 1.0, 1.0, 1.0, 1.0, 1.0]
    for key, val in episodes.items():
        if val['collision_episode'][-1]:
            val['collision'][-len(collision_penalty):] = np.array(collision_penalty,dtype=np.float32)

def save_episodes(directory, episodes, is_eval=False):
    directory = pathlib.Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    up_step_penalty(episodes)
    for filename, episode in episodes.items():
        length = len(episode["reward"])
        filename = directory / f"{filename}-{length}.npz"
        with io.BytesIO() as f1:
            np.savez_compressed(f1, **episode)
            f1.seek(0)
            with filename.open("wb") as f2:
                f2.write(f1.read())
        if is_eval:
            # 保存 episode['image'] 为 mp4 视频
            import cv2
            images = episode.get("image")
            if images is not None and len(images) > 0:
                # 假设图像格式为 (T, H, W, C) 或 (T, H, W)
                imgs = np.array(images)
                if imgs.ndim == 4:
                    h, w = imgs.shape[1], imgs.shape[2]
                elif imgs.ndim == 3:
                    h, w = imgs.shape[1], imgs.shape[2]
                    imgs = imgs[..., None]
                else:
                    raise ValueError("episode['image'] shape not supported: %s" % (imgs.shape,))

                # 如果像素值是0~1则做归一化
                if imgs.max() <= 1.1:
                    imgs = (imgs * 255).astype(np.uint8)
                else:
                    imgs = imgs.astype(np.uint8)
                # 若为灰度，转为BGR
                if imgs.shape[-1] == 1:
                    imgs = np.repeat(imgs, 3, axis=-1)
                # Choose fps (e.g., 20)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_path = directory / f"{filename.stem}.mp4"
                video = cv2.VideoWriter(str(out_path), fourcc, 30, (w, h))
                for frame in imgs:
                    video.write(frame[..., ::-1])  # cv2 uses BGR
                video.release()
    return True


def from_generator(generator, batch_size):
    while True:
        batch = []
        for _ in range(batch_size):
            batch.append(next(generator))
        data = {}
        for key in batch[0].keys():
            if key == 'collision_episode':
                continue
            data[key] = []
            for i in range(batch_size):
                data[key].append(batch[i][key])
            data[key] = np.stack(data[key], 0)
        yield data


def sample_episodes(episodes, length, seed=0):
    np_random = np.random.RandomState(seed)
    while True:
        size = 0
        ret = None
        p = np.array(
            [len(next(iter(episode.values()))) * (1 + episode['collision_episode'][-1]*4) for episode in episodes.values()]
        )
        p = p / np.sum(p)
        while size < length:
            episode = np_random.choice(list(episodes.values()), p=p)
            total = len(next(iter(episode.values())))
            # make sure at least one transition included
            if total < 16:
                continue
            if not ret:
                index = int(np_random.randint(0, total - 1))
                ret = {
                    k: v[index : min(index + length, total)].copy()
                    for k, v in episode.items()
                    if "log_" not in k and 'info' not in k
                }
                if "is_first" in ret:
                    ret["is_first"][0] = True
            else:
                # 'is_first' comes after 'is_last'
                index = 0
                possible = length - size
                ret = {
                    k: np.append(
                        ret[k], v[index : min(index + possible, total)].copy(), axis=0
                    )
                    for k, v in episode.items()
                    if "log_" not in k and 'info' not in k
                }
                if "is_first" in ret:
                    ret["is_first"][size] = True
            size = len(next(iter(ret.values())))
        yield ret


def get_episodes(episodes):
    while True:
        episode = list(episodes.values())[-1]
        total = len(next(iter(episode.values())))
        if total < 2:
            continue
        ret = {
            k: v.copy()
            for k, v in episode.items()
            if "log_" not in k and 'info' not in k
        }
        if "is_first" in ret:
            ret["is_first"][0] = True
        yield ret



def load_episodes(directory, limit=None, reverse=True):
    directory = pathlib.Path(directory).expanduser()
    episodes = collections.OrderedDict()
    total = 0
    if reverse:
        for filename in reversed(sorted(directory.glob("*.npz"))):
            try:
                with filename.open("rb") as f:
                    episode = np.load(f)
                    episode = {k: episode[k] for k in episode.keys()}
            except Exception as e:
                print(f"Could not load episode: {e}")
                continue
            # extract only filename without extension
            episodes[str(os.path.splitext(os.path.basename(filename))[0])] = episode
            total += len(episode["reward"]) - 1
            if limit and total >= limit:
                break
    else:
        for filename in sorted(directory.glob("*.npz")):
            try:
                with filename.open("rb") as f:
                    episode = np.load(f)
                    episode = {k: episode[k] for k in episode.keys()}
            except Exception as e:
                print(f"Could not load episode: {e}")
                continue
            episodes[str(filename)] = episode
            total += len(episode["reward"]) - 1
            if limit and total >= limit:
                break
    return episodes

def load_all_episodes(directory, num_episodes=None, allow_pickle=True):
    directory = pathlib.Path(directory).expanduser()
    episodes = collections.OrderedDict()
    idx = 0
    for filename in sorted(directory.glob("*.npz")):
        try:
            with filename.open("rb") as f:
                episode = np.load(f, allow_pickle=allow_pickle)
                episode = {k: episode[k] for k in episode.keys()}
        except Exception as e:
            print(f"Could not load episode: {e}")
            continue
        episodes[str(filename)] = episode
        idx += 1
        if num_episodes is not None and idx >= num_episodes:
            break
    return episodes


def erase_over_episodes(cache, dataset_size):
    step_in_dataset = 0
    for key, ep in reversed(sorted(cache.items(), key=lambda x: x[0])):
        if (
            not dataset_size
            or step_in_dataset + (len(ep["reward"]) - 1) <= dataset_size
        ):
            step_in_dataset += len(ep["reward"]) - 1
        else:
            del cache[key]
    return step_in_dataset

def make_dataset(episodes, config):
    if config.batch_length < 16:
        dataset = batch_sample_episodes(episodes, config.batch_size, config.batch_length)
    else:
        generator = sample_episodes(episodes, config.batch_length)
        dataset = from_generator(generator, config.batch_size)
    return dataset

def make_eval_dataset(episodes):
    generator = get_episodes(episodes)
    dataset = from_generator(generator, 1)
    return dataset

def batch_sample_episodes(episodes, batch_size, length, seed=0):
    np_random = np.random.RandomState(seed)
    episodes_list = list(episodes.values())
    
    while True:
        # 批量选择episode和起始点
        valid_episodes = [ep for ep in episodes_list if len(next(iter(ep.values()))) >= length+5]
        if not valid_episodes:
            continue
            
        # 计算权重
        p = np.array([len(next(iter(ep.values()))) * (1 + ep['collision_episode'][-1]*2) 
                     for ep in valid_episodes])
        p = p / np.sum(p)
        
        # 批量选择episodes
        selected_indices = np_random.choice(len(valid_episodes), size=batch_size, p=p)
        
        start_indices = np_random.randint(0, 
                                         [len(valid_episodes[i]['reward']) - length + 1 
                                          for i in selected_indices])
        # sample_keys = [key for key in valid_episodes[0].keys() 
        #           if key != 'collision_episode' and "log_" not in key]
        sample_keys = ['image','reward','action','is_terminal']
        # 一次性构建batch数据
        batch_data = {}
        for key in sample_keys:
            # 批量提取数据段
            segments = []
            for i, (ep_idx, start_idx) in enumerate(zip(selected_indices, start_indices)):
                episode = valid_episodes[ep_idx]
                segment = episode[key][start_idx:start_idx + length]
                segments.append(segment)
            
            batch_data[key] = np.stack(segments, axis=0)
            
            # 处理is_first标志
            if key == "is_first":
                batch_data[key][:, 0] = True
                batch_data[key][:, 1:] = False
        
        yield batch_data


def load_episode(path):
    filename = pathlib.Path(path).expanduser()
    with filename.open("rb") as f:
        episode = np.load(f,allow_pickle=True)
        episode = {k: episode[k] for k in episode.keys()}
    return episode

def expend_dim(data):
    obs = {
            k: np.array(v)[np.newaxis,:]
            for k, v in data.items()
            if "log_" not in k and 'info' not in k
        }
    return obs