import torch
import os
import numpy as np
import random
from tensorboardX import SummaryWriter
import io
import collections
import pathlib
from yacs.config import CfgNode as CN


def seed_np_torch(seed=20010105):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # some cudnn methods can be random even after fixing the seed unless you tell it to be deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

def save_episodes(directory, episodes, is_eval=False):
    directory = pathlib.Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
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

def add_to_cache(cache, id, transition):
    if id not in cache:
        cache[id] = dict()
        for key, val in transition.items():
            cache[id][key] = [convert(val)]
    else:
        for key, val in transition.items():
            if key not in cache[id]:
                # fill missing data(action, etc.) at second time
                cache[id][key] = [(convert(val) if not isinstance(val,dict) else val)]
            else:
                cache[id][key].append(convert(val) if not isinstance(val,dict) else val)

def save_step(results,cache):
    env_id = 0
    o, r, d, info, a = results
    for env_id in range(len(a)):
        obs = {'image':o['image'][env_id]}
        transition = obs.copy()
        transition["action"] = a[env_id]
        transition["reward"] = r[env_id]
        transition["done"] = d[env_id]
        if d[env_id]:
            transition["info"] = info[env_id]
        add_to_cache(cache, env_id, transition)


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

class Logger():
    def __init__(self, path) -> None:
        self.writer = SummaryWriter(logdir=path, flush_secs=1)
        self.tag_step = {}

    def log(self, tag, value):
        if tag not in self.tag_step:
            self.tag_step[tag] = 0
        else:
            self.tag_step[tag] += 1
        if "video" in tag:
            self.writer.add_video(tag, value, self.tag_step[tag], fps=15)
        elif "images" in tag:
            self.writer.add_images(tag, value, self.tag_step[tag])
        elif "hist" in tag:
            self.writer.add_histogram(tag, value, self.tag_step[tag])
        else:
            self.writer.add_scalar(tag, value, self.tag_step[tag])


class EMAScalar():
    def __init__(self, decay) -> None:
        self.scalar = 0.0
        self.decay = decay

    def __call__(self, value):
        self.update(value)
        return self.get()

    def update(self, value):
        self.scalar = self.scalar * self.decay + value * (1 - self.decay)

    def get(self):
        return self.scalar


def load_config(config_path):
    conf = CN()
    # Task need to be RandomSample/TrainVQVAE/TrainWorldModel
    conf.Task = ""

    conf.BasicSettings = CN()
    conf.BasicSettings.Seed = 0
    conf.BasicSettings.ImageSize = 0
    conf.BasicSettings.ReplayBufferOnGPU = False

    # Under this setting, input 128*128 -> latent 16*16*64
    conf.Models = CN()

    conf.Models.WorldModel = CN()
    conf.Models.WorldModel.InChannels = 0
    conf.Models.WorldModel.TransformerMaxLength = 0
    conf.Models.WorldModel.TransformerHiddenDim = 0
    conf.Models.WorldModel.TransformerNumLayers = 0
    conf.Models.WorldModel.TransformerNumHeads = 0

    conf.Models.Agent = CN()
    conf.Models.Agent.NumLayers = 0
    conf.Models.Agent.HiddenDim = 256
    conf.Models.Agent.Gamma = 1.0
    conf.Models.Agent.Lambda = 0.0
    conf.Models.Agent.EntropyCoef = 0.0

    conf.JointTrainAgent = CN()
    conf.JointTrainAgent.SampleMaxSteps = 0
    conf.JointTrainAgent.BufferMaxLength = 0
    conf.JointTrainAgent.BufferWarmUp = 0
    conf.JointTrainAgent.NumEnvs = 0
    conf.JointTrainAgent.BatchSize = 0
    conf.JointTrainAgent.DemonstrationBatchSize = 0
    conf.JointTrainAgent.BatchLength = 0
    conf.JointTrainAgent.ImagineBatchSize = 0
    conf.JointTrainAgent.ImagineDemonstrationBatchSize = 0
    conf.JointTrainAgent.ImagineContextLength = 0
    conf.JointTrainAgent.ImagineBatchLength = 0
    conf.JointTrainAgent.TrainDynamicsEverySteps = 0
    conf.JointTrainAgent.TrainAgentEverySteps = 0
    conf.JointTrainAgent.SaveEverySteps = 0

    conf.defrost()
    conf.merge_from_file(config_path)
    conf.freeze()

    return conf
