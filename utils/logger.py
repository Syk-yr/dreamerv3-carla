import time
import json
import numpy as np
import imageio
from torch.utils.tensorboard import SummaryWriter

class SimpleLogger:
    def __init__(self, logdir, step):
        self._start_time = time.time()
        self._logdir = logdir
        # self._writer = SummaryWriter(log_dir=str(logdir), max_queue=1000)
        self._last_step = None
        self._last_time = None
        self._scalars = {}
        # self._images = {}
        # self._videos = {}
        self.step = step
        self.full_log = False

    def scalar(self, name, value):
        self._scalars[name] = float(value)

    # def image(self, name, value):
    #     self._images[name] = np.array(value)

    def video(self, name, value):
        pass
    #     self._videos[name] = np.array(value)

    def write(self, fps=False, step=False):
        if not step:
            step = self.step
        scalars = list(self._scalars.items())
        if fps:
            scalars.append(("fps", self._compute_fps(step)))
        scalars.append(("total_time", time.time() - self._start_time))
        print(f"[{step}]", " / ".join(f"{k} {v:.1f}" for k, v in scalars))
        with (self._logdir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, **dict(scalars)}) + "\n")
        # for name, value in scalars:
        #     if "/" not in name:
        #         self._writer.add_scalar("scalars/" + name, value, step)
        #     else:
        #         self._writer.add_scalar(name, value, step)
        # for name, value in self._images.items():
        #     self._writer.add_image(name, value, step)
        # for name, value in self._videos.items():
        #     name = name if isinstance(name, str) else name.decode("utf-8")
        #     if np.issubdtype(value.dtype, np.floating):
        #         value = np.clip(255 * value, 0, 255).astype(np.uint8)
        #     B, T, H, W, C = value.shape
        #     value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B * W))
            # self._writer.add_video(name, value, step, 16)

        # self._writer.flush()
        self._scalars = {}
        # self._images = {}
        # self._videos = {}

    def _compute_fps(self, step):
        if self._last_step is None:
            self._last_time = time.time()
            self._last_step = step
            return 0
        steps = step - self._last_step
        duration = time.time() - self._last_time
        self._last_time += duration
        self._last_step = step
        return steps / duration

    # def offline_scalar(self, name, value, step):
    #     self._writer.add_scalar("scalars/" + name, value, step)

    # def offline_video(self, name, value, step):
    #     if np.issubdtype(value.dtype, np.floating):
    #         value = np.clip(255 * value, 0, 255).astype(np.uint8)
    #     B, T, H, W, C = value.shape
    #     value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B * W))
    #     self._writer.add_video(name, value, step, 16)


class FullLogger:
    def __init__(self, logdir, videodir, step, video_fps=20):
        self._start_time = time.time()
        self._logdir = logdir
        self._videodir = videodir
        self._video_fps = video_fps
        self._writer = SummaryWriter(log_dir=str(logdir), max_queue=1000)
        self._last_step = None
        self._last_time = None
        self._scalars = {}
        self._images = {}
        self._videos = {}
        self.step = step
        self.full_log = True
        self._all_videos = {}

    def scalar(self, name, value):
        self._scalars[name] = float(value)

    def image(self, name, value):
        self._images[name] = np.array(value)

    def video(self, name, value):
        self._videos[name] = np.array(value)

    def write(self, fps=False, step=False):
        if not step:
            step = self.step
        scalars = list(self._scalars.items())
        if fps:
            scalars.append(("fps", self._compute_fps(step)))
        scalars.append(("total_time", time.time() - self._start_time))
        print(f"[{step}]", " / ".join(f"{k} {v:.1f}" for k, v in scalars))
        with (self._logdir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, **dict(scalars)}) + "\n")
        for name, value in scalars:
            if "/" not in name:
                self._writer.add_scalar("scalars/" + name, value, step)
            else:
                self._writer.add_scalar(name, value, step)
        for name, value in self._images.items():
            self._writer.add_image(name, value, step)
        for name, value in self._videos.items():
            name = name if isinstance(name, str) else name.decode("utf-8")
            if np.issubdtype(value.dtype, np.floating):
                value = np.clip(255 * value, 0, 255).astype(np.uint8)
            B, T, H, W, C = value.shape
            value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B * W))
            self._writer.add_video(name, value, step, self._video_fps)
            saved_video = value.transpose(0, 1, 3, 4, 2).reshape((T, H, B * W, C))
            
            self._all_videos[name] = saved_video if name not in self._all_videos.keys() else np.concatenate((self._all_videos[name], saved_video))
            imageio.mimsave(self._videodir / f"{name}.mp4", self._all_videos[name], fps=self._video_fps)
            # video_path = self._videodir / f"{name}.mp4"
            # new_clip = ImageSequenceClip([image for image in saved_video], fps=16)
            # if video_path.exists():
            #     original_clip = VideoFileClip(str(video_path))
            #     concatenate_videoclips([original_clip, new_clip]).write_videofile(str(video_path), fps=16)
            # else:
            #     new_clip.write_videofile(str(video_path), fps=16)

        self._writer.flush()
        self._scalars = {}
        self._images = {}
        self._videos = {}

    def _compute_fps(self, step):
        if self._last_step is None:
            self._last_time = time.time()
            self._last_step = step
            return 0
        steps = step - self._last_step
        duration = time.time() - self._last_time
        self._last_time += duration
        self._last_step = step
        return steps / duration

    def offline_scalar(self, name, value, step):
        self._writer.add_scalar("scalars/" + name, value, step)

    def offline_video(self, name, value, step):
        if np.issubdtype(value.dtype, np.floating):
            value = np.clip(255 * value, 0, 255).astype(np.uint8)
        B, T, H, W, C = value.shape
        value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B * W))
        self._writer.add_video(name, value, step, self._video_fps)