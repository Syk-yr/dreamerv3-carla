import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.buffer import load_all_episodes
import cv2
import numpy as np

path = '/home/yukang.shi/workspace/dreamerv3-carla/outputs/collison_horizon/eval_eps'
eval_eps = load_all_episodes(path, num_episodes=10, allow_pickle=True)

output_dir = os.path.join(path, 'videos')
os.makedirs(output_dir, exist_ok=True)
for epi_key, episode in eval_eps.items():
    # 假设'image'在episode字典中
    if 'image' not in episode:
        print(f"Episode {epi_key}没有'image'，跳过。")
        continue
    imgs = episode['image']  # numpy数组, shape: [T, H, W, C]
    if isinstance(imgs, list):
        imgs = np.array(imgs)
    # 处理灰度情况
    if imgs.ndim == 3:
        imgs = imgs[..., None]  # [T, H, W, 1]
    if imgs.shape[-1] == 1:
        imgs = np.repeat(imgs, 3, axis=-1)
    # 转uint8
    if imgs.dtype != np.uint8:
        imgs = (imgs * 255.0).clip(0, 255).astype(np.uint8)
    h, w = imgs.shape[1], imgs.shape[2]
    # video路径，去掉.npz后缀再加.avi
    epi_key_no_ext = epi_key
    if isinstance(epi_key_no_ext, str) and epi_key_no_ext.endswith('.npz'):
        epi_key_no_ext = epi_key_no_ext[:-4]
    video_path = os.path.join(output_dir, f"{epi_key_no_ext}.avi")
    # 使用广泛兼容的MJPG编码格式（Ubuntu下推荐）
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(video_path, fourcc, 10, (w, h))
    for img in imgs:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        out.write(img_bgr)
    out.release()
    print(f"Episode {epi_key}视频已保存到{video_path}（使用MJPG编码，建议Ubuntu下用VLC/mpv播放）")