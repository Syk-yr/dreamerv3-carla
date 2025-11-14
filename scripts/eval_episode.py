import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.buffer import load_all_episodes,load_episode
import numpy as np
import matplotlib.pyplot as plt
import cv2

episode = load_episode('/home/syk/Project/dreamerv3-torch/train_data_2/colloision_horizion_lips_3/eval_eps_1/20251112T110655-bacc61adba5d4247974bd574103528a6-358.npz')

for i, image in enumerate(episode['image']):
    cv2.imwrite(f'/home/syk/Project/dreamerv3-torch/pictures/image_collision/{i}.png', image[...,[2,1,0]])

action = episode['action']
velocity = episode['obs_state'][:,9].reshape(-1,1)

data = np.concatenate([action,velocity],axis=1)
np.savetxt('/home/syk/Project/dreamerv3-torch/pictures/image_collision/action_vel.csv',data)

print('----')