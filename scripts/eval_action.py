import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.buffer import load_all_episodes
import numpy as np
import matplotlib.pyplot as plt

path = "/home/syk/Project/dreamerv3-torch/train_data_2/new2/eval_eps"
eval_eps = load_all_episodes(path, num_episodes=1000, allow_pickle=True)
unsuccess = 0
all = 0
all_actions = []
all_vel = []
route_completed_in_m = 0
plt.figure(figsize=(18,6))
for _, episode in eval_eps.items():
    route_completed_in_m = 0
    
    vel=[]
    all += 1
    for key, val in episode.items():
        if key == 'action':
            all_actions.append(val)
        if key == 'done_info':
            val = val.tolist()
            if val['collision'] is not None:
                # or val['run_red_light'] is not None \
                #     or val['encounter_light'] is not None \
                #         or val['run_stop_sign'] is not None \
                #             or val['route_deviation'] is not None \
                #                 or val['outside_route_lane'] is not None :
                unsuccess += 1
            route_completed_in_m += val['route_completion']['route_completed_in_m']
        
        if key =='obs_state':
            vel=val[:,9]
            all_actions.append(val[:,9:11])
            

    # actions = np.concatenate(all_actions,axis=0)
    # action_mean = np.mean(actions,axis=0)
    # action_std = np.std(actions, axis=0)


    
    # print("action_mean: ", action_mean)
    # print("action_std: ", action_std)
    # print("unsuccess: ", unsuccess)
    # print("all: ", all)
    # print("unsuccess rate: ", unsuccess/all)
    # print("route_completed_in_m: ", route_completed_in_m)
    # print("route_completed_in_m_mean: ", route_completed_in_m/all)
    # print('end')
    # plt.subplot(3,1,1)
    # plt.plot(np.arange(len(vel)),vel)
    # plt.subplot(3,1,2)
    # plt.plot(np.arange(len(actions)),actions[:,0],marker='o')
    # plt.subplot(3,1,3)
    # plt.plot(np.arange(len(actions)),actions[:,1],marker='o')

# plt.show()
all_actions = np.concatenate(all_actions,axis=1)
np.savetxt('/home/syk/Project/dreamerv3-torch/scripts/action.csv',all_actions,delimiter=',')


    