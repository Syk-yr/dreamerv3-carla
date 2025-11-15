from utils.buffer import load_all_episodes
import numpy as np

# directorys = ["dreamer_carla_lips_2",\
#             "dreamer_carla_clip_horizon",\
#             "dreamer_carla_4_warm_start_wm",\
#             "dreamer_carla_lips_horizon"]
directorys = ['collision_lipts_3']
for directory in directorys:
    path = "/home/syk/Project/dreamerv3-torch/train_data_2/" + directory + "/eval_eps"
    eval_eps = load_all_episodes(path, num_episodes=1000, allow_pickle=True)
    all_actions = []
    unsuccess = 0
    all = 0
    vel = []
    route_completed_in_m = 0
    for _, episode in eval_eps.items():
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
            if key == 'obs_state':
                vel = val[:,9]
    vel = np.array(vel)
    vel = vel[vel > 0.01]
    actions = np.concatenate(all_actions,axis=0)
    action_mean = np.mean(actions,axis=0)
    action_std = np.std(actions, axis=0)
    vel_mean = np.mean(vel,axis=0)
    # vel_std = np.std(vel, axis=0)
    print("------------------------" + directory + "------------------------")
    print("action_mean: ", action_mean)
    print("action_std: ", action_std)
    print("unsuccess: ", unsuccess)
    print("all: ", all)
    print("vel_mean: ", vel_mean)
    # print("vel_std: ", vel_std)
    print("unsuccess rate: ", unsuccess/all)
    print("route_completed_in_m: ", route_completed_in_m)
    print("route_completed_in_m_mean: ", route_completed_in_m/all)
    print('end')