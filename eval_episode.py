from utils.buffer import load_all_episodes
import numpy as np

# directorys = ["dreamer_carla_lips_2",\
#             "dreamer_carla_clip_horizon",\
#             "dreamer_carla_4_warm_start_wm",\
#             "dreamer_carla_lips_horizon"]
directorys = ['norm']
for directory in directorys:
    path = "/home/yk/syk/dreamerv3-carla/train_data/" + directory + "/eval_eps"
    eval_eps = load_all_episodes(path, num_episodes=1000, allow_pickle=True)
    all_actions = []
    unsuccess = 0
    all = 0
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

    actions = np.concatenate(all_actions,axis=0)
    action_mean = np.mean(actions,axis=0)
    action_std = np.std(actions, axis=0)
    print("------------------------" + directory + "------------------------")
    print("action_mean: ", action_mean)
    print("action_std: ", action_std)
    print("unsuccess: ", unsuccess)
    print("all: ", all)
    print("unsuccess rate: ", unsuccess/all)
    print("route_completed_in_m: ", route_completed_in_m)
    print("route_completed_in_m_mean: ", route_completed_in_m/all)
    print('end')