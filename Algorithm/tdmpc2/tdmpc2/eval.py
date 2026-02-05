import pathlib
import collections
import numpy as np
import io
def save_episodes(directory, episodes):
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
    return True

def load_all_episodes(directory, num_episodes=None, allow_pickle=True):
    directory = pathlib.Path(directory).expanduser()
    episodes = collections.OrderedDict()
    idx = 0
    outside_route_lane = 0
    route_deviation= 0
    blocked = 0
    collision = 0
    run_red_light = 0
    encounter_light = 0
    run_stop_sign = 0
    timeout = 0
    c_vehicle_stuck = 0
    c_route_deviation = 0
    c_lat_angle = 0
    c_lat_dist = 0
    success = 0
    for filename in sorted(directory.glob("*.npz")):
        try:
            with filename.open("rb") as f:
                episode = np.load(f, allow_pickle=allow_pickle)
                episode = {k: episode[k] for k in episode.keys()}
                episode['obses'] = None
                outside_route_lane += episode['infos'][-1]['outside_route_lane'] if episode['infos'][-1]['outside_route_lane'] is not None else 0
                route_deviation += episode['infos'][-1]['route_deviation'] if episode['infos'][-1]['route_deviation'] is not None else 0
                blocked += episode['infos'][-1]['terminal_debug']['end_info']['c_blocked']
                c_route_deviation += episode['infos'][-1]['terminal_debug']['end_info']['c_route_deviation']
                c_vehicle_stuck += episode['infos'][-1]['terminal_debug']['end_info']['c_vehicle_stuck']
                c_lat_dist += episode['infos'][-1]['terminal_debug']['end_info']['c_lat_dist']
                c_lat_angle += episode['infos'][-1]['terminal_debug']['end_info']['c_lat_angle']
                collision += episode['infos'][-1]['terminal_debug']['end_info']['c_collision']
                run_red_light += episode['infos'][-1]['run_red_light'] if episode['infos'][-1]['run_red_light'] is not None else 0
                encounter_light += episode['infos'][-1]['encounter_light'] if episode['infos'][-1]['encounter_light'] is not None else 0
                run_stop_sign += episode['infos'][-1]['run_stop_sign'] if episode['infos'][-1]['run_stop_sign'] is not None else 0
                timeout += episode['infos'][-1]['timeout'] if episode['infos'][-1]['timeout'] is not None else 0
                success += episode['success']
        except Exception as e:
            print(f"Could not load episode: {e}")
            continue
        episodes[str(filename)] = episode
        idx += 1
        if num_episodes is not None and idx >= num_episodes:
            break
    print("outside_route_lane: ", outside_route_lane)
    print("route_deviation: ", route_deviation)
    print("blocked: ", blocked)
    print("collision: ", collision)
    print("run_red_light: ", run_red_light)
    print("encounter_light: ", encounter_light)
    print("run_stop_sign: ", run_stop_sign)
    print("timeout: ", timeout)
    print("success: ", success)
    print("c_vehicle_stuck: ", c_vehicle_stuck)
    print("c_route_deviation: ", c_route_deviation)
    print("c_lat_angle: ", c_lat_angle)
    print("c_lat_dist: ", c_lat_dist)
    return episodes


path = "/home/vci/dreamerv3-carla/logs/carla_6/eval_pi_155000"
eval_eps = load_all_episodes(path, num_episodes=500, allow_pickle=True)
all_actions = []
success = 0
all = 0
vel = []
route_completed_in_m = 0
for _, episode in eval_eps.items():
    all += 1
    for key, val in episode.items():
        # if key == 'actions':
        #     all_actions.append(val)
        if key == 'success':
            success += val
        # if key == 'infos':

        # if key == 'infos':
        #     # if val['collision'] is not None:
        #     #     # or val['run_red_light'] is not None \
        #     #     #     or val['encounter_light'] is not None \
        #     #     #         or val['run_stop_sign'] is not None \
        #     #     #             or val['route_deviation'] is not None \
        #     #     #                 or val['outside_route_lane'] is not None :
        #     #     unsuccess += 1
        #     route_completed_in_m += val['route_completion']['route_completed_in_m']
        # if key == 'obs_state':
        #     vel = val[:,9]
# vel = np.array(vel)
# vel = vel[vel > 0.01]
# actions = np.concatenate(all_actions,axis=0)
# action_mean = np.mean(actions,axis=0)
# action_std = np.std(actions, axis=0)
# vel_mean = np.mean(vel,axis=0)
# vel_std = np.std(vel, axis=0)
print("------------------------------------------------")
# print("action_mean: ", action_mean)
# print("action_std: ", action_std)
print("success: ", success)
print("all: ", all)
# print("vel_mean: ", vel_mean)
# print("vel_std: ", vel_std)
print("unsuccess rate: ", success/all)
print("route_completed_in_m: ", route_completed_in_m)
print("route_completed_in_m_mean: ", route_completed_in_m/all)
print('end')