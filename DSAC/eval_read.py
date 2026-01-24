import numpy as np
import glob
import os

def load_npy_files_from_eval():
    # 获取当前目录下的eval文件夹中所有npy文件
    npy_files = glob.glob('/home/vci/dreamerv3-carla/DSAC/results/DSAC_V22_carla/260107-162214/evaluator/*.npy')
    
    data_dict = {}
    afrs = []
    max_afrs = []
    stds = []
    collison = 0
    completion_rates = []
    import cv2 
    i = 0
    for file_path in npy_files:
      
        i+=1
        # 加载npy文件
        data = np.load(file_path, allow_pickle=True) 
        data = data.item() 

        
        action = np.array(data['action_list']).reshape(-1,2)
        # collison += data['collision_episode']
        # cur_action = 0.0
        # new_action = []
        # for a in action:
        #     a[1] = cur_action * 0.5 + a[1] * 0.5 / 4
        #     new_action.append(a)
        #     cur_action = a[1]
        # action = np.array(new_action)
        af_1 = np.abs(action[1:,0]-action[:-1,0])
        af_2 = np.abs(action[1:,1]-action[:-1,1])
        afrs.append([np.mean(af_1),np.mean(af_2)])
        max_afrs.append([np.max(af_1),np.max(af_2)])
        stds.append([np.std(action[:,0]),np.std(action[:,1])])

        # 
        final_info = data['infos'][-1]
            
        length = len(data['infos'])
        completed = final_info[0]['route_completion']['route_completed_in_m']
        total = final_info[0]['route_completion']['route_length_in_m']
        # image = final_info[0]['terminal_observation']['image']
        cv2.imwrite(f'/home/vci/dreamerv3-carla/DSAC/results/DSAC_V22_carla/260107-190249/evaluator/{i}.png',final_info[0]['terminal_observation']['image'][...,[2,1,0]])
        if total > 0 and length < 450:
            completion_rates.append(completed / total * 100)
        else:
            completion_rates.append(100)

    avg_completion_rate = np.mean(completion_rates)
    print("平均完成率: {:.2f}%".format(avg_completion_rate))
    print(np.mean(afrs,axis=0))
    print(np.mean(max_afrs,axis=0))
    print(np.mean(stds,axis=0))
    print(collison)
    
    return data_dict

# 使用示例
if __name__ == "__main__":
    npy_data = load_npy_files_from_eval()
    
    # 访问数据
    for key, value in npy_data.items():
        print(f"\n文件: {key}")
        print(f"数据形状: {value.shape}")
        print(f"数据类型: {value.dtype}")
        print(f"前5个数据（如果是一维）: {value[:5] if value.ndim == 1 else '多维数组'}")