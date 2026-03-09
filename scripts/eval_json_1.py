import json
import numpy as np

def analyze_episode_statistics(json_file_path):
    """
    分析回合统计数据
    
    Args:
        json_file_path: JSON文件路径
    """
    
    # 读取JSON文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    episodes = data.get('hero', [])
    total_episodes = len(episodes)
    
    if total_episodes == 0:
        print("没有回合数据！")
        return
    
    print("=" * 60)
    print(f"回合统计数据分析 (共{total_episodes}个回合)")
    print("=" * 60)
    
    # 1. 回合成功率统计
    completed_episodes = sum(1 for ep in episodes if ep.get('is_route_completed', 0) > 0)
    success_rate = (completed_episodes / total_episodes) * 100
    
    print("\n1. 回合成功率统计:")
    print(f"   总回合数: {total_episodes}")
    print(f"   成功回合数: {completed_episodes}")
    print(f"   成功率: {success_rate:.2f}%")
    
    # 失败原因统计
    # timeout_episodes = sum(1 for ep in episodes if ep.get('timeout', 0) > 0)
    collision_vehicle_episodes = sum(1 for ep in episodes if ep.get('collisions_vehicle', 0) > 0)
    collision_other_episodes = sum(1 for ep in episodes if ep.get('collisions_others', 0) > 0)
    collision_pedestrian_episodes = sum(1 for ep in episodes if ep.get('collisions_pedestrian', 0) > 0)
    collision_layout_episodes = sum(1 for ep in episodes if ep.get('collisions_layout', 0) > 0)
    
    print("\n   失败原因分析:")
    # print(f"   超时失败: {timeout_episodes} 回合 ({timeout_episodes/total_episodes*100:.1f}%)")
    print(f"   车辆碰撞: {collision_vehicle_episodes} 回合 ({collision_vehicle_episodes/total_episodes*100:.1f}%)")
    print(f"   其他碰撞: {collision_other_episodes} 回合 ({collision_other_episodes/total_episodes*100:.1f}%)")
    print(f"   行人碰撞: {collision_pedestrian_episodes} 回合 ({collision_pedestrian_episodes/total_episodes*100:.1f}%)")
    print(f"   布局碰撞: {collision_layout_episodes} 回合 ({collision_layout_episodes/total_episodes*100:.1f}%)")
    
    # 2. 驾驶距离统计
    completed_distances = [ep.get('route_completed_in_km', 0) for ep in episodes]
    route_lengths = [ep.get('route_length_in_km', 0) for ep in episodes]
    
    # 计算完成率
    completion_rates = []
    for ep in episodes:
        completed = ep.get('route_completed_in_km', 0)
        total = ep.get('route_length_in_km', 0)
        collison = ep.get('collisions_vehicle', 0)
        if total > 0 and collison:
            completion_rates.append(completed / total * 100)
        else:
            completion_rates.append(100)
    
    avg_completion_rate = np.mean(completion_rates)
    
    print("\n2. 驾驶距离统计:")
    print(f"   平均驾驶距离: {np.mean(completed_distances):.4f} km")
    print(f"   最小驾驶距离: {np.min(completed_distances):.4f} km")
    print(f"   最大驾驶距离: {np.max(completed_distances):.4f} km")
    print(f"   总驾驶距离: {np.sum(completed_distances):.4f} km")
    print(f"   平均路线完成率: {avg_completion_rate:.2f}%")
    
    # 3. 动作统计
    actions_means_dim1 = []
    actions_means_dim2 = []
    actions_stds_dim1 = []
    actions_stds_dim2 = []
    
    for ep in episodes:
        actions_mean = ep.get('actions_mean', [0, 0])
        actions_std = ep.get('actions_std', [0, 0])
        
        if len(actions_mean) >= 2:
            actions_means_dim1.append(actions_mean[0])
            actions_means_dim2.append(actions_mean[1])
        
        if len(actions_std) >= 2:
            actions_stds_dim1.append(actions_std[0])
            actions_stds_dim2.append(actions_std[1])
    
    print("\n3. 动作统计:")
    print("   动作均值（维度1 - 油门/前进控制）:")
    print(f"     平均值: {np.mean(actions_means_dim1):.4f}")
    print(f"     范围: [{np.min(actions_means_dim1):.4f}, {np.max(actions_means_dim1):.4f}]")
    print(f"     标准差: {np.std(actions_means_dim1):.4f}")
    
    print("\n   动作均值（维度2 - 转向控制）:")
    print(f"     平均值: {np.mean(actions_means_dim2):.4f}")
    print(f"     范围: [{np.min(actions_means_dim2):.4f}, {np.max(actions_means_dim2):.4f}]")
    print(f"     标准差: {np.std(actions_means_dim2):.4f}")
    
    print("\n   动作标准差（维度1 - 油门/前进控制）:")
    print(f"     平均标准差: {np.mean(actions_stds_dim1):.4f}")
    print(f"     范围: [{np.min(actions_stds_dim1):.4f}, {np.max(actions_stds_dim1):.4f}]")
    
    print("\n   动作标准差（维度2 - 转向控制）:")
    print(f"     平均标准差: {np.mean(actions_stds_dim2):.4f}")
    print(f"     范围: [{np.min(actions_stds_dim2):.4f}, {np.max(actions_stds_dim2):.4f}]")
    
    # 4. 性能指标统计
    rewards = [ep.get('reward', 0) for ep in episodes]
    scores_composed = [ep.get('score_composed', 0) for ep in episodes]
    scores_penalty = [ep.get('score_penalty', 0) for ep in episodes]
    scores_route = [ep.get('score_route', 0) for ep in episodes]
    
    print("\n4. 性能指标统计:")
    print(f"   平均奖励: {np.mean(rewards):.2f}")
    print(f"   奖励范围: [{np.min(rewards):.2f}, {np.max(rewards):.2f}]")
    print(f"   平均综合分数: {np.mean(scores_composed):.4f}")
    print(f"   平均路线分数: {np.mean(scores_route):.4f}")
    print(f"   平均惩罚系数: {np.mean(scores_penalty):.4f}")
    
    # 5. 其他指标统计
    ious = [ep.get('intersection-over-union', 0) for ep in episodes]
    route_devs = [ep.get('route_dev', 0) for ep in episodes]
    
    print("\n5. 其他指标统计:")
    print(f"   平均IoU（交并比）: {np.mean(ious):.4f}")
    print(f"   平均路线偏差: {np.mean(route_devs):.4f}")
    
    # # 6. 详细回合信息
    # print("\n6. 详细回合信息:")
    # for i, ep in enumerate(episodes, 1):
    #     print(f"   回合 {i}:")
    #     print(f"     成功: {'是' if ep.get('is_route_completed', 0) > 0 else '否'}")
    #     print(f"     距离: {ep.get('route_completed_in_km', 0):.4f} km / {ep.get('route_length_in_km', 0):.4f} km")
    #     print(f"     完成率: {(ep.get('route_completed_in_km', 0)/ep.get('route_length_in_km', 1)*100):.1f}%")
    #     print(f"     奖励: {ep.get('reward', 0):.2f}")
    #     print(f"     分数: {ep.get('score_composed', 0):.4f}")
    #     if ep.get('collisions_vehicle', 0) > 0:
    #         print(f"     车辆碰撞: {ep.get('collisions_vehicle', 0):.2f}")
    #     if ep.get('timeout', 0) > 0:
    #         print(f"     超时: 是")
    #     print()
    
    # 7. 生成分析报告
    print("=" * 60)
    print("分析报告:")
    print("=" * 60)
    
    # 问题诊断
    if success_rate == 0:
        print("⚠️ 主要问题: 成功率极低（0%）")
        
        if collision_vehicle_episodes > 0:
            print(f"   • {collision_vehicle_episodes}个回合因车辆碰撞失败")
        
        if timeout_episodes > 0:
            print(f"   • {timeout_episodes}个回合因超时失败")
    
    # 建议
    print("\n💡 改进建议:")
    
    if np.mean(actions_means_dim2) < -0.05:
        print("   • 转向控制偏左，可能需要调整转向策略")
    
    if np.mean(actions_stds_dim1) > 0.3:
        print("   • 油门控制波动较大，建议提高控制稳定性")
    
    if avg_completion_rate < 80:
        print(f"   • 路线完成率较低({avg_completion_rate:.1f}%)，需要提高导航效率")
    
    if collision_vehicle_episodes > 0:
        print("   • 存在车辆碰撞问题，需要改进避障策略")
    
    if timeout_episodes > 0:
        print("   • 存在超时问题，需要提高行驶速度或优化路线规划")

def save_summary_to_file(json_file_path, output_file_path="analysis_summary.txt"):
    """
    保存分析摘要到文件
    
    Args:
        json_file_path: JSON文件路径
        output_file_path: 输出文件路径
    """
    import json
    import numpy as np
    
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    episodes = data.get('hero', [])
    total_episodes = len(episodes)
    
    if total_episodes == 0:
        return
    
    # 计算统计信息
    completed_episodes = sum(1 for ep in episodes if ep.get('is_route_completed', 0) > 0)
    success_rate = (completed_episodes / total_episodes) * 100
    
    completed_distances = [ep.get('route_completed_in_km', 0) for ep in episodes]
    rewards = [ep.get('reward', 0) for ep in episodes]
    scores = [ep.get('score_composed', 0) for ep in episodes]
    
    # 收集动作数据
    actions_means_dim1 = []
    actions_means_dim2 = []
    for ep in episodes:
        actions_mean = ep.get('actions_mean', [0, 0])
        if len(actions_mean) >= 2:
            actions_means_dim1.append(actions_mean[0])
            actions_means_dim2.append(actions_mean[1])
    
    summary = {
        "total_episodes": total_episodes,
        "success_rate": float(success_rate),
        "successful_episodes": completed_episodes,
        "average_distance": float(np.mean(completed_distances)),
        "total_distance": float(np.sum(completed_distances)),
        "average_reward": float(np.mean(rewards)),
        "average_score": float(np.mean(scores)),
        "action_mean_dim1": float(np.mean(actions_means_dim1)) if actions_means_dim1 else 0,
        "action_mean_dim2": float(np.mean(actions_means_dim2)) if actions_means_dim2 else 0,
        "timestamp": "2025-12-05"  # 可以使用 datetime.now() 获取当前时间
    }
    
    with open(output_file_path, 'w', encoding='utf-8') as f:
        f.write("回合统计摘要\n")
        f.write("=" * 40 + "\n")
        for key, value in summary.items():
            if isinstance(value, float):
                f.write(f"{key}: {value:.4f}\n")
            else:
                f.write(f"{key}: {value}\n")
import pathlib
import collections
import io
def load_all_episodes(directory, num_episodes=None, allow_pickle=True):
    directory = pathlib.Path(directory).expanduser()
    episodes = collections.OrderedDict()
    idx = 0
    afrs = []
    stds = []
    max_afrs = []
    collison = 0
    success = 0
    rout_completion_rates = []
    file_names = []
    all = 0
    for filename in sorted(directory.glob("*.npz")):
        try:
            with filename.open("rb") as f:
                episode = np.load(f, allow_pickle=allow_pickle)
                episode = {k: episode[k] for k in episode.keys()}
        except Exception as e:
            print(f"Could not load episode: {e}")
            continue

        # episodes[str(filename)] = episode
        idx += 1
        if num_episodes is not None and idx >= num_episodes:
            break
        # action=episode['actions']
        action=episode['action']
        # success += episode['info'][0]['success']
        # success += episode['done_info'][0]['success']
        success += episode['success'][-1]
        # collison += episode['collision_episode']
        # cur_action = 0.0
        # new_action = []
        # for a in action:
        #     a[1] = cur_action * 0.5 + a[1] * 0.5 / 2
        #     new_action.append(a)
        #     cur_action = a[1]
        # action = np.array(new_action)
        all += 1

        af_1 = np.abs(action[1:,0]-action[:-1,0])
        af_2 = np.abs(action[1:,1]-action[:-1,1])
        afrs.append([np.mean(af_1),np.mean(af_2)])
        file_names.append(str(filename))
        max_afrs.append([np.max(af_1),np.max(af_2)])
        stds.append([np.std(action[:,0]),np.std(action[:,1])])
        # done_info = episode['done_info'].item()
        # rout_info = done_info['route_completion']
        # done_info = episode['info'].item()
        # rout_info = done_info['route_completion']
        # if not episode['success']: # episode['done_info'][0]['success']:# episode['success']: # episode['collision_episode']:episode['info'][0]['success']:
        #     rout_completion_rates.append(rout_info['route_completed_in_m'] / rout_info['route_length_in_m'] * 100)
        # else:
        #     rout_completion_rates.append(100)
    avg_completion_rate = np.mean(rout_completion_rates)
    file_af1 = list(zip(file_names, [afr[1] for afr in afrs]))
    # largest_10 = sorted(file_af1, key=lambda x: x[1], reverse=True)[:40]
    # smallest_10 = sorted(file_af1, key=lambda x: x[1])[:40]
    # print(largest_10)
    print("-----    -----")
    # print(smallest_10)
    print("平均完成率: {:.2f}%".format(avg_completion_rate))
    print(np.mean(afrs,axis=0))
    print(np.mean(max_afrs,axis=0))
    print(np.mean(stds,axis=0))
    print(success/all)
    print(success)
    print(all)
    return episodes


# 使用示例
if __name__ == "__main__":
    # 替换为你的JSON文件路径
    # json_file_path = "/home/syk/workspace/dreamerv3-torch/roach/output/eval/ep_stat_buffer_0.json"
    # load_all_episodes('/home/vci/dreamerv3-carla/outputs/horizon_5/eval_eps')
    # load_all_episodes('/home/vci/dreamerv3-carla/outputs/horizon_10/eval_eps')
    # load_all_episodes('/home/vci/dreamerv3-carla/outputs/horizon_15_2/eval_eps')
    load_all_episodes('/home/syk/dreamerv3-carla/Algorithm/HR/logs/Smooth/train_eps')
    
    # try:
    #     # 执行分析
    #     analyze_episode_statistics(json_file_path)
        
    #     # 保存摘要到文件
    #     save_summary_to_file(json_file_path, "episode_analysis_summary.txt")
    #     print(f"\n摘要已保存到: episode_analysis_summary.txt")
        
    # except FileNotFoundError:
    #     print(f"错误: 找不到文件 {json_file_path}")
    # except json.JSONDecodeError:
    #     print(f"错误: {json_file_path} 不是有效的JSON文件")
    # except Exception as e:
    #     print(f"分析过程中出错: {e}")