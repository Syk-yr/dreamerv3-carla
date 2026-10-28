import torch
import numpy as np

import matplotlib.pyplot as plt
def save_evaluation_test(env,all_time,path):
    data = {
      # evaluation
      'all_time':all_time,
      'drive_all_long':env.drive_all_long,
      'collision_all':env.collision_all,
      'collision_inter':env.collision_inter,
      'collision_outer':env.collision_outer,
      'OutOfLane':env.OutOfLane,
      'all_traj':env.all_traj,
      'done_type':env.done_type,
      'speed_eval':env.speed_eval,
      'acc_eval':env.acc_eval,
      'dyaw_dt_t':env.dyaw_dt_t,
      }
    torch.save(data,path)

def save_evaluation_test2(env,sac_time,rule_time,sac_episode,rule_episode,path):
    data = {
      # evaluation
      'sac_time':sac_time,
      'rule_time':rule_time,
      'sac_episode':sac_episode,
      'rule_episode':rule_episode,
      'drive_all_long':env.drive_all_long,
      'collision_all':env.collision_all,
      'collision_inter':env.collision_inter,
      'collision_outer':env.collision_outer,
      'OutOfLane':env.OutOfLane,
      'all_traj':env.all_traj,
      'done_type':env.done_type,
      'speed_eval':env.speed_eval,
      'acc_eval':env.acc_eval,
      'dyaw_dt_t':env.dyaw_dt_t,
      }
    torch.save(data,path)

def save_evaluation_test3(env,all_time,episode,path):
    data = {
      'episode':episode,
      'all_time':all_time,
      'drive_all_long':env.drive_all_long,
      'collision_all':env.collision_all,
      'collision_inter':env.collision_inter,
      'collision_outer':env.collision_outer,
      'OutOfLane':env.OutOfLane,
      'all_traj':env.all_traj,
      'done_type':env.done_type,
      'speed_eval':env.speed_eval,
      'acc_eval':env.acc_eval,
      'dyaw_dt_t':env.dyaw_dt_t,
      }
    torch.save(data,path)


def get_cthres(path):
  data = torch.load(path)
  sac_time = data['sac_time']
  rule_time = data['rule_time']
  sac_episode = data['sac_episode']
  rule_episode = data['rule_episode']
  drive_all_long = data['drive_all_long']
  collision_all = np.array(data['collision_all'])
  collision_inter = data['collision_inter']
  collision_outer = data['collision_outer']
  OutOfLane = data['OutOfLane']
  all_traj = data['all_traj']
  done_type = data['done_type']
  speed_eval = data['speed_eval']
  acc_eval = data['acc_eval']
  dyaw_dt_t = data['dyaw_dt_t']
  # plt.scatter(collision_all[:,0],collision_all[:,1])
  # plt.show()
  print('=============================================')
  print('---------------------------------------------')
  print('sac_time:{},sac_episode:{}'.format(sac_time,sac_episode))
  print('rule_time:{},rule_episode:{}'.format(rule_time,rule_episode))
  print('---------------------------------------------')
  print('sac_time:{}%,sac_episode:{}%'.format(sac_time/(sac_time+rule_time)*100,sac_episode / (sac_episode + rule_episode) * 100))
  print('rule_time:{}%,rule_episode:{}%'.format(rule_time/(sac_time+rule_time)*100,rule_episode / (sac_episode + rule_episode) * 100))
  print('done_type:{}'.format(done_type))
  print('=============================================')
def main():
  path = '/home/syk/SAC_RL/evaluation/cthres_data/c_info_sac_hksac_'
  path_list = ['0.pt','0.25.pt','0.5.pt','0.75.pt','1.0.pt']
  # path = '/home/syk/SAC_RL/evaluation/cthres_data/c_info_0.5_'
  # path_list = ['1.pt','2.pt','4.pt','7.pt','11.pt']
  for ll in path_list:
    get_cthres(path+ll)
  # remove(path+'0.0.pt',path+'0.25.pt')
if __name__ == '__main__':
  main()
