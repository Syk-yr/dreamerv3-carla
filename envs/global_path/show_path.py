import matplotlib.pyplot as plt
import numpy as np

import pandas as pd
import os
from solve_by_osqp import Solve_osqp
import math
global_path = []
def distance(p1, p2):
    """计算两个点之间的欧几里得距离"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
def remove_close_points(path, min_distance=1.0):
    if len(path) < 2:
        return path  # 如果点的数量小于2，直接返回
    
    filtered_path = [path[0]]  # 保留第一个点
    
    for i in range(1, len(path)):
        if distance(filtered_path[-1], path[i]) > min_distance:
            filtered_path.append(path[i])
    print(len(filtered_path),len(path))
    return np.array(filtered_path)
def cal_theta(path):
    for i in range(len(path)-1):
        delta_x = path[i+1,0] - path[i,0]
        delta_y = path[i+1,1] - path[i,1]
        path[i,2] = math.atan2(delta_y, delta_x)*180/math.pi
    path[-1,2] =path[-2,2]
    return path

def show_path(path, title):
    plt.figure()
    plt.title(title)
    path = path[:,1:]
    
    solve = Solve_osqp()
    
    path_smooth,flag = solve.solve_osqp(path, 1.0)
    if(flag == False):
        print('path is not smooth', title)
        return False
    # path_smooth = check_path(path_smooth)
    path_smooth = remove_close_points(path_smooth, 1.0)
    
    path_smooth = np.array(path_smooth)
    global_path.append(path_smooth)
    np.savetxt('envs/global_path/path_smooth/'+title, path_smooth, fmt='%.4f')
    plt.plot(path[:,0], path[:,1], 'r',marker='o')
    plt.plot(path_smooth[:,0], path_smooth[:,1], 'b',marker='x')
    # plt.show()
    title.replace('.csv', '')
    plt.savefig('envs/global_path/path_pic/'+title+'.png')
    plt.close()
    return True

# 读当前文件夹下所有的csv文件
directory_path = "envs/global_path/origin_path"
file_list = os.listdir(directory_path)
for file in file_list:
# file = 'path_4_6_0.csv'
    if file.endswith('.csv'):
        data = pd.read_csv(os.path.join(directory_path, file))
        data = data.values
        show_path(data, file)
import pickle
with open('envs/global_path/global_path.pkl', 'wb') as file:
    pickle.dump(global_path, file)
# # 从文件读取列表
# with open('envs/global_path/global_path.pkl', 'rb') as file:
#     loaded_list = pickle.load(file)
# print('finish')
