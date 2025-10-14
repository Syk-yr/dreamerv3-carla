import numpy as np
import csv

# 读取csv文件为numpy数组
data = np.loadtxt('points.csv', delimiter=',')

# 计算前后点的差值
dx = np.empty(data.shape[0])
dy = np.empty(data.shape[0])

# 中间点用中心差分
dx[1:-1] = (data[2:, 0] - data[:-2, 0]) / 2
dy[1:-1] = (data[2:, 1] - data[:-2, 1]) / 2

# 首尾点用前后差分
dx[0] = data[1, 0] - data[0, 0]
dy[0] = data[1, 1] - data[0, 1]
dx[-1] = data[-1, 0] - data[-2, 0]
dy[-1] = data[-1, 1] - data[-2, 1]

# 计算朝向角yaw（弧度）
yaw = np.arctan2(dy, dx)

# 只保留前三列和新计算的yaw列
result = np.column_stack((data[:, :3], yaw))

# 保存为csv文件
with open('points_oriented.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    for row in result:
        writer.writerow(['%.8f' % val for val in row])
