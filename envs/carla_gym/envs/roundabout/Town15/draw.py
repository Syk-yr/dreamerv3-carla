import matplotlib.pyplot as plt
import numpy as np


def plot_points_from_file(filename):
    """
    从文件中读取点数据并绘制
    文件格式：每行包含6个数值 (x, y, z, rx, ry, rz)
    """
    # 读取数据
    points = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                values = line.split()
                if len(values) >= 2:  # 至少需要x和y坐标
                    try:
                        x = float(values[0])
                        y = float(values[1])
                        points.append((x, y))
                    except ValueError:
                        continue
    
    if not points:
        print("没有找到有效的点数据")
        return
    
    # 转换为numpy数组
    points = np.array(points)
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    
    # 创建图形
    plt.figure(figsize=(12, 10))
    
    # 绘制散点图
    plt.scatter(x_coords, y_coords, s=1, alpha=0.6, c='blue', edgecolors='none')
    
    # 添加索引标识
    # 为了避免图像过于拥挤，只显示部分点的索引
    # 可以选择每隔一定间隔显示索引，或者只显示前N个点
    step = max(1, len(points) // 50)  # 最多显示50个索引标签
    
    for i in range(0, len(points), step):
        plt.annotate(str(i), 
                    (x_coords[i], y_coords[i]), 
                    xytext=(5, 5), 
                    textcoords='offset points',
                    fontsize=8,
                    alpha=0.7,
                    color='red')
    
    # 设置标题和标签
    plt.title('xy', fontsize=16, fontweight='bold')
    plt.xlabel('X', fontsize=12)
    plt.ylabel('Y', fontsize=12)
    
    # 添加网格
    plt.grid(True, alpha=0.3)
    
    # 设置坐标轴等比例
    plt.axis('equal')
    
    # 显示统计信息
    print(f"总共绘制了 {len(points)} 个点")
    print(f"X坐标范围: {x_coords.min():.2f} 到 {x_coords.max():.2f}")
    print(f"Y坐标范围: {y_coords.min():.2f} 到 {y_coords.max():.2f}")
    print(f"显示了 {len(range(0, len(points), step))} 个索引标签")
    
    # 保存图片
    plt.savefig('points_visualization.png', dpi=300, bbox_inches='tight')
    print("图片已保存为 'points_visualization.png'")
    
    # 显示图形
    plt.show()

def plot_points_with_all_indices(filename):
    """
    从文件中读取点数据并绘制，显示所有点的索引
    """
    # 读取数据
    points = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                values = line.split()
                if len(values) >= 2:  # 至少需要x和y坐标
                    try:
                        x = float(values[1])
                        y = float(values[2])
                        points.append((x, y))
                    except ValueError:
                        continue
    
    if not points:
        print("没有找到有效的点数据")
        return
    
    # 转换为numpy数组
    points = np.array(points)
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    
    # 创建图形
    plt.figure(figsize=(15, 12))
    
    # 绘制散点图
    plt.scatter(x_coords, y_coords, s=2, alpha=0.8, c='blue', edgecolors='none')
    
    # 添加所有索引标识
    for i in range(len(points)):
        plt.annotate(str(i), 
                    (x_coords[i], y_coords[i]), 
                    xytext=(2, 2), 
                    textcoords='offset points',
                    fontsize=6,
                    alpha=0.6,
                    color='red')
    
    # 设置标题和标签
    plt.title('xy', fontsize=16, fontweight='bold')
    plt.xlabel('X', fontsize=12)
    plt.ylabel('Y', fontsize=12)
    
    # 添加网格
    plt.grid(True, alpha=0.3)
    
    # 设置坐标轴等比例
    plt.axis('equal')
    
    # 显示统计信息
    print(f"总共绘制了 {len(points)} 个点")
    print(f"X坐标范围: {x_coords.min():.2f} 到 {x_coords.max():.2f}")
    print(f"Y坐标范围: {y_coords.min():.2f} 到 {y_coords.max():.2f}")
    print(f"显示了所有 {len(points)} 个索引标签")
    
    # 保存图片
    plt.savefig('points_with_all_indices.png', dpi=300, bbox_inches='tight')
    print("图片已保存为 'points_with_all_indices.png'")
    
    # 显示图形
    plt.show()

def plot_points_3d_from_file(filename):
    """
    从文件中读取点数据并绘制3D图
    """
    # 读取数据
    points = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                values = line.split()
                if len(values) >= 3:  # 需要x, y, z坐标
                    try:
                        x = float(values[0])
                        y = float(values[1])
                        z = float(values[2])
                        points.append((x, y, z))
                    except ValueError:
                        continue
    
    if not points:
        print("没有找到有效的3D点数据")
        return
    
    # 转换为numpy数组
    points = np.array(points)
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    z_coords = points[:, 2]
    
    # 创建3D图形
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制3D散点图
    scatter = ax.scatter(x_coords, y_coords, z_coords, s=1, alpha=0.6, c=z_coords, cmap='viridis')
    
    # 设置标题和标签
    ax.set_title('3D点数据可视化', fontsize=16, fontweight='bold')
    ax.set_xlabel('X 坐标', fontsize=12)
    ax.set_ylabel('Y 坐标', fontsize=12)
    ax.set_zlabel('Z 坐标', fontsize=12)
    
    # 添加颜色条
    plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20)
    
    # 显示统计信息
    print(f"总共绘制了 {len(points)} 个3D点")
    print(f"X坐标范围: {x_coords.min():.2f} 到 {x_coords.max():.2f}")
    print(f"Y坐标范围: {y_coords.min():.2f} 到 {y_coords.max():.2f}")
    print(f"Z坐标范围: {z_coords.min():.2f} 到 {z_coords.max():.2f}")
    
    # 保存图片
    plt.savefig('points_3d_visualization.png', dpi=300, bbox_inches='tight')
    print("3D图片已保存为 'points_3d_visualization.png'")
    
    # 显示图形
    plt.show()

if __name__ == "__main__":
    filename = "/home/syk/Project/dreamerv3-torch/envs/carla_gym/envs/roundabout/Town15/town15point.txt"
    
    # print("正在绘制2D点图（带部分索引）...")
    # plot_points_from_file(filename)
    
    print("\n正在绘制2D点图（带所有索引）...")
    plot_points_with_all_indices(filename)
    
    # print("\n正在绘制3D点图...")
    # plot_points_3d_from_file(filename)