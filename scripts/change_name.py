import os
import sys
import re

def simple_rename(folder_path):
    """简单重命名版本，无确认和备份"""
    for filename in os.listdir(folder_path):
        old_path = os.path.join(folder_path, filename)
        
        if os.path.isfile(old_path) and filename.endswith('.npz'):
            # 按'-'分割文件名
            parts = filename.split('-')
            if len(parts) >= 3:
                # 组合第一部分和最后一部分
                new_filename = f"{parts[0]}-{parts[-1]}"
                new_path = os.path.join(folder_path, new_filename)
                
                # 重命名
                os.rename(old_path, new_path)
                print(f"{filename} -> {new_filename}")

if __name__ == "__main__":
    # 支持命令行参数
    folder_path = "/home/syk/Project/dreamerv3-torch/train_data_2/horizon_3_2/eval_eps"
    
    if os.path.exists(folder_path):
        simple_rename(folder_path)
        print("完成！")
    else:
        print("文件夹不存在！")