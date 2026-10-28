import os
import csv
import xml.etree.ElementTree as ET
from xml.dom import minidom

def csv_to_xml(input_folder, output_file):
    """
    将文件夹中的所有CSV文件转换为单一XML文件
    :param input_folder: 包含CSV文件的文件夹路径
    :param output_file: 输出的XML文件路径
    """
    # 创建根元素
    root = ET.Element("routes")
    
    # 获取所有CSV文件并按文件名排序
    csv_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.csv')])
    
    for route_id, csv_file in enumerate(csv_files):
        # 创建route元素
        route_elem = ET.SubElement(root, "route", id=str(route_id))
        # 创建ego_vehicle元素
        vehicle_elem = ET.SubElement(route_elem, "ego_vehicle", id="hero")
        
        # 读取CSV文件
        with open(os.path.join(input_folder, csv_file), 'r') as f:
            reader = csv.reader(f, delimiter=' ') # csv.DictReader(f)
            for row in reader:
                print(row)
                # 创建waypoint元素
                wp_elem = ET.SubElement(vehicle_elem, "waypoint")
                wp_elem.set("x", row[0])
                wp_elem.set("y", row[1])
                wp_elem.set("z", "0.01")
                wp_elem.set("yaw", row[2])
                wp_elem.set("pitch", "0.0")
                wp_elem.set("roll", "0.0")

    
    # 生成XML字符串
    xml_str = ET.tostring(root, encoding='utf-8')
    
    # 使用minidom美化XML
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent="  ", encoding="utf-8")
    
    # 写入输出文件
    with open(output_file, 'wb') as f:
        f.write(pretty_xml)

if __name__ == "__main__":
    # 配置路径
    input_folder = "envs/carla_gym/envs/roundabout/path_smooth"
    output_file = "/home/yk/syk/dreamer_carla/envs/carla_gym/envs/roundabout/Town03/routes.xml"
    
    # 执行转换
    csv_to_xml(input_folder, output_file)
    print(f"转换完成！已生成: {output_file}")