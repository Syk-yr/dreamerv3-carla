# Start of Selection
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt

def parse_and_plot_routes(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    plt.figure(figsize=(16, 8))
    print(root.findall('route'))

    for route in root.findall('route'):
        x_points = []
        y_points = []
        for vehicle in route.findall('ego_vehicle'):
            print(vehicle.findall('waypoint'))
            for wp in vehicle.findall('waypoint'):
                x = float(wp.get('x'))
                y = float(wp.get('y'))
                x_points.append(x)
                y_points.append(y)
            plt.plot(x_points, y_points, marker='o', label=route.get('id', 'route'))
            

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Routes Visualization')
    plt.legend()
    # plt.grid(True)
    plt.show()
    return

if __name__ == "__main__":
    xml_file = '/home/yk/syk/dreamer_carla/envs/carla_gym/envs/scenario_descriptions/LeaderBoard/Town03/routes.xml'
    parse_and_plot_routes(xml_file)