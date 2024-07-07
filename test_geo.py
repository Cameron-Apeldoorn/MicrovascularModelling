from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import numpy as np
import getfem as gf
import sys
import os
import math
import pyvista as pv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import RegularPolygon

if len(sys.argv) < 2:
    print("Usage: python test_picard.py <config_file_name>")
    sys.exit(1)

config_file = sys.argv[1]

config_string = "./config/"+ config_file +".json"
config = Config.load_config(config_string)

# CONFIG PARSER #
cylinder_test, new_mesh, mesh_path, output_path, test_name = config.parse_run()

my_tree = Tree()

def positions(w,h):
    poss = []
    for y in range(0,h+1):
        if y%2 == 0:
            poss = [(x,y) for x in range(0,w+1)] + poss
        else:
            x = 0.5
            while x<=w:
                poss = [(x,y)] + poss
                x = x+1
    return poss

w = 5
h = 5
pos = positions(w,h)
x1 = 5e-4
y1 = 5e-4

min_x_in = 0
max_x_in = w
min_x_out = 0.15 * x1
max_x_out = 0.85 * x1
min_y_in = 0
max_y_in = h
min_y_out = 0.15 * y1
max_y_out = 0.85 * y1

x_coord = []
y_coord = []
for coordinates in pos:
    x = coordinates[0]
    y = coordinates[1]
    scaled_x = min_x_out + (x - min_x_in) * (max_x_out - min_x_out) / (max_x_in - min_x_in)
    scaled_y = min_y_out + (y - min_y_in) * (max_y_out - min_y_out) / (max_y_in - min_y_in)
    x_coord.append(scaled_x)
    y_coord.append(scaled_y)

# fig = plt.scatter(x_coord,y_coord)
# plt.show()

def calc_polygons(startx, starty, endx, endy, radius):
    sl = (2 * radius) * math.tan(math.pi / 6)

    # calculate coordinates of the hexagon points
    p = sl * 0.5
    b = sl * math.cos(math.radians(30))
    w = b * 2
    h = 2 * sl


    origx = startx
    origy = starty

    # offsets for moving along and up rows
    xoffset = b
    yoffset = 3 * p

    points = []
    edges = []
    row = 1
    counter = 0

    while starty < endy:
        if row % 2 == 0:
            startx = origx + xoffset
        else:
            startx = origx
        while startx < endx:
            p1x = startx
            p1y = starty + p
            p2x = startx
            p2y = starty + (3 * p)
            p3x = startx + b
            p3y = starty + h
            p4x = startx + w
            p4y = starty + (3 * p)
            p5x = startx + w
            p5y = starty + p
            p6x = startx + b
            p6y = starty
            vertices = [
                (p1x, p1y),
                (p2x, p2y),
                (p3x, p3y),
                (p4x, p4y),
                (p5x, p5y),
                (p6x, p6y)
                ]
            lines = [
                (0,1),
                (1,2),
                (2,3),
                (3,4),
                (4,5),
                (5,0),
                ]
            points.append(vertices)
            edges.append(lines)
            counter += 1
            startx += w
        starty += yoffset
        row += 1
    return points, edges

def points_and_edges_to_tree(points,edges,z_pos):
    hexagon_count = 0
    point_ref = []

    for point_set in points:
        for point in point_set:
            x = point[0]*3/5 + z_pos
            y = point[1]*3/5 + z_pos
            node_id = my_tree.add_node([3e-5,x,y])
            point_ref.append(node_id)
    
    for edge_set in edges:
        for edge in edge_set:
            node_1 = point_ref[edge[0]+hexagon_count*6]
            node_2 = point_ref[edge[1]+hexagon_count*6]
            my_tree.add_segment(node_1,node_2,radius=10e-6)
        hexagon_count += 1

    min_x = 1.5e-4
    min_y = 1.2e-4
    min_x_list = []
    min_y_list = []
    max_x = 4.5e-4
    max_y = 4.2e-4
    max_x_list = []
    max_y_list = []
    for keys in my_tree.node_dict.keys():
        if my_tree.node_dict[keys].location()[1] < min_x:
            min_x_list.append(keys)
        if my_tree.node_dict[keys].location()[2] < min_y:
            min_y_list.append(keys)
        if my_tree.node_dict[keys].location()[1] > max_x:
            max_x_list.append(keys)
        if my_tree.node_dict[keys].location()[2] > max_y:
            max_y_list.append(keys)

    for node_id in min_y_list:
        loc = my_tree.node_dict[node_id].location()
        loc[0] = 0
        inlet = my_tree.add_inlet(list(loc))
        my_tree.add_segment(inlet,node_id,radius=10e-6)


    for node_id in max_y_list:
        loc = my_tree.node_dict[node_id].location()
        loc[0] = 0
        outlet = my_tree.add_outlet(list(loc))
        my_tree.add_segment(node_id,outlet,radius=10e-6)

    return

dim = 5e-4

points, edges = calc_polygons(0,0,dim,dim,dim/5)

# x = []
# y = []
# for polygon in points:
#     for vertex in polygon:
#         x.append(vertex[0])
#         y.append(vertex[1])

# fig = plt.scatter(x,y)
# plt.show()

points_and_edges_to_tree(points,edges,dim/5)
print(my_tree)
# for keys in my_tree.node_dict.keys():
#     print(my_tree.check_node_segment_ids(keys))

my_tree.populate_junctions()
my_tree.visualize_geometry()
my_tree.save_from_config(config)

# def honeycomb_pattern(square_size):
#     m = 10
#     n = 10

#     hexagon_size_x = square_size / m
#     hexagon_size_y = square_size / (n * np.sqrt(3) / 2)
#     hexagon_size = min(hexagon_size_x, hexagon_size_y)

#     dx = 3 / 2 * hexagon_size
#     dy = np.sqrt(3) * hexagon_size

#     hexagon_vertices = []
#     connectivity_list = []

#     for i in range(n):
#         for j in range(m):
#             x = j * dx
#             y = i * dy
#             if j % 2 == 1:
#                 y += dy / 2

#             # Calculate hexagon vertices
#             vertices = []
#             for k in range(6):
#                 angle = k * (2 * np.pi / 6)
#                 vx = x + hexagon_size * np.cos(angle)
#                 vy = y + hexagon_size * np.sin(angle)

#                 # Ensure vertices fit within the square [0, square_size] and [0, square_size]
#                 vx = max(0, min(vx, square_size))
#                 vy = max(0, min(vy, square_size))
#                 vertices.append((vx, vy))

#             hexagon_vertices.extend(vertices[:-1])  # Exclude the last vertex to avoid duplication

#             # Connectivity list
#             current_index = i * m + j
#             if j < m - 1:
#                 connectivity_list.append((current_index, current_index + 1))
#             if i < n - 1:
#                 connectivity_list.append((current_index, current_index + m))
#             if j % 2 == 0 and i < n - 1:
#                 connectivity_list.append((current_index, current_index + m + 1))
#             elif j % 2 == 1 and j < m - 1 and i < n - 1:
#                 connectivity_list.append((current_index, current_index + m - 1))

#     return hexagon_vertices, connectivity_list

# # Example usage for a 10 by 10 square
# square_size = 10
# vertices, connectivity = honeycomb_pattern(square_size)

# # Plotting
# fig, ax = plt.subplots()
# for i in range(0, len(vertices), 6):
#     hexagon = plt.Polygon(vertices[i:i+6], edgecolor='black', fill=None)
#     ax.add_patch(hexagon)

# ax.set_xlim(0, square_size)
# ax.set_ylim(0, square_size)
# ax.set_aspect('equal', 'box')
# plt.show()