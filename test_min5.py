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

if len(sys.argv) < 2:
    print("Usage: python test_picard.py <config_file_name>")
    sys.exit(1)

config_file = sys.argv[1]

config_string = "./config/"+ config_file +".json"
config = Config.load_config(config_string)

# CONFIG PARSER #
cylinder_test, new_mesh, mesh_path, output_path, test_name = config.parse_run()

my_tree = Tree()
def generate_bifurcating_tree(M, N, b1,b2,b3):
    tree_points = []
    tree_ids = []

    # Initialize the first point
    base_id = my_tree.add_inlet([b1/2,b2/2,0])
    # tree_points.append([0, 0.5])
    

    id = my_tree.add_node([b1/2,b2/2,1*b3/(M+N+2)])
    tree_points.append([1, 0.5])
    tree_ids.append(id)

    my_tree.add_segment(base_id,id,radius=16e-6)

    r = 0.4*b1

    for gen in range(0, M):
        prev_gen = []
        prev_ids = []
        for i in range(len(tree_points)):
            x, y = tree_points[i]

            # Bifurcate the point
            left_child = [x + 1, y + 0.25 / (2 ** gen)]
            right_child = [x + 1, y - 0.25 / (2 ** gen)]

            left_angle = (2 * np.pi * left_child[1])
            right_angle = (2 * np.pi * right_child[1])

            rand = 1

            x = r*rand * np.cos(left_angle) + 0.5 * b1  # Shifting the center to (0.5 * b1, 0.5 * b2)
            y = r*rand * np.sin(left_angle) + 0.5 * b2  # Shifting the center to (0.5 * b1, 0.5 * b2)
            z = left_child[0]*b3/(M+N+2)
            left_child_id = my_tree.add_node([x,y,z])

            rand = 1
            x = r*rand * np.cos(right_angle) + 0.5 * b1  # Shifting the center to (0.5 * b1, 0.5 * b2)
            y = r*rand * np.sin(right_angle) + 0.5 * b2  # Shifting the center to (0.5 * b1, 0.5 * b2)
            z = right_child[0]*b3/(M+N+2)
            right_child_id = my_tree.add_node([x,y,z])

            vessel_r = 16e-6 - ((left_child[0] / (M+1)) * 11e-6)

            my_tree.add_segment(tree_ids[i], left_child_id,radius=vessel_r)
            my_tree.add_segment(tree_ids[i], right_child_id,radius=vessel_r)

            prev_gen.extend([left_child, right_child])
            prev_ids.extend([left_child_id, right_child_id])

        tree_points = prev_gen
        tree_ids = prev_ids

    # Merge points for the next N generations
    for _ in range(N):
        next_gen = []
        next_id = []
        while len(tree_points) > 1:
            point1 = tree_points.pop()
            id1 = tree_ids.pop()

            point2 = tree_points.pop()
            id2 = tree_ids.pop()

            # Merge two points into one
            merged_point = [point1[0] + 1, (point1[1] + point2[1]) / 2]
            next_gen.append(merged_point)

            rand = 0.5

            x = (my_tree.node_dict[id1].x_coord()*rand+my_tree.node_dict[id2].x_coord()*(1-rand))
            y = (my_tree.node_dict[id1].y_coord()*rand+my_tree.node_dict[id2].y_coord()*(1-rand))
            z = merged_point[0]*b3/(M+N+2)
            merged_id = my_tree.add_node([x,y,z])
            next_id.append(merged_id)

            vessel_r = 4e-6 + ((point1[0]-M-1) / N) * 12e-6

            my_tree.add_segment(id1, merged_id,radius=vessel_r)
            my_tree.add_segment(id2, merged_id,radius=vessel_r)

        # If there's an odd number of points, leave the last point unmerged
        if tree_points:
            next_gen.append(tree_points[0])
            next_id.append(tree_ids[0])

        tree_points = next_gen
        tree_ids = next_id

    for id in tree_ids:
        loc = my_tree.node_dict[id].location()
        new_id = my_tree.add_outlet([loc[0],loc[1],b3])
        my_tree.add_segment(id,new_id,radius=16e-6)

    # for key in my_tree.segment_dict.keys():
    #     my_tree.specify_radius(key, 10e-6)

    return tree_points

def generate_bifurcating_tree_rand(M, N, b1,b2,b3):
    tree_points = []
    tree_ids = []

    # Initialize the first point
    base_id = my_tree.add_inlet([b1/2,b2/2,0])
    # tree_points.append([0, 0.5])
    

    id = my_tree.add_node([b1/2,b2/2,1*b3/(M+N+2)])
    tree_points.append([1, 0.5])
    tree_ids.append(id)

    my_tree.add_segment(base_id,id, radius=16e-6)

    r = 0.4*b1

    for gen in range(0, M):
        prev_gen = []
        prev_ids = []
        for i in range(len(tree_points)):
            x, y = tree_points[i]

            # Bifurcate the point
            left_child = [x + 1, y + 0.25 / (2 ** gen)]
            right_child = [x + 1, y - 0.25 / (2 ** gen)]

            left_angle = (2 * np.pi * left_child[1])
            right_angle = (2 * np.pi * right_child[1])

            rand = np.random.uniform(0.4,1.2)

            x = r*rand * np.cos(left_angle) + 0.5 * b1  # Shifting the center to (0.5 * b1, 0.5 * b2)
            y = r*rand * np.sin(left_angle) + 0.5 * b2  # Shifting the center to (0.5 * b1, 0.5 * b2)
            z = left_child[0]*b3/(M+N+2)
            left_child_id = my_tree.add_node([x,y,z])

            rand = np.random.uniform(0.4,1.2)

            x = r*rand * np.cos(right_angle) + 0.5 * b1  # Shifting the center to (0.5 * b1, 0.5 * b2)
            y = r*rand * np.sin(right_angle) + 0.5 * b2  # Shifting the center to (0.5 * b1, 0.5 * b2)
            z = right_child[0]*b3/(M+N+2)
            right_child_id = my_tree.add_node([x,y,z])

            vessel_r = 16e-6 - ((left_child[0] / (M+1)) * 11e-6)

            my_tree.add_segment(tree_ids[i], left_child_id,radius=vessel_r)
            my_tree.add_segment(tree_ids[i], right_child_id,radius=vessel_r)

            prev_gen.extend([left_child, right_child])
            prev_ids.extend([left_child_id, right_child_id])

        tree_points = prev_gen
        tree_ids = prev_ids

    # Merge points for the next N generations
    for _ in range(N):
        next_gen = []
        next_id = []
        while len(tree_points) > 1:
            rand_int_1 = np.random.randint(0,len(tree_points))
            point1 = tree_points.pop(rand_int_1)
            id1 = tree_ids.pop(rand_int_1)

            rand_int_2 = np.random.randint(0,len(tree_points))
            point2 = tree_points.pop(rand_int_2)
            id2 = tree_ids.pop(rand_int_2)

            # Merge two points into one
            merged_point = [point1[0] + 1, (point1[1] + point2[1]) / 2]
            next_gen.append(merged_point)

            rand = np.random.uniform()

            x = (my_tree.node_dict[id1].x_coord()*rand+my_tree.node_dict[id2].x_coord()*(1-rand))
            y = (my_tree.node_dict[id1].y_coord()*rand+my_tree.node_dict[id2].y_coord()*(1-rand))
            z = merged_point[0]*b3/(M+N+2)
            merged_id = my_tree.add_node([x,y,z])
            next_id.append(merged_id)

            vessel_r = 4e-6 + ((point1[0]-M-1) / N) * 12e-6
            

            my_tree.add_segment(id1, merged_id,radius=vessel_r)
            my_tree.add_segment(id2, merged_id,radius=vessel_r)

        # If there's an odd number of points, leave the last point unmerged
        if tree_points:
            next_gen.append(tree_points[0])
            next_id.append(tree_ids[0])

        tree_points = next_gen
        tree_ids = next_id

    for id in tree_ids:
        loc = my_tree.node_dict[id].location()
        new_id = my_tree.add_outlet([loc[0],loc[1],b3])
        my_tree.add_segment(id,new_id,radius=16e-6)

    # for key in my_tree.segment_dict.keys():
    #     my_tree.specify_radius(key, 10e-6)

    return tree_points

def add_complexity(alpha=0.1):
    num_segments = my_tree.count_segments()
    num_candidates = alpha*num_segments
    num_candidates = np.floor(num_candidates).astype(int) // 2 * 2
    candidate_pos = np.arange(1,num_segments-2,1)
    np.random.shuffle(candidate_pos)
    candidates = candidate_pos[:num_candidates]

    config.logger.log(candidates)

    for i in range(0, len(candidates) - 1, 2):
        seg_1 = candidates[i]
        seg_2 = candidates[i+1]
        
        mid_1 = my_tree.get_midpoint(seg_1)
        node_1 = my_tree.break_segment(seg_1,mid_1)

        mid_2 = my_tree.get_midpoint(seg_2)
        node_2 = my_tree.break_segment(seg_2,mid_2)

        radius_1 = my_tree.segment_dict[seg_1].radius
        radius_2 = my_tree.segment_dict[seg_2].radius

        mid_r = (radius_1+radius_2)/2

        my_tree.add_segment(node_1,node_2,radius=mid_r)



# Define the bounding box dimensions
b1 = 5e-4
b2 = 5e-4
b3 = 5e-4

# Generate points and segments
# generate_bifurcating_tree(5, 4, b1, b2, b3)
# add_complexity(0.15)
# my_tree.populate_junctions()

N0 = my_tree.add_inlet([25e-5,25e-5,0])
N1 = my_tree.add_node([25e-5,25e-5,15e-5])
N2 = my_tree.add_node([25e-5,15e-5,25e-5])
N3 = my_tree.add_node([25e-5,35e-5,25e-5])
N4 = my_tree.add_node([25e-5,25e-5,35e-5])
N5 = my_tree.add_outlet([25e-5,25e-5,50e-5])

S0 = my_tree.add_segment(N0,N1,radius=10e-6)
S1 = my_tree.add_segment(N1,N2,radius=10e-6)
S2 = my_tree.add_segment(N2,N4,radius=10e-6)
S3 = my_tree.add_segment(N1,N3,radius=10e-6)
S4 = my_tree.add_segment(N3,N4,radius=10e-6)
S5 = my_tree.add_segment(N4,N5,radius=10e-6)

my_tree.populate_junctions()
my_tree.visualize_geometry()

my_tree.save_from_config(config)

