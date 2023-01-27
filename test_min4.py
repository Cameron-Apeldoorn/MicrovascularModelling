from classes.GeometryClasses import Node, Segment, Junction, Tree
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import FenicsHandler1D
import json

config = Config.load_config("./config/config.json")

my_tree = Tree()
my_tree.add_inlet([0,0,0])
my_tree.add_node([0,1,0])
my_tree.add_outlet([0,1,1])
my_tree.add_outlet([1,1,0])

my_tree.add_segment(0,1)
my_tree.add_segment(1,2)
my_tree.add_segment(1,3)

my_tree.add_junction(1,0,1,2)

# print(my_tree.node_dict[2])
# print(my_tree.segment_dict[1])
# print(my_tree.junction_dict[0])

my_tree.grow_older(verbose=True)

# length2 = my_tree.length(2, True)
# vol, len, area = my_tree.volume(0, True)

my_tree.break_segment(2,[1,1,1])
# print(my_tree.segment_dict[next(reversed(my_tree.segment_dict.keys()))])
# print(my_tree.node_dict[4])

# print(my_tree)

node_path = config.return_filepath("node")
segment_path = config.return_filepath("segment")
junction_path = config.return_filepath("junction")

my_tree.save_file(node_path, segment_path, junction_path)

tree_2 = Tree.load_file(node_path, segment_path, junction_path, 1)
print(my_tree)
print(tree_2)

print(tree_2.node_dict[4])
tree_2.add_node([0,0.5,0.5])
print(tree_2.node_dict[next(reversed(tree_2.node_dict.keys()))])

fenics_handler = FenicsHandler1D(100, 0, 0.45, 1)
fenics_handler.save_config(config.return_filepath("fenics"))