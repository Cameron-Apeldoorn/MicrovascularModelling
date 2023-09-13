from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config, Logger
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import numpy as np
import getfem as gf
import sys
import os
import math
import pyvista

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

# N0 = my_tree.add_inlet([0e-5,0e-5,0e-4])
# N1 = my_tree.add_node([25e-5,25e-5,2.5e-4])
# N2 = my_tree.add_outlet([50e-5,50e-5,5e-4])
# S0 = my_tree.add_segment(N0,N1)
# S1 = my_tree.add_segment(N1,N2)

# my_tree.specify_radius(S0, 10e-6)
# my_tree.specify_radius(S1, 10e-6)


# my_tree.save_from_config(config)

my_tree = Tree().load_from_config(config)
config.logger.log(my_tree)
