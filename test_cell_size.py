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
# N0 = my_tree.add_inlet([2.5e-4,2.5e-4,0e-4])
# N1 = my_tree.add_node([2.5e-4,2.5e-4,2.5e-4])
# N2 = my_tree.add_outlet([2.5e-4,5e-4,2.5e-4])
# S0 = my_tree.add_segment(N0,N1)
# S1 = my_tree.add_segment(N1,N2)

# my_tree.specify_radius(S0, 10e-6)
# my_tree.specify_radius(S1, 10e-6)

# radius = 40e-5
# angles = np.linspace(0,90,10)
# angles = angles[1:-1]
# print(angles)

# # Convert angle from degrees to radians
# radians = []
# x = []
# y = []
# for angle in angles:
#     rad = math.radians(angle)
#     radians.append(rad)
#     x.append(radius * math.cos(rad))
#     y.append(radius * math.sin(rad))

# nodes = []
# segments = []

# nodes.append(my_tree.add_inlet([40e-5,0e-5,15e-5]))
# for i in range(len(x)):
#     nodes.append(my_tree.add_node([x[i],y[i],15e-5]))
#     segments.append(my_tree.add_segment(nodes[-2],nodes[-1]))
# nodes.append(my_tree.add_outlet([0e-5,40e-5,15e-5]))
# segments.append(my_tree.add_segment(nodes[-2],nodes[-1]))

# for segment in segments:
#     my_tree.specify_radius(segment, 10e-6)


# N0 = my_tree.add_inlet([15e-5,15e-5,0e-4])
# N1 = my_tree.add_node([15e-5,15e-5,2.5e-4])
# N2 = my_tree.add_outlet([15e-5,15e-5,5e-4])
# N3 = my_tree.add_outlet([0e-4,15e-5,2.5e-4])
# S0 = my_tree.add_segment(N0,N1)
# S1 = my_tree.add_segment(N1,N2)
# S2 = my_tree.add_segment(N1,N3)
# J0 = my_tree.add_junction(N2,S0,S1,S2)

# my_tree.specify_radius(S0, 10e-6)
# my_tree.specify_radius(S1, 10e-6)
# my_tree.specify_radius(S2, 10e-6)


N0 = my_tree.add_inlet([0e-5,0e-5,0e-4])
N1 = my_tree.add_node([25e-5,25e-5,2.5e-4])
N2 = my_tree.add_outlet([50e-5,50e-5,5e-4])
S0 = my_tree.add_segment(N0,N1)
S1 = my_tree.add_segment(N1,N2)

my_tree.specify_radius(S0, 10e-6)
my_tree.specify_radius(S1, 10e-6)


# N0 = my_tree.add_inlet([2.5e-4,2.5e-4,0e-4])
# N1 = my_tree.add_node([2.5e-4,2.5e-4,2.5e-4])
# N2 = my_tree.add_outlet([2.5e-4,5e-4,2.5e-4])
# N3 = my_tree.add_node([2.5e-4,2.5e-4,1.25e-4])
# N4 = my_tree.add_node([2.5e-4,3.75e-4,2.5e-4])
# S0 = my_tree.add_segment(N0,N3)
# S1 = my_tree.add_segment(N1,N4)
# S2 = my_tree.add_segment(N3,N1)
# S3 = my_tree.add_segment(N4,N2)

# my_tree.specify_radius(S0, 10e-6)
# my_tree.specify_radius(S1, 10e-6)
# my_tree.specify_radius(S2, 10e-6)
# my_tree.specify_radius(S3, 10e-6)

# N3 = my_tree.add_outlet([5e-4,2.5e-4,2.5e-4])
# S2 = my_tree.add_segment(N1,N3)
# my_tree.specify_radius(S2, 10e-6)
# J0 = my_tree.add_junction(N2,S0,S1,S2)

mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"]
tissue_handler = TissueHandler()
tissue_handler.add_tissue([0,5e-4],[0,5e-4],[0,5e-4],[mesh_cells,mesh_cells,mesh_cells])

cell_size = 5e-5
#my_tree.apply_maximum_segment_length(cell_size)

# initialize getfem handlers
getfem_handler_1D = GetFEMHandler1D.load_config(config)
getfem_handler_3D = GetFEMHandler3D.load_config(config)

# run solver handlers
mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,mesh_path,config.logger,new_mesh)
mat_handler.set_save_details(output_path, test_name)

# mat_handler.load_from_json(True,True,False)
# print(mat_handler.solution_haemodynamic)
# print("hx" in mat_handler.solution_haematocrit.keys())
solver = MatrixSolver(config.logger,mat_handler)
solver.iterative_solve_fluid(tolerance=1e-6, alpha=0.65, beta=0.65)
norms, convergence_rates = solver.iterative_solve_oxygen(max_iterations=100,alpha=0.65,save=False)

mat_handler.save_to_vtk()
# mat_handler.visualize_haematocrit()
solver.solve_vegf()
mat_handler.save_to_vtk(vegf=True)

values_np = np.array(norms)

# Get the current working directory
current_dir = os.getcwd()
# Define the relative file path and name for saving
relative_save_path = "outputs/"+config_file  # Change this to your desired relative path
# Create the full file path by joining the current directory and relative path
full_save_path = os.path.join(current_dir, relative_save_path)
file_name = 'norms_'+test_name+'.png'
save_path = os.path.join(full_save_path, file_name)
# Create a new figure
plt.figure()

# Step 4: Plot the values on a log scale
plt.plot(values_np[1:], 'o-', label='Data')
plt.yscale('log')  # Setting the y-axis to log scale
plt.xlabel('iteration')
plt.ylabel('Norm Differences (log scale)')
plt.title('Norm Differences on Log Scale')
plt.legend()
plt.grid(True)


plt.savefig(save_path)
# plt.show()

# Create a new figure
plt.clf()

file_name = 'rates_'+test_name+'.png'
save_path = os.path.join(full_save_path, file_name)

plt.figure()

# Step 3: Convert the list to a NumPy array
values_np = np.array(convergence_rates)

# Step 4: Plot the values on a log scale
plt.plot(values_np[1:], 'o-', label='Data')
plt.ylim(0,1)
plt.xlabel('iteration')
plt.ylabel('Covergence Rates')
plt.title('Covergence Rates')
plt.legend()
plt.grid(True)

plt.savefig(save_path)
plt.clf()
# plt.show()

matrix = mat_handler.active_array().full()
plt.figure(figsize=(8, 6))
plt.imshow(matrix, cmap='viridis', interpolation='nearest')
plt.colorbar()  # Add a colorbar to the side
plt.title('Matrix Visualization')
plt.xlabel('Columns')
plt.ylabel('Rows')
plt.savefig(save_path)
plt.clf()

