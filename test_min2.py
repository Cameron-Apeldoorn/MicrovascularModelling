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

my_tree = Tree().load_from_config(config)

mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"]
tissue_handler = TissueHandler()
tissue_handler.add_tissue([0,5e-4],[0,5e-4],[0,5e-4],[mesh_cells,mesh_cells,mesh_cells])

# cell_size = 8e-5
# my_tree.apply_maximum_segment_length(cell_size)

# initialize getfem handlers
getfem_handler_1D = GetFEMHandler1D.load_config(config)
getfem_handler_3D = GetFEMHandler3D.load_config(config)

# getfem_handler_1D.num_cells = 2

# run solver handlers
mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,mesh_path,config.logger,new_mesh)
mat_handler.set_save_details(output_path, test_name)

# mat_handler.load_from_json(True,True,False)
# print(mat_handler.solution_haemodynamic)
# print("hx" in mat_handler.solution_haematocrit.keys())
solver = MatrixSolver(config.logger,mat_handler)
solver.iterative_solve_fluid(tolerance=1e-6, tolerance_h=1e-8, alpha=0.8, beta=0.6, max_iterations=500)
norms, convergence_rates = solver.iterative_solve_oxygen(tolerance=1e-8, max_iterations=10000,alpha=0.50,save=False)

mat_handler.save_to_vtk()
# mat_handler.visualize_haematocrit()
solver.iterative_solve_vegf(alpha=1)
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

mat_handler.save_to_json(True,True,True,True)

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


