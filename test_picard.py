from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import numpy as np
import getfem as gf
import sys
import os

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
N0 = my_tree.add_inlet([2.5e-4,2.5e-4,0e-4])
N1 = my_tree.add_node([2.5e-4,2.5e-4,2.5e-4])
N2 = my_tree.add_outlet([2.5e-4,5e-5,2.5e-4])
S0 = my_tree.add_segment(N0,N1)
S1 = my_tree.add_segment(N1,N2)

my_tree.specify_radius(S0, 10e-6)
my_tree.specify_radius(S1, 10e-6)

N3 = my_tree.add_outlet([5e-4,2.5e-4,2.5e-4])
S2 = my_tree.add_segment(N1,N3)
my_tree.specify_radius(S2, 10e-6)
J0 = my_tree.add_junction(N2,S0,S1,S2)

mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"]
tissue_handler = TissueHandler()
tissue_handler.add_tissue([0,5e-4],[0,5e-4],[0,5e-4],[mesh_cells,mesh_cells,mesh_cells])


# my_tree.push_nodes(tissue_handler.tissue_dict[0])

getfem_handler_1D = GetFEMHandler1D.load_config(config)
getfem_handler_3D = GetFEMHandler3D.load_config(config)

# run solver handlers

mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,mesh_path,new_mesh)
mat_handler.set_save_details(output_path, config_file)

# mat_handler.load_from_json(True,True,False)
# print(mat_handler.solution_haemodynamic)
# print("hx" in mat_handler.solution_haematocrit.keys())
solver = MatrixSolver(mat_handler)
solver.iterative_solve_fluid(tolerance=1e-6, alpha=0.65, beta=1)
norms, convergence_rates = solver.iterative_solve_oxygen(max_iterations=100,alpha=0.65)

mat_handler.save_to_vtk()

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
# plt.show()

