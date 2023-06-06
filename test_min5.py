from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import FenicsHandler1D, MatrixHandler1D, MatrixSolver1D, FenicsHandler3D, MatrixHandler3D, MatrixSolver3D, Iterator1D3D
import json

config = Config.load_config("./config/config.json")

my_tree = Tree()
my_tree.add_inlet([7e-5,7e-5,0])
my_tree.add_node([7e-5,7e-5,5e-5])
my_tree.add_outlet([7e-5,2e-5,1e-4])
my_tree.add_outlet([2e-5,7e-5,1e-4])

my_tree.add_segment(0,1)
my_tree.add_segment(1,2)
my_tree.add_segment(1,3)

my_tree.add_junction(1,0,1,2)

my_tree.specify_radius(0,10e-6)
my_tree.specify_radius(1,10e-6)
my_tree.specify_radius(2,10e-6)

mesh_cells = 12
tissue_handler = TissueHandler()
tissue_handler.add_tissue([0,1e-4],[0,1e-4],[0,1e-4],[mesh_cells,mesh_cells,mesh_cells])

my_tree.push_nodes(tissue_handler.tissue_dict[0])

fenics_handler = FenicsHandler1D.load_config(config.return_filepath("fenics"))
fenics_handler.num_cells = 1

mat_handler = MatrixHandler1D(my_tree,"Haemodynamic",fenics_handler)

mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(A,b,P)
x = solver.solve()
x.view()

mat_handler.feedback_solution(x)

mat_handler.set_matrix_type("Haematocrit")
mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(A,b,P)
x = solver.solve()
x.view()

mat_handler.feedback_solution(x)
# fenics_handler_3D = FenicsHandler3D(-1, 5e-11, 1e-18, 1.2, 1e-12, 25)
# fenics_handler_3D.save_config(config.return_filepath("fenics3D"))
fenics_handler_3D = FenicsHandler3D.load_config(config.return_filepath("fenics3D"))

mat_handler_3D = MatrixHandler3D(my_tree, tissue_handler, "Haemodynamic", fenics_handler_3D)

mat_handler_3D.call_fenics_for_tissue(mat_handler)

A = mat_handler_3D.build_matrix()
# A.view()
b = mat_handler_3D.build_forcing_vector()
# b.view()
x = mat_handler_3D.build_solution_vector()

solver_3D = MatrixSolver3D(mat_handler_3D = mat_handler_3D)
x = solver_3D.solve()

mat_handler_3D.feedback_solution(x)
mat_handler_3D.save_solution()

""" print(mat_handler_3D.function_spaces[0]["ux"].x.array)

iterator = Iterator1D3D(fenics_handler, mat_handler, fenics_handler_3D, mat_handler_3D)
iterator.iterative_solve(relaxtion_rate=0.4)

mat_handler_3D.save_solution()

mat_handler.set_matrix_type("Oxygen")
mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(mat_handler=mat_handler)
x = solver.picard_solve()
#x = solver.picard_lagrange(True)

mat_handler.feedback_solution(x)

mat_handler.oxygen_summary()
mat_handler.visualize_all() """