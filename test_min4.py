from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import FenicsHandler1D, MatrixHandler1D, MatrixSolver1D, FenicsHandler3D, MatrixHandler3D, MatrixSolver3D
import json

config = Config.load_config("./config/config.json")

my_tree = Tree()
my_tree.add_inlet([0,0,0])
my_tree.add_node([0.0005,0,0])
my_tree.add_node([0.0005,0.0005,0])
my_tree.add_outlet([0.0005,0,0.0005])
my_tree.add_outlet([0.0005,0.0004,0.00025])
my_tree.add_outlet([0,0.0005,0])

my_tree.add_segment(0,1)
my_tree.add_segment(1,2)
my_tree.add_segment(1,3)
my_tree.add_segment(2,4)
my_tree.add_segment(2,5)


my_tree.add_junction(1,0,1,2)
my_tree.add_junction(2,1,3,4)

#my_tree.break_segment(3, [0.5*10**-4,0.5*10**-4,0.5*10**-4])

#my_tree.visualize_geometry()

# print(my_tree.node_dict[2])
# print(my_tree.segment_dict[1])
# print(my_tree.junction_dict[0])

my_tree.grow_older(verbose=True)

# length2 = my_tree.length(2, True)
# vol, len, area = my_tree.volume(0, True)
# print(my_tree.segment_dict[next(reversed(my_tree.segment_dict.keys()))])
# print(my_tree.node_dict[4])

# print(my_tree)

node_path = config.return_filepath("node")
segment_path = config.return_filepath("segment")
junction_path = config.return_filepath("junction")

#my_tree.save_file(node_path, segment_path, junction_path)

tree_2 = Tree.load_file(node_path, segment_path, junction_path, 1)
print(my_tree)
print(tree_2)


fenics_handler = FenicsHandler1D.load_config(config.return_filepath("fenics"))

print(fenics_handler)
fenics_handler.num_cells = 1

my_tree.specify_radius(0,6*10**-6)
my_tree.specify_radius(2,5*10**-6)


mat_handler = MatrixHandler1D(tree_2,"Haemodynamic",fenics_handler)

mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(A,b,P)
x = solver.solve()
x.view()

mat_handler.feedback_solution(x)

#print(type(mat_handler.function_spaces[0]["px"].x.array))

mat_handler.set_matrix_type("Haematocrit")
mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(A,b,P)
x = solver.solve()
x.view()

mat_handler.feedback_solution(x)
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
mat_handler.visualize_all()

# tissue_handler = TissueHandler()
# tissue_handler.add_tissue([0,1e-3],[0,1e-3],[0,1e-3],[10,10,10])

# # fenics_handler_3D = FenicsHandler3D(-1, 5e-11, 1e-18, 1.2, 1e-12, 25)
# # fenics_handler_3D.save_config(config.return_filepath("fenics3D"))
# fenics_handler_3D = FenicsHandler3D.load_config(config.return_filepath("fenics3D"))

# mat_handler_3D = MatrixHandler3D(tree_2, tissue_handler, "Haemodynamic", fenics_handler_3D)

# mat_handler_3D.call_fenics_for_tissue(mat_handler)

# solver_3D = MatrixSolver3D(mat_handler_3D = mat_handler_3D)
# x = solver_3D.solve()

# mat_handler_3D.feedback_solution(x)
# mat_handler_3D.save_solution()



'''
fenics_handler.num_cells = 14

print(fenics_handler)



mat_handler = MatrixHandler1D(tree_2,"Haemodynamic",fenics_handler)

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
mat_handler.set_matrix_type("Oxygen")
mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(mat_handler=mat_handler)
x = solver.picard_solve()
x.view()

mat_handler.feedback_solution(x)
# mat_handler.visualize_pressure()
# mat_handler.visualize_oxygen()
# mat_handler.visualize_velocity()
# mat_handler.visualize_haematocrit()

mat_handler.visualize_all()

'''