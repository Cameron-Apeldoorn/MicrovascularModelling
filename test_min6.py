from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import FenicsHandler1D, MatrixHandler1D, MatrixSolver1D, FenicsHandler3D, MatrixHandler3D, MatrixSolver3D, Iterator1D3D
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import gmsh
from mpi4py import MPI
import json
import time
import numpy as np
from petsc4py import PETSc
import getfem as gf

config = Config.load_config("./config/config.json")

# my_tree = Tree()
# N0 = my_tree.add_inlet([2e-5,0,5e-5])
# N1 = my_tree.add_inlet([8e-5,0,5e-5])
# N2 = my_tree.add_node([5e-5,2e-5,5e-5])
# N3 = my_tree.add_node([5e-5,8e-5,5e-5])
# N4 = my_tree.add_outlet([2e-5,10e-5,5e-5])
# N5 = my_tree.add_outlet([8e-5,10e-5,5e-5])

# S0 = my_tree.add_segment(N0,N2)
# S1 = my_tree.add_segment(N1,N2)
# S2 = my_tree.add_segment(N2,N3)
# S3 = my_tree.add_segment(N3,N4)
# S4 = my_tree.add_segment(N3,N5)

# J0 = my_tree.add_junction(N2,S0,S1,S2)
# J1 = my_tree.add_junction(N3,S2,S3,S4)

# my_tree.specify_radius(S0,10e-6)
# my_tree.specify_radius(S1,10e-6)
# my_tree.specify_radius(S2,10e-6)
# my_tree.specify_radius(S3,10e-6)
# my_tree.specify_radius(S4,10e-6)

# my_tree.visualize_geometry()


# my_tree = Tree()
# my_tree.add_inlet([5e-5,2e-5,0])
# my_tree.add_node([5e-5,2e-5,5e-5])
# my_tree.add_outlet([0e-5,5e-5,1e-4])
# my_tree.add_outlet([1e-4,5e-5,1e-4])

# my_tree.add_segment(0,1)
# my_tree.add_segment(1,2)
# my_tree.add_segment(1,3)

# my_tree.add_junction(1,0,1,2)

# my_tree.specify_radius(0,10e-6)
# my_tree.specify_radius(1,10e-6)
# my_tree.specify_radius(2,10e-6)


# my_tree = Tree()
# my_tree.add_inlet([7e-5,7e-5,0])
# my_tree.add_node([7e-5,7e-5,5e-5])
# my_tree.add_outlet([7e-5,7e-5,1e-4])

# my_tree.add_segment(0,1)
# my_tree.add_segment(1,2)

# my_tree.specify_radius(0,10e-6)
# my_tree.specify_radius(1,10e-6)

# my_tree = Tree()
# my_tree.add_inlet([1e-5,1e-5,5e-5])
# my_tree.add_node([1e-5,6e-5,5e-5])
# my_tree.add_node([5e-5,9e-5,5e-5])
# my_tree.add_node([9e-5,6e-5,5e-5])
# my_tree.add_outlet([9e-5,1e-5,5e-5])

# my_tree.add_segment(0,1)
# my_tree.add_segment(1,2)
# my_tree.add_segment(2,3)
# my_tree.add_segment(3,4)

# my_tree.specify_radius(0,10e-6)
# my_tree.specify_radius(1,10e-6)
# my_tree.specify_radius(2,10e-6)
# my_tree.specify_radius(3,10e-6)


# my_tree = Tree()
# min = 0
# max = 1e-4
# xyz = np.random.uniform(min, max, 3)
# p0 = my_tree.add_inlet(xyz)
# xyz = np.random.uniform(min, max, 3)
# p1 = my_tree.add_node(xyz)
# xyz = np.random.uniform(min, max, 3)
# p2 = my_tree.add_node(xyz)
# xyz = np.random.uniform(min, max, 3)
# p3 = my_tree.add_node(xyz)
# xyz = np.random.uniform(min, max, 3)
# p4 = my_tree.add_outlet(xyz)
# xyz = np.random.uniform(min, max, 3)
# p5 = my_tree.add_outlet(xyz)
# xyz = np.random.uniform(min, max, 3)
# p6 = my_tree.add_outlet(xyz)
# xyz = np.random.uniform(min, max, 3)
# p7 = my_tree.add_inlet(xyz)

# my_tree.add_segment(p0,p1)
# my_tree.add_segment(p1,p2)
# my_tree.add_segment(p1,p3)
# my_tree.add_segment(p3,p5)
# my_tree.add_segment(p3,p6)
# my_tree.add_segment(p2,p4)
# my_tree.add_segment(p7,p2)

# my_tree.add_junction(p1,0,1,2)
# my_tree.add_junction(p2,1,5,6)
# my_tree.add_junction(p3,2,3,4)

# my_tree.specify_radius(0,10e-6)
# my_tree.specify_radius(1,10e-6)
# my_tree.specify_radius(2,10e-6)
# my_tree.specify_radius(3,10e-6)
# my_tree.specify_radius(4,10e-6)
# my_tree.specify_radius(5,10e-6)
# my_tree.specify_radius(6,10e-6)

my_tree = Tree()

N0 = my_tree.add_inlet([5e-5,5e-5,0])
N1 = my_tree.add_node([5e-5,5e-5,5e-5])
N2 = my_tree.add_outlet([5e-5,5e-5,1e-4])

S0 = my_tree.add_segment(N0,N1)
S1 = my_tree.add_segment(N1,N2)

my_tree.specify_radius(S0, 10e-6)
my_tree.specify_radius(S1, 10e-6)
# my_tree.visualize_geometry()

mesh_cells = 25
tissue_handler = TissueHandler()
tissue_handler.add_tissue([0,1e-4],[0,1e-4],[0,1e-4],[mesh_cells,mesh_cells,mesh_cells])

my_tree.push_nodes(tissue_handler.tissue_dict[0])

getfem_handler_1D = GetFEMHandler1D.load_config(config.return_filepath("fenics"))
getfem_handler_1D.num_cells = 25

fenics_handler = FenicsHandler1D.load_config(config.return_filepath("fenics"))
fenics_handler.num_cells = 1

### BUILD MONOLITHIC ###

start_time_1D = time.time()
Av, bv, pvfem, uvfem_dict, mesh1D, x = getfem_handler_1D.build_monolithic_vessel(my_tree,output='Spmat')
end_time_1D = time.time()

getfem_handler_3D = GetFEMHandler3D.load_config(config.return_filepath("fenics3D"))

num_cells = 250

start_time_mesh = time.time()
# getfem_handler_3D.make_cylinder(num_cells)
end_time_mesh = time.time()

start_time_3D = time.time()
At, bt, mimt, ptfem, utfem, mesh3D = getfem_handler_3D.build_monolithic_tissue(my_tree,tissue_handler.current_tissue(),mesh='structured2.msh', boundary="ROBIN",cylinder_test=True)
end_time_3D = time.time()

#extract info from 1d handler
mimv = getfem_handler_1D.mim
pvfem = getfem_handler_1D.p_element

start_time_interpolation = time.time()
Mbar, Mlin = getfem_handler_3D._build_auxillary_matricies(mesh1D, pvfem, ptfem, my_tree,tissue_handler.current_tissue())
Bvv, Bvt, Btv, Btt = getfem_handler_3D._build_exchange_matricies(mimv, pvfem, Mbar, Mlin, mesh1D, my_tree)
end_time_interpolation = time.time()

FinalMat = getfem_handler_3D._build_final_MAT(At, Av, Bvv, Bvt, Btv, Btt)
FinalVec = getfem_handler_3D._build_final_VEC(bt,bv,Bvv,Btv)

start_time_solve = time.time()
ut_data, pt_data, uv_data, pv_data = getfem_handler_3D.solve(FinalMat, FinalVec, ptfem, utfem, pvfem, uvfem_dict, "out_stokes_3d/cylinder","_halfOncotic")
end_time_solve = time.time()

print("#################### TIME SUMMARY BEGINS ####################")
print(f"Time to create 1D matricies: {end_time_1D-start_time_1D} seconds")
print(f"Time to create cylinder meshes: {end_time_mesh-start_time_mesh} seconds")
print(f"Time to create 3D matricies: {end_time_3D-start_time_3D} seconds")
print(f"Time to create interpolation matricies: {end_time_interpolation-start_time_interpolation} seconds")
print(f"Time to solve matricies: {end_time_solve-start_time_solve} seconds")
print("################### TIME SUMMARY FINISHES ###################")


""" Ah, bh, hvfem_dict, xh = getfem_handler_1D.build_monolithic_haematocrit(my_tree,mesh1D,uv_data,output='Spmat',noisy=False)

xh = gf.linsolve_mumps(Ah,bh)
print(xh) """

# x2 = PETSc.Vec()
# x2.create()
# x2.setSizes(x.getSize())
# x2.setFromOptions()
# x2.set(0)
# x2.setValue(0,0.0189526)
# x2.setValue(1,0.0189526)
# x2.setValue(2,0.0189526)
# x2.setValue(3,0.00947632)
# x2.setValue(4,0.00947632)
# x2.setValue(5,0.00947632)
# x2.setValue(6,0.00947632)
# x2.setValue(7,0.00947632)
# x2.setValue(8,0.00947632)
# x2.setValue(9,4266)
# x2.setValue(10,3953.78)
# x2.setValue(11,3733)
# x2.setValue(12,3733)
# x2.assemble()

# x2.view()
# solution_check = A.mult(x2,y)
# y.view()
# b.view()

# mat_handler = MatrixHandler1D(my_tree,"Haemodynamic",fenics_handler=fenics_handler,getfem_handler=getfem_handler)
# mat_handler.set_matrix_type("Haemodynamic")
# mat_handler.call_fenics_for_each_segment()
# A = mat_handler.build_matrix()
# b = mat_handler.build_forcing_vector()
# P = mat_handler.build_constraint_matrix()

# PtA = P.transposeMatMult(A)
# PtAP = PtA.matMult(P)
# A.view()

# solver = MatrixSolver1D(A,b,P)
# x = solver.solve_preconditioner()
# x.view()

# y = PETSc.Vec()
# y.create()
# y.setSizes(x.getSize())
# y.setFromOptions()
# y.set(0)
# y.assemble()

# solution_check = A.mult(x,y)
# y.view()
# b.view()

'''

################################# GETFEM #################################

mat_handler = MatrixHandler1D(my_tree,"Haemodynamic",fenics_handler=fenics_handler,getfem_handler=getfem_handler)
mat_handler.call_getfem_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(A,b,P)
#A.view()
x = solver.solve_preconditioner()

mat_handler.feedback_solution(x)'''
""" 
mat_handler.set_matrix_type("Haematocrit")
mat_handler.call_getfem_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(A,b,P)
x = solver.solve_preconditioner()

mat_handler.feedback_solution(x)

mat_handler.set_matrix_type("Oxygen")
mat_handler.call_getfem_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(mat_handler=mat_handler)
x = solver.picard_solve("GETFEM")
# x.view()

################################# FENCICSX #################################


mat_handler.set_matrix_type("Haemodynamic")
mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()

solver = MatrixSolver1D(A,b,P)
x = solver.solve_preconditioner()

mat_handler.feedback_solution(x)

mat_handler.set_matrix_type("Haematocrit")
mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()



solver = MatrixSolver1D(A,b,P)
x = solver.solve_preconditioner()

mat_handler.feedback_solution(x)

mat_handler.set_matrix_type("Oxygen")
mat_handler.call_fenics_for_each_segment()
A = mat_handler.build_matrix()
b = mat_handler.build_forcing_vector()
P = mat_handler.build_constraint_matrix()
# A.view()
# b.view()
solver = MatrixSolver1D(mat_handler=mat_handler)
x = solver.picard_solve()
# x.view()
 """




# mat_handler.feedback_solution(x)

# mat_handler.set_matrix_type("Haematocrit")
# mat_handler.call_fenics_for_each_segment()
# A = mat_handler.build_matrix()
# b = mat_handler.build_forcing_vector()
# P = mat_handler.build_constraint_matrix()

# solver = MatrixSolver1D(A,b,P)
# x = solver.solve()
# x.view()

# mat_handler.feedback_solution(x)



# tissue_handler = TissueHandler()
# tissue_handler.add_tissue([0,1e-4],[0,1e-4],[0,1e-4],[mesh_cells,mesh_cells,mesh_cells])


