from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler1D, MatrixSolver1D, MatrixHandler3D, MatrixSolver3D, Iterator1D3D
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import gmsh
from mpi4py import MPI
import json
import time
import numpy as np
from petsc4py import PETSc
import getfem as gf
import sys

if len(sys.argv) < 2:
    print("Usage: python config_runner_test.py <config_file_name>")
    sys.exit(1)

config_file = sys.argv[1]

config_string = "./config/"+ config_file +".json"
config = Config.load_config(config_string)

# CONFIG PARSER #
cylinder_test, new_mesh, mesh_path, output_path, test_name = config.parse_run()

my_tree = Tree()
N0 = my_tree.add_inlet([5e-5,5e-5,0])
N1 = my_tree.add_node([5e-5,5e-5,5e-5])
N2 = my_tree.add_outlet([5e-5,5e-5,1e-4])
S0 = my_tree.add_segment(N0,N1)
S1 = my_tree.add_segment(N1,N2)
my_tree.specify_radius(S0, 10e-6)
my_tree.specify_radius(S1, 10e-6)

mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"]
tissue_handler = TissueHandler()
tissue_handler.add_tissue([0,1e-4],[0,1e-4],[0,1e-4],[mesh_cells,mesh_cells,mesh_cells])

my_tree.push_nodes(tissue_handler.tissue_dict[0])

getfem_handler_1D = GetFEMHandler1D.load_config(config)


### BUILD MONOLITHIC ###

start_time_1D = time.time()
Av, bv, pvfem, uvfem_dict, mesh1D, x = getfem_handler_1D.build_monolithic_vessel(my_tree,output='Spmat')
end_time_1D = time.time()

getfem_handler_3D = GetFEMHandler3D.load_config(config)

start_time_mesh = time.time()
# getfem_handler_3D.make_cylinder(num_cells)
end_time_mesh = time.time()

start_time_3D = time.time()
At, bt, mimt, ptfem, utfem, mesh3D = getfem_handler_3D.build_monolithic_tissue(my_tree,tissue_handler.current_tissue(),new_mesh,mesh_path,"ROBIN",None,cylinder_test)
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
ut_data, pt_data, uv_data, pv_data = getfem_handler_3D.solve(FinalMat,FinalVec,ptfem,utfem,pvfem,uvfem_dict,output_path,test_name)
end_time_solve = time.time()


print("#################### TIME SUMMARY BEGINS ####################")
print(f"Time to create 1D matricies: {end_time_1D-start_time_1D} seconds")
print(f"Time to create cylinder meshes: {end_time_mesh-start_time_mesh} seconds")
print(f"Time to create 3D matricies: {end_time_3D-start_time_3D} seconds")
print(f"Time to create interpolation matricies: {end_time_interpolation-start_time_interpolation} seconds")
print(f"Time to solve matricies: {end_time_solve-start_time_solve} seconds")
print("################### TIME SUMMARY FINISHES ###################")

print("RUN COMPLETE")

for keys in uv_data:
    array_as_list = uv_data[keys].tolist()
    uv_data.update({keys:array_as_list})

# Specify the file path to save the JSON data
file_path = "uv_data.json"

# Save the dictionary as JSON
with open(file_path, "w") as json_file:
    json.dump(uv_data, json_file)

# Specify the file path to load the JSON data
file_path = "uv_data.json"

# Load the dictionary from JSON
with open(file_path, "r") as json_file:
    uv_data = json.load(json_file)

# Process the dictionary from JSON format
uv_data = {int(key): np.array(value) for key, value in uv_data.items()}
    
Ah, bh, hvfem_dict, xh = getfem_handler_1D.build_monolithic_haematocrit(my_tree,mesh1D,uv_data,output='Spmat',noisy=False)

xh = gf.linsolve_mumps(Ah,bh)
print("xh is:")
print(xh)

model=gf.Model('real') # real or complex space.

offset = 0
hv_data = {}
for keys in hvfem_dict:
    hvfem = hvfem_dict[keys]
    string = f"hv{keys}"
    hvdofs = hvfem.nbdof()
    model.add_fem_variable(string, hvfem)
    model.set_variable(string,xh[offset:offset+hvdofs])
    offset += hvdofs

    hv_data.update({int(keys):model.variable(string)})

Ao, bo, ovfem, xo = getfem_handler_1D.build_monolithic_oxygen(my_tree,mesh1D,uv_data,hv_data,output="Spmat",noisy=False)

Ato, bto, mimt, otfem = getfem_handler_3D.build_monolithic_oxygen_tissue(mesh3D,ut_data,None,cylinder_test)

Mbar, Mlin = getfem_handler_3D._build_auxillary_matricies(mesh1D, ovfem, otfem, my_tree, tissue_handler.current_tissue())
Bvvo, Bvto, Btvo, Btto = getfem_handler_3D._build_exchange_matricies(mimv, ovfem, Mbar, Mlin, mesh1D, my_tree)

FinalMato = getfem_handler_3D._build_final_oxygen_MAT(Ato, Ao, Bvvo, Bvto, Btvo, Btto)
FinalVeco = getfem_handler_3D._build_final_oxygen_VEC(bto,bo)

ot_data, ov_data = getfem_handler_3D.oxygen_solve(FinalMato,FinalVeco,otfem,ovfem,output_path,test_name)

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


