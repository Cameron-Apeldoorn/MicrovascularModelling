import numpy as np
from haemodynamics.Bloodflow1D import pressure_velocity_1D_segment, haematocrit_1d_segment, pressure_velocity_1D_partial, haematocrit_1d_segment_partial
from oxygen.Oxygen1D import oxygen_1d_segment
from haemodynamics.BloodflowHelper import pries_viscosity
from geometry_helper.geometry import vessel_area
from matrix_helper.MatrixFunctions import construct_block_diagonal, make_junction, impose_junction, make_empty, prolongation_bifurcation, prolongation_bifurcation_h
from dolfinx import cpp as _cpp
from petsc4py import PETSc
from mpi4py import MPI
from dolfinx import fem
from dolfinx.fem import form
from dolfinx.io import XDMFFile

# Establish view true or false
view = False

# Estalish the Geometry (m)
node1 = np.array([0,0,0])
node2 = np.array([1*10**-4,0,0])
node3 = np.array([1*10**-4,0,0])
node4 = np.array([1*10**-4,1*10**-4,0])
node5 = np.array([1*10**-4,0,0])
node6 = np.array([1*10**-4,0,1*10**-4])

node_list = [[node1, node2],[node3, node4],[node5, node6]]
segment_list = [0,1,2]
segment_count = len(segment_list)

# Establish the Pressure Differential (Pascals)
inlet_pressure = 100
outlet_pressure = 0

# Establish the Radius (m)
radius = 4*10**-6
area = vessel_area(radius)

radius_list = [2*radius,2*radius,radius]
segments_in_bifurcation = [[0,None,1,2]]
# Establish the Haematocrit an the inlet (H%)
H_in = 0.45
# Estimate the viscosity of the system (H%, um)
viscosity_list = []
for radius in radius_list:
    viscosity_list.append(pries_viscosity(H_in, radius*10**6) * 10**-3)

viscosity = pries_viscosity(H_in, radius*10**6)
viscosity = viscosity * 10**-3 #convert to Pa
if view:
    print("Viscosity in Centipoise is: ", viscosity)


radius_list = [radius,radius,radius]
radius_list = radius_list * 10**6
segments_in_bifurcation = [[0,None,1,2]]

A_blocks = []
b_blocks = []
meshes = []
functions = []
functions_vectors = []
A_sizes_m = []
A_sizes_n = []
c_mats = []
c_vecs = []

i = 0
for segment in segment_list:
    if segment == 0:
        node1_type = 'inlet' 
        node2_type = 'junction'
    else:
        node1_type = 'junction' 
        node2_type = 'outlet'
    A_mat, b_vec, mesh, u, p, x = pressure_velocity_1D_partial(node_list[segment][0], node_list[segment][1], inlet_pressure, outlet_pressure, radius_list[segment], viscosity_list[segment], 1, node1_type, node2_type)
    A_blocks.append(A_mat)
    b_blocks.append(b_vec)
    meshes.append(mesh)
    functions.extend([u,p])
    functions_vectors.extend([x])
    i +=1


# node_1_junction_u = make_junction_velocity(1)
# node_2_junction_u = make_junction_velocity(2)
#node_1_junction_p = make_junction_pressure(1)
#node_2_junction_p = make_junction_pressure(2)

# junction_list = [node_1_junction_u,node_2_junction_u]
# for junction in junction_list:
#     print("########## JUNCTION INFORMATION ##########")
#     junction.view()


empty = make_empty(5,5)

nest_list = [[empty,empty,empty],[empty,empty,empty],[empty,empty,empty]]
i = 0
j = 0
for block in A_blocks:
    nest_list[i][j] = block
    #print("########## BLOCK INFORMATION ##########")
    #block.view()
    i+=1
    j+=1


Z = PETSc.Mat().create()
Z.setSizes([15,15])
Z.setFromOptions()
Z.setUp()
for it in range(i):
    for jt in range(j):
        #print(it,jt,nest_list[it][jt])
        for il in range(5):
            for jl in range(5):
                #print(il,jl,nest_list[it][jt].getValue(il,jl))
                Z.setValue(il+5*it, jl+5*jt, nest_list[it][jt].getValue(il,jl))

Z.assemble()
# print("########## MATRIX Z INFORMATION ##########")
# Z.view()

nest_list[0][0] = impose_junction(nest_list[0][0], make_junction(1,1), area)
nest_list[0][1] = impose_junction(nest_list[0][1], make_junction(1,0), -area)
nest_list[0][2] = impose_junction(nest_list[0][2], make_junction(1,0), -area)

nest_list[1][0] = impose_junction(nest_list[1][0], make_junction(0,1), area)
nest_list[1][1] = impose_junction(nest_list[1][1], make_junction(0,0), -area)
nest_list[1][2] = impose_junction(nest_list[1][2], make_junction(0,0), -area)

nest_list[2][0] = impose_junction(nest_list[2][0], make_junction(0,1), area)
nest_list[2][1] = impose_junction(nest_list[2][1], make_junction(0,0), -area)
nest_list[2][2] = impose_junction(nest_list[2][2], make_junction(0,0), -area)


nest_list[0][1] = impose_junction(nest_list[0][1], make_junction(4,3), 1)
nest_list[0][2] = impose_junction(nest_list[0][2], make_junction(4,3), -1)

nest_list[1][0] = impose_junction(nest_list[1][0], make_junction(3,4), 1)
nest_list[1][2] = impose_junction(nest_list[1][2], make_junction(3,3), -1)

nest_list[2][0] = impose_junction(nest_list[2][0], make_junction(3,4), 1)
nest_list[2][1] = impose_junction(nest_list[2][1], make_junction(3,3), -1)

# for it in range(i):
#     for jt in range(j):
#         print("########## BLOCK INFORMATION ##########")
#         print("List index is:", it, jt)
#         print(nest_list[it][jt])
#         nest_list[it][jt].view()

# for count, value in enumerate(nest_list):
#     print(count, value)

M = PETSc.Mat()
M.createNest(nest_list,comm=MPI.COMM_WORLD)
M.assemble()
# print("########## MATRIX A INFORMATION ##########")
# M.view()

#print(0,0,nest_list[0][0].getValue(0,0))
#print(0,1,nest_list[0][0].getValue(0,1))

vec_list = [None,None,None]
i = 0
for block in b_blocks:
    vec_list[i] = block
    i +=1

V = PETSc.Vec()
V.createNest(vec_list,comm=MPI.COMM_WORLD)
V.assemble()
for b_sub in V.getNestSubVecs():
    b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
# print("########## VECTOR b INFORMATION ##########")
# V.view()
v = PETSc.Vec()
v.create()
v.setSizes(12)
v.setFromOptions()


X = PETSc.Vec()
X.createNest(functions_vectors,comm=MPI.COMM_WORLD)
# print("########## VECTOR x INFORMATION ##########")
# X.view()

x = PETSc.Vec()
x.create()
x.setSizes(12)
x.setFromOptions()
x.set(0)
x2 = PETSc.Vec()
x2.create()
x2.setSizes(15)
x2.setFromOptions()


P = prolongation_bifurcation()
if view:
    P.view()



P.multTranspose(V, v)
PtA = P.transposeMatMult(Z)
PtAP = PtA.matMult(P)
if view:
    PtAP.view()

# Create LU solver
ksp = PETSc.KSP().create(MPI.COMM_WORLD)
ksp.setOperators(Z)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("superlu_dist")

# Compute solution
ksp.solve(V, X)
if view:
    X.view()

# Create LU solver
ksp = PETSc.KSP().create(MPI.COMM_WORLD)
ksp.setOperators(PtAP)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("superlu_dist")

ksp.solve(v,x)
P.mult(x,x2)
if view:
    x2.view()
x2.view()

for i in range(segment_count):
    functions[2*i].x.array[:] = x2.array_r[5*i:5*i+3]
    functions[2*i+1].x.array[:] = x2.array_r[5*i+3:5*i+5]

# Create Functions and scatter x solution
with XDMFFile(MPI.COMM_WORLD, "out_stokes_bifurcation/velocity_inlet.xdmf", "w") as ufile_xdmf:
    functions[0].x.scatter_forward()
    ufile_xdmf.write_mesh(meshes[0])
    ufile_xdmf.write_function(functions[0])

with XDMFFile(MPI.COMM_WORLD, "out_stokes_bifurcation/pressure_inlet.xdmf", "w") as pfile_xdmf:
    functions[1].x.scatter_forward()
    pfile_xdmf.write_mesh(meshes[0])
    pfile_xdmf.write_function(functions[1])

with XDMFFile(MPI.COMM_WORLD, "out_stokes_bifurcation/velocity_outlet_1.xdmf", "w") as ufile_xdmf:
    functions[2].x.scatter_forward()
    ufile_xdmf.write_mesh(meshes[1])
    ufile_xdmf.write_function(functions[2])

with XDMFFile(MPI.COMM_WORLD, "out_stokes_bifurcation/pressure_outlet_1.xdmf", "w") as pfile_xdmf:
    functions[3].x.scatter_forward()
    pfile_xdmf.write_mesh(meshes[1])
    pfile_xdmf.write_function(functions[3])

with XDMFFile(MPI.COMM_WORLD, "out_stokes_bifurcation/velocity_outlet_2.xdmf", "w") as ufile_xdmf:
    functions[4].x.scatter_forward()
    ufile_xdmf.write_mesh(meshes[2])
    ufile_xdmf.write_function(functions[4])

with XDMFFile(MPI.COMM_WORLD, "out_stokes_bifurcation/pressure_outlet_2.xdmf", "w") as pfile_xdmf:
    functions[5].x.scatter_forward()
    pfile_xdmf.write_mesh(meshes[2])
    pfile_xdmf.write_function(functions[5])


#print('#################### HAEMATOCRIT ####################')
i = 0
Ah_blocks = []
bh_blocks = []
functions_h = []
functions_vectors_h = []

for segment in segment_list:
    if i == 0:
        node1_type = 'inlet' 
        node2_type = 'junction'
    else:
        node1_type = 'junction' 
        node2_type = 'outlet'
    Ah_mat, bh_vec, x, h = haematocrit_1d_segment_partial(meshes[segment], functions[2*segment], H_in, node1_type, node2_type)
    Ah_blocks.append(Ah_mat)
    bh_blocks.append(bh_vec)
    functions_h.extend([h])
    functions_vectors_h.extend([x])
    i +=1
    #Ah_mat.view()

empty = make_empty(3,3)
nest_list = [[empty,empty,empty],[empty,empty,empty],[empty,empty,empty]]
i = 0
j = 0
for block in Ah_blocks:
    nest_list[i][j] = block
    #print("########## BLOCK INFORMATION ##########")
    #block.view()
    i+=1
    j+=1

H = PETSc.Mat().create()
H.setSizes([9,9])
H.setFromOptions()
H.setUp()
for it in range(i):
    for jt in range(j):
        #print(it,jt,nest_list[it][jt])
        for il in range(3):
            for jl in range(3):
                #print(il,jl,nest_list[it][jt].getValue(il,jl))
                H.setValue(il+3*it, jl+3*jt, nest_list[it][jt].getValue(il,jl))

H.assemble()
if view:
    H.view()

HH = construct_block_diagonal(Ah_blocks)
if view:
    HH.view()

vec_list = [None,None,None]
i = 0
for block in bh_blocks:
    vec_list[i] = block
    i +=1

BH = PETSc.Vec()
BH.createNest(vec_list,comm=MPI.COMM_WORLD)
BH.assemble()
for b_sub in BH.getNestSubVecs():
    b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

bh = PETSc.Vec()
bh.create()
bh.setSizes(7)
bh.setFromOptions()


XH = PETSc.Vec()
XH.create()
XH.setSizes(9)
XH.setFromOptions()

xh = PETSc.Vec()
xh.create()
xh.setSizes(7)
xh.setFromOptions()



#print(segments_in_bifurcation[0][3])
#print(x2[5*segments_in_bifurcation[0][0]+1])

PH = prolongation_bifurcation_h(XH, x2, radius_list, segments_in_bifurcation)
if view:
    PH.view()

PH.multTranspose(BH, bh)
PtH = PH.transposeMatMult(HH)
PtHP = PtH.matMult(PH)

# Create LU solver
ksp = PETSc.KSP().create(MPI.COMM_WORLD)
ksp.setOperators(PtHP)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("superlu_dist")

ksp.solve(bh,xh)
PH.mult(xh,XH)
if view:
    BH.view()
XH.view()



""" none_row = [None,None,None,None,None,None]

A_big = [none_row,none_row,none_row,none_row,none_row,none_row]
i = 0
for block in A_blocks:
    A_big[i][i] = block[0][0]
    A_big[i][i+1] = block[0][1]
    A_big[i+1][i] = block[1][0]
    A_big[i+1][i+1] = block[1][1]
    i += 2

A_big = A_big
print("A_big Constructed")

b_big = none_row
i = 0
for block in b_blocks:
    b_big[i] = block[0]
    b_big[i+1] = block[1]
    i += 2

b_big = b_big
print("b_big Constructed")

A = fem.petsc.assemble_matrix_nest(A_big)
A.assemble()
print("A_big Assembled")
b = fem.petsc.assemble_vector_nest(b_big, A_big)
print("b_big Assembled") """