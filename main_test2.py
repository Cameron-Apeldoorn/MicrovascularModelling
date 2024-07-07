import numpy as np
from petsc4py import PETSc
from geometry_helper.geometry import vessel_area, segment_length, inlet, outlet
from haemodynamics import BloodflowHelper
from dolfinx import fem
from dolfinx.fem import Constant, Function, FunctionSpace, assemble_scalar, dirichletbc, form, locate_dofs_topological, locate_dofs_geometrical
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, create_vector, set_bc
from dolfinx.io import XDMFFile
from ufl import (FacetNormal, FiniteElement, Identity,TestFunction, TrialFunction, VectorElement, Measure, TestFunctions, TrialFunctions,
                 div, dot, ds, dx, inner, lhs, nabla_grad, rhs, sym, grad, SpatialCoordinate, transpose, rank)
from dolfinx.mesh import (CellType, GhostMode, meshtags, locate_entities, locate_entities_boundary, create_box)
from mpi4py import MPI

################################################################################################################################################
######################################################     PHYSIOLOGICAL PARAMETERS     ########################################################
################################################################################################################################################
# set default physiological parameters (as used in all numerical tests unless otherwise specified)

# characteristic length | unit = m | value = 1x10^-4
d = PETSc.ScalarType(0.0001)
# characteristic length of the domain | unit = m | value = 1x10^-4
D = PETSc.ScalarType(0.0001) 
# average radius | unit = m | value = 4x10^-6
R = PETSc.ScalarType(4*10**-0) 
# tissue hydraulic conductivity | unit = m^2 | value = 1x10^-18
K = PETSc.ScalarType(1*10**-18)
# interstitial fluid viscosity | unit = cP | value = 1.2
mu_t = PETSc.ScalarType(1.2)
# wall hydraulic conductivity | unit = m^2 s kg^-1 | value = 10^-12
L_p = PETSc.ScalarType(10**-12)
# characteristic pressure | unit = Pa | value = 133.32
P = PETSc.ScalarType(133.32)
# characteristic velocity | unit = m s^-1 | value = 1x10^-3
U = PETSc.ScalarType(0.001) 
# oncotic pressure gradient | unit = mmHg | value = 25
oncotic_pressure = PETSc.ScalarType(25)
# reflection coefficient | unit = --- | value = 0.95
reflection = PETSc.ScalarType(0.95)
# inlet haematocrit | unit = --- | value = 0.45
H_in = PETSc.ScalarType(0.45)
# boundary conductivity | unit = m^2 s kg^-1 | value = 5x10^-11
B_t = PETSc.ScalarType(5*10**-11)
# far field pressure | unit = mmHg | value = -1
p_far = PETSc.ScalarType(-1)
# hydrostatic pressure drop | unit = mmHg | value = 3.5
p_drop = PETSc.ScalarType(3.5)
# # blood viscosity | unit = cP | value = defined by Pries formula
# mu_v = float(pries_viscosity(H_in, R))

################################################################################################################################################
######################################################     PRESSURE / VELOCITY SPACE    ########################################################
################################################################################################################################################

mesh = create_box(MPI.COMM_WORLD,[[0,0,0],[1,1,1]],[6,6,6])

pressure_element = FiniteElement("DG", mesh.ufl_cell(), 2)
velocity_element = FiniteElement("RT", mesh.ufl_cell(), 1)

mixed_element =  velocity_element * pressure_element

P = FunctionSpace(mesh, pressure_element)
MIX = FunctionSpace(mesh, mixed_element)
V, V2MIX = MIX.sub(0).collapse()
P, P2MIX = MIX.sub(1).collapse()

(u,p) = TrialFunctions(MIX)
(v,q) = TestFunctions(MIX)

n = -FacetNormal(mesh) # Outward facing normal vector

zero = Function(P)
zero.x.set(0.0)
dofs = locate_dofs_geometrical((MIX.sub(1), P), lambda x: np.isclose(x.T, [0, 0, 0]).all(axis=1))
bc2 = dirichletbc(zero, dofs, MIX.sub(1))

bcs = [bc2]

""" # Construct the block components of the Matrix in the linear system
a_uv = form(inner((float(mu_t/K)) * u, v) * dx)
a_pv = form(- inner(p, div(v)) * dx)
a_uq = form(inner(div(u), q) * dx)
a_pq = form(inner(Constant(mesh, PETSc.ScalarType(0)) * p, q) * dx)

b_u = inner(p_far, dot(v, n)) * ds
b_p = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx

a_mat = [[a_uv,a_pv],[a_uq,a_pq]]
b_vec = form([b_u,b_p]) """

# Construct the block components of the Matrix in the linear system
a_uv = (inner((float(mu_t/K)) * u, v) * dx)
a_pv = (- inner(p, div(v)) * dx)
a_uq = (inner(div(u), q) * dx)
a_pq = (inner(Constant(mesh, PETSc.ScalarType(0)) * p, q) * dx)

b_u = inner(p_far, dot(v, n)) * ds
b_p = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx

a_mat = form(a_uv + a_pv + a_uq + a_pq)
b_vec = form(b_u+b_p)

# Assemble the matrix in memory
A = fem.petsc.assemble_matrix(a_mat, bcs=bcs)
A.assemble()

# Assemble the vector in memory 
b = fem.petsc.assemble_vector(b_vec)
fem.petsc.apply_lifting(b, [a_mat], bcs=[bcs])
b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

# Create LU solver
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("superlu_dist")

# Compute solution
x = A.createVecLeft()
U = Function(MIX)
ksp.solve(b, U.vector)

u = U.sub(0).collapse()
p = U.sub(1).collapse()
# V_map = V.dofmap.index_map
# P_map = P.dofmap.index_map


# # Create Functions and scatter x solution
# u, p = Function(V), Function(P)
# offset = V_map.size_local * V.dofmap.index_map_bs
# u.x.array[:offset] = x.array_r[:offset]
# p.x.array[:(len(x.array_r) - offset)] = x.array_r[offset:]


# Compute norms
norm_u_2 = u.x.norm()
norm_p_2 = p.x.norm()

if MPI.COMM_WORLD.rank == 0:
    print("(C) Norm of velocity coefficient vector (blocked, direct): {}".format(norm_u_2))
    print("(C) Norm of pressure coefficient vector (blocked, direct): {}".format(norm_p_2))

# Write the solution to file
with XDMFFile(MPI.COMM_WORLD, "out_stokes_3d/velocity_3d.xdmf", "w") as ufile_xdmf:
    u.x.scatter_forward()
    ufile_xdmf.write_mesh(mesh)
    ufile_xdmf.write_function(u)

with XDMFFile(MPI.COMM_WORLD, "out_stokes_3d/pressure_3d.xdmf", "w") as pfile_xdmf:
    p.x.scatter_forward()
    pfile_xdmf.write_mesh(mesh)
    pfile_xdmf.write_function(p)

