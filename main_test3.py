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

#mixed_element =  velocity_element * pressure_element

# Establish Function Spaces
P = FunctionSpace(mesh, pressure_element)
V = FunctionSpace(mesh, velocity_element)

# Establish Trial and Test functions
u = TrialFunction(V)
v = TestFunction(V)
p = TrialFunction(P)
q = TestFunction(P)
n = -FacetNormal(mesh) # Outward facing normal vector

zero = Function(P)
zero.x.set(0.0)

def base(x):
    return np.isclose(x[0], 0)

def top(x):
    return np.isclose(x[0], 1)


fdim = mesh.topology.dim - 1
base_facets = locate_entities_boundary(mesh, fdim, base)
base_dofs = locate_dofs_topological(P, fdim, base_facets)
bc_base = dirichletbc(PETSc.ScalarType(0), base_dofs, P)

top_facets = locate_entities_boundary(mesh, fdim, top)
top_dofs = locate_dofs_topological(P, fdim, top_facets)
bc_top = dirichletbc(PETSc.ScalarType(10), top_dofs, P)

bcs = [bc_base, bc_top]

# Construct the block components of the Matrix in the linear system
a_uv = form(inner((float(mu_t/K)) * u, v) * dx)
a_pv = form(- inner(p, div(v)) * dx)
a_uq = form(inner(div(u), q) * dx)
a_pq = form(inner(Constant(mesh, PETSc.ScalarType(0)) * p, q) * dx)

b_u = inner(p_far, dot(v, n)) * ds
b_p = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx

a = [[a_uv,a_pv],[a_uq,a_pq]]

a_p11 = form(inner(p, q) * dx)
a_p = [[a[0][0], None],
       [None, a_p11]]

L = form([b_u,b_p]) 

A = fem.petsc.assemble_matrix_block(a, bcs=bcs)
A.assemble()
Pre = fem.petsc.assemble_matrix_block(a_p, bcs=bcs)
Pre.assemble()
b = fem.petsc.assemble_vector_block(L, a, bcs=bcs)

# # Set near nullspace for pressure
# null_vec = A.createVecLeft()
# offset = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
# null_vec.array[offset:] = 1.0
# null_vec.normalize()
# nsp = PETSc.NullSpace().create(vectors=[null_vec])
# assert nsp.test(A)
# A.setNullSpace(nsp)

# Build IndexSets for each field (global dof indices for each field)
V_map = V.dofmap.index_map
Q_map = P.dofmap.index_map
offset_u = V_map.local_range[0] * V.dofmap.index_map_bs + Q_map.local_range[0]
offset_p = offset_u + V_map.size_local * V.dofmap.index_map_bs
is_u = PETSc.IS().createStride(V_map.size_local * V.dofmap.index_map_bs, offset_u, 1, comm=PETSc.COMM_SELF)
is_p = PETSc.IS().createStride(Q_map.size_local, offset_p, 1, comm=PETSc.COMM_SELF)

# Create Krylov solver
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A, Pre)
ksp.setTolerances(rtol=1e-9)
ksp.setType("minres")
ksp.getPC().setType("fieldsplit")
ksp.getPC().setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
ksp.getPC().setFieldSplitIS(
    ("u", is_u),
    ("p", is_p))

# Configure velocity and pressure sub KSPs
ksp_u, ksp_p = ksp.getPC().getFieldSplitSubKSP()
ksp_u.setType("preonly")
ksp_u.getPC().setType("gamg")
ksp_p.setType("preonly")
ksp_p.getPC().setType("jacobi")

# Monitor the convergence of the KSP
opts = PETSc.Options()
opts["ksp_monitor"] = None
opts["ksp_view"] = None
ksp.setFromOptions()

#print(A.getValues(range(A.getSize()[0]),range(A.getSize()[1])))

# B = A.convert("dense")
# C = A.getDenseArray()
# print(C)

# Compute solution
x = A.createVecRight()
ksp.solve(b, x)

# Create Functions and scatter x solution
u, p = Function(V), Function(P)
offset = V_map.size_local * V.dofmap.index_map_bs
u.x.array[:offset] = x.array_r[:offset]
p.x.array[:(len(x.array_r) - offset)] = x.array_r[offset:]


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

################################################################################################################################################
#########################################################     Oxygen Distribution     ##########################################################
################################################################################################################################################

# Esablish the elements, function spaces, and functions for Oxygen
o_element = FiniteElement("CG", mesh.ufl_cell(), 1)
O = FunctionSpace(mesh, o_element)
o = TrialFunction(O)
o_prime = TestFunction(O)
o_k = Function(O)
o_output = Function(O)

Diffusivity_O2_t = float(1.94*10**-9)
beta_t = PETSc.ScalarType(0)
M0 = 2.33*10**-3
solubility_O2 = 3.1*10**-5
K_M = 1
o_far = PETSc.ScalarType(0)

def o_initial(x):
    return 0 * x[0]
# Establish the initial value of the previous iteration variable
o_k.interpolate(o_initial)

def michaelis_menten(Ck):
    return ((M0)/(Ck + K_M))

DOt = inner(Diffusivity_O2_t * o, o_prime) * dx + inner(beta_t * o, o_prime) * ds
AOt = inner(u * div(o), o_prime) * dx + inner(div(u) * o, o_prime) * dx
ROt = inner(michaelis_menten(o_k) * o, o_prime) * dx

FOt = - inner(beta_t * o_far, o_prime) * ds

a_o = form(DOt + AOt + ROt)
L_o = form(FOt)

A_o = fem.petsc.assemble_matrix(a_o)
A_o.assemble()

b_o = fem.petsc.assemble_vector(L_o)

solver = PETSc.KSP().create(mesh.comm)
solver.setOperators(A_o)
solver.setType(PETSc.KSP.Type.PREONLY)
solver.getPC().setType(PETSc.PC.Type.LU)

# Picard iterations
eps = 1.0           # error measure ||u-u_k||
tol = 1.0E-5        # tolerance
iter = 0            # iteration counter
maxiter = 25        # max no of iterations allowed
while eps > tol and iter < maxiter:
    iter += 1
    solver.solve(b_o, o_output.vector)
    diff = o_output.vector - o_k.vector
    eps = np.linalg.norm(diff, ord=np.Inf)
    print('iter=%d: norm=%g' % (iter, eps))
    o_k = o_output

#h_output.x.scatter_forward()
norm_o = o_output.x.norm()

if MPI.COMM_WORLD.rank == 0:
    print("(C) Norm of Oxygen coefficient vector (blocked, direct): {}".format(norm_o))

with XDMFFile(MPI.COMM_WORLD, "out_stokes/oxygen.xdmf", "w") as ofile_xdmf:
    o_output.x.scatter_forward()
    ofile_xdmf.write_mesh(mesh)
    ofile_xdmf.write_function(o_output)


