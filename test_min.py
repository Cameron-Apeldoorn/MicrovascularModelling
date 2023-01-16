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
from dolfinx.mesh import (CellType, GhostMode, meshtags, locate_entities, locate_entities_boundary)
from mpi4py import MPI
from haemodynamics.Bloodflow1D import pressure_velocity_1D_segment, haematocrit_1d_segment

temp_m = PETSc.Mat().create(comm=PETSc.COMM_WORLD)
temp_m.setSizes(((None, 2), (None, 2)))
#print(temp_m.getSizes())
temp_m.setType('mpidense')
temp_m.setFromOptions()
temp_m.setUp()
temp_m[:, :] = np.random.random_sample((2, 2))
temp_m.assemble()

m_sub = []
n_sub = []

m_sub.append(temp_m.getSize()[0])
m_sub.append(temp_m.getSize()[0])
n_sub.append(temp_m.getSize()[1])
n_sub.append(temp_m.getSize()[1])


# print(sum(m_sub))
# print("m_sub is: ", m_sub[0])
# print("n_sub is: ", n_sub[0])
# print(range(m_sub[0]))
# print(temp_m)
# print(temp_m.getValues(range(temp_m.getSize()[0]),range(temp_m.getSize()[1])))
# B = temp_m.convert("dense")
# C = temp_m.getDenseArray()
# print(C)

nest_list = [[None,None],[None,None]]
nest_list[0][0] = temp_m
nest_list[1][1] = temp_m

M = PETSc.Mat()
M.createNest(nest_list, comm=PETSc.COMM_WORLD)
M.assemble()

M.view()
# M.setSizes(((None, sum(m_sub)), (None, sum(n_sub))))
# M.setFromOptions()
# M.setUp()

# M.setValues(0,0,temp_m)
# M.setValues()


""" V = PETSc.Mat().create(comm=PETSc.COMM_WORLD)
V.setSizes(((None, 1), (None, 5)))
V.setType('mpidense')
V.setFromOptions()
V.setUp()
#V[0,0] = 0
V[0,1] = 1
#V[0,2] = 0
#V[0,3] = 0
V[0,4] = 1
V.assemble()

V.view() """

equivalence_condition = PETSc.Vec().create(comm=MPI.COMM_WORLD)
equivalence_condition.setSizes(1)
#equivalence_condition.setType('seqaij')
equivalence_condition.setFromOptions()
equivalence_condition.setUp()
equivalence_condition.set(0)
equivalence_condition.assemble()
equivalence_condition.view()

other_vector = PETSc.Vec().create(comm=MPI.COMM_WORLD)
other_vector.setSizes(7)
#equivalence_condition.setType('seqaij')
other_vector.setFromOptions()
other_vector.setUp()
other_vector.set(3)
other_vector.assemble()
other_vector.view()

vec_list = [equivalence_condition, other_vector, other_vector, other_vector, equivalence_condition]

V = PETSc.Vec()
V.createNest(vec_list,comm=MPI.COMM_WORLD)
V.assemble()
V.view()