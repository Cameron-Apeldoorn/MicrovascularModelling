L = 1
H = 1.3
lambda_ = 1.25 
mu = 1
rho = 1
g = 1

from dolfinx.fem import (Constant, dirichletbc, Function, FunctionSpace, locate_dofs_geometrical,
                         locate_dofs_topological)
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import CellType, create_rectangle, locate_entities_boundary, create_interval, create_box
from ufl import Identity, Measure, TestFunction, TrialFunction, VectorElement, dot, dx, inner, grad, nabla_div, sym
from mpi4py import MPI
from petsc4py.PETSc import ScalarType

import numpy as np
import pyvista

mesh = create_interval(MPI.COMM_WORLD,6,[0, L])
#mesh = create_rectangle(MPI.COMM_WORLD, np.array([[0,0],[L, H]]), [30,30], cell_type=CellType.triangle)
#mesh = create_box(MPI.COMM_WORLD,[[0, 0, 0], [L,H,L]],[6,6,6])

element = VectorElement("CG", mesh.ufl_cell(), 2)
V = FunctionSpace(mesh, element)



ds = Measure("ds", domain=mesh)


u = TrialFunction(V)
v = TestFunction(V)
T = Constant(mesh, [ScalarType(0)])

L = inner(T, v) * ds