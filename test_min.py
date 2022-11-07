import numpy as np
from petsc4py import PETSc
from geometry_helper import geometry as g
from haemodynamics import BloodflowHelper
from dolfinx import fem
from dolfinx.fem import Constant, Function, FunctionSpace, assemble_scalar, dirichletbc, form, locate_dofs_topological, locate_dofs_geometrical, Function
from dolfinx.io import XDMFFile
from ufl import (FacetNormal, FiniteElement, Identity,TestFunction, TrialFunction, VectorElement, Measure, TestFunctions, TrialFunctions,
                 div, dot, ds, dx, inner, lhs, nabla_grad, rhs, sym, grad, SpatialCoordinate, Coefficient, nabla_div, rank, as_vector, Index, diff, shape)
from dolfinx.mesh import (CellType, GhostMode, meshtags, locate_entities_boundary)

import dolfinx
import ufl
from petsc4py import PETSc
from mpi4py import MPI

# create nodes
node1 = np.array([0,0,0])
node2 = np.array([1,1,1])

# generate mesh, elements, and function spaces
length = g.segment_length(node1,node2)
mesh = dolfinx.mesh.create_interval(MPI.COMM_WORLD,10,[0, length])

p_element = ufl.FiniteElement("CG", mesh.ufl_cell(), 1)
v_element = ufl.VectorElement("CG", mesh.ufl_cell(), 2)

P = FunctionSpace(mesh, p_element)
V = FunctionSpace(mesh, v_element)

TH = v_element * p_element
W = FunctionSpace(mesh, TH)

# (u, p) = ufl.TrialFunctions(W)
# (v, q) = ufl.TestFunctions(W)
# (w, w1) = Function(W)

x = SpatialCoordinate
print(x.shape[0])

def print_info(u):
    print(u)
    print(f"{rank(u) =}")
    print(f"{rank(div(u)) =}")
    print(f"{rank(grad(u)) =}")

    return

u = TrialFunction(V)
v = TestFunction(V)
p = TrialFunction(P)
q = TestFunction(P)

a = dot(div(u), q) * dx
a = form(a)

'''
x = SpatialCoordinate

# obtain test and trial functions


i = Index()
def print_info(u):
    print(u)
    print(f"{rank(u) =}")
    print(f"{rank(div(u)) =}")
    print(f"{rank(grad(u)) =}")
    print(f"{rank(u.dx(i)) =}")
    print(f"{shape(u.dx(i)) =}")
    print(f"{u.ufl_function_space().ufl_domain()  =}")
    print(f"{u.ufl_function_space().ufl_element()  =}")
    print(f"{u.number() =}")

    return

print_info(u)
print_info(q)

# calculate the area of a vessel slice given its radius
def vessel_area(radius):
    return float(float(np.pi)*radius*radius)


a = dot(u.dx(i), q) * dx
a = form(a)
'''
'''
# find boundary 1
def inlet(x):
    return np.isclose(x[0],0)
# find boundary 2
def outlet(x):
    return np.isclose(x[0], length)

# find and mark the facets at the boundaries
fdim = mesh.topology.dim - 1
inlet_facets = locate_entities_boundary(mesh, fdim, inlet)
outlet_facets = locate_entities_boundary(mesh, fdim, outlet)
marked_facets = np.hstack([inlet_facets, outlet_facets])
marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
sorted_facets = np.argsort(marked_facets)
facet_tag = meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])

# create an integration measure that exists only at the marked boundaries
ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)

# set boundary fluxes
inlet_flux = PETSc.ScalarType(32 * 50)
outlet_flux = PETSc.ScalarType(28 * 50)

flux_in = Constant(mesh, [PETSc.ScalarType(0)])

b_u_in = inner(flux_in, v) * ds(1)
'''