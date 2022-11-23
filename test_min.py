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

node1 = np.array([0,0,0])
node2 = np.array([1*10**-4,0,0])

inlet_pressure = 32
outlet_pressure = 28

R = 4*10**-6
H_in = 0.45

pressure, velocity, mesh = pressure_velocity_1D_segment(node1, node2, inlet_pressure, outlet_pressure, R)
u_results = velocity

# Esablish the elements, function spaces, and functions for Haematocrit
h_element = FiniteElement("CG", mesh.ufl_cell(), 2)
H = FunctionSpace(mesh, h_element)
h = TrialFunction(H)
h_prime = TestFunction(H)
h_output = Function(H)
H_in = PETSc.ScalarType(H_in)

# Locate the mesh facets associated with the inlet and outlet boundaries
fdim = mesh.topology.dim - 1
inlet_facets = locate_entities_boundary(mesh, fdim, inlet)
outlet_facets = locate_entities_boundary(mesh, fdim, outlet)

# Mark and tag the inlet and outlet facets
marked_facets = np.hstack([inlet_facets, outlet_facets])
marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
sorted_facets = np.argsort(marked_facets)
facet_tag = meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
facet_tag.name = "Facet tag"

# Create an integration measure associated with specific boundaries
ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)

# Create the components of the Matrix haematocrit calculation
Bh = inner(vessel_area(R) * u_results * h, grad(h_prime)) * dx
Oh = inner(vessel_area(R) * u_results[0] * h, h_prime) * ds(2)

# Create the components of the Vector haematocrit calculation
Fh = inner(vessel_area(R) * u_results[0] * H_in, h_prime) * ds(1)

# Build the matrix and vector
a_h = form(Bh + Oh)
L_h = Fh

# Assemble the matrix in memory
A_h = fem.petsc.assemble_matrix(a_h)
A_h.assemble()

# Assemble the vector in memory
b_h = fem.petsc.assemble_vector(form(L_h))

#print(A_h.getValues(range(A_h.getSize()[0]),range(A_h.getSize()[1])))

print("##########SVD Condition Number HAEMATOCRIT##########")
solver = PETSc.KSP().create(mesh.comm)
solver.setOperators(A_h)
solver.setType(PETSc.KSP.Type.CG)
solver.getPC().setType(PETSc.PC.Type.SVD)

opts = PETSc.Options()
opts["ksp_monitor"] = None
#opts["ksp_view"] = None
opts["pc_svd_monitor"] = None
#opts["ksp_monitor_singular_value"] = None
solver.setFromOptions()

# Solve for the solution vector for the haematocrit
solver.solve(b_h, h_output.vector)

print("##########GMRES Condition Number HAEMATOCRIT##########")
h_output = Function(H)
#-pc_type none -ksp_type gmres -ksp_monitor_singular_value -ksp_gmres_restart 1000
# Create Krylov Solver for the problem
solver = PETSc.KSP().create(mesh.comm)
solver.setOperators(A_h)
solver.setType(PETSc.KSP.Type.GMRES)
solver.getPC().setType(PETSc.PC.Type.NONE)

opts = PETSc.Options()
opts["ksp_monitor"] = None
#opts["ksp_view"] = None
#opts["pc_svd_monitor"] = None
opts["ksp_monitor_singular_value"] = None
solver.setFromOptions()

# Solve for the solution vector for the haematocrit
solver.solve(b_h, h_output.vector)
norm_h = h_output.x.norm()
if MPI.COMM_WORLD.rank == 0:
    print("(C) Norm of Haematocrit coefficient vector (blocked, direct): {}".format(norm_h))

# Write the solution to file
with XDMFFile(MPI.COMM_WORLD, "out_stokes/haematocrit.xdmf", "w") as hfile_xdmf:
    h_output.x.scatter_forward()
    hfile_xdmf.write_mesh(mesh)
    hfile_xdmf.write_function(h_output)


with XDMFFile(MPI.COMM_WORLD, "out_stokes/facets.xdmf", "w") as hfile_xdmf:
    hfile_xdmf.write_mesh(mesh)

