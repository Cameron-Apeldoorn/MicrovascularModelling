from mpi4py import MPI
from petsc4py import PETSc
import numpy as np
import pyvista
import matplotlib.pyplot as plt

from dolfinx import geometry
from dolfinx import fem

from dolfinx.fem import Constant,Function, FunctionSpace, assemble_scalar, dirichletbc, form, locate_dofs_geometrical, Function
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, create_vector, set_bc, LinearProblem
from dolfinx.io import XDMFFile, VTKFile
from dolfinx.mesh import create_unit_square,create_box, locate_entities
from dolfinx.plot import create_vtk_mesh
from ufl import (FacetNormal, FiniteElement, Identity,TestFunction, TrialFunction, VectorElement,
                 div, dot, ds, dx, inner, lhs, nabla_grad, rhs, sym, grad)

from petsc4py.PETSc import ScalarType

mesh = create_box(MPI.COMM_WORLD,[[0,0,0],[1,1,1]],[20,20,20] )
t = 0
T = 10
num_steps = 100
dt = T/num_steps

oxy_element = FiniteElement("CG", mesh.ufl_cell(), 1)
vegf_element = FiniteElement("CG", mesh.ufl_cell(), 1)

O = FunctionSpace(mesh, oxy_element)
V = FunctionSpace(mesh, vegf_element)

K = FunctionSpace(mesh, ("DG", 0))

o_trial = TrialFunction(O)
o_test = TestFunction(O)
v_trial = TrialFunction(V)
v_test = TestFunction(V)

def walls(x):
    return np.logical_or(np.logical_or(np.isclose(x[1],0), np.isclose(x[1],1)),np.logical_or(np.isclose(x[2],0), np.isclose(x[2],1)))
wall_dofs = locate_dofs_geometrical(O, walls)

#bc_farfield = dirichletbc(ScalarType(0), wall_dofs, O) 
#bcs = [bc_farfield]

# function to globally define the variables needed for the in_cylinder and out_cylinder functions
# node 1 is the first point on the line
# node 2 is the second point on the line
# radius is the radius of the cylinder
# cylinder characteristics should always be called before in_cylinder is called
def cylinder_characteristics(node1, node2, r):
    global line_node1
    line_node1 = node1[:, np.newaxis]

    global line_node2
    line_node2 = node2[:, np.newaxis]

    global cylinder_radius
    cylinder_radius = r

    return

# function to find if an evaluation is within a cylinder radiating from a line defined by two points with a radius
# point is the evaluated location
# node 1 is the first point on the line
# node 2 is the second point on the line
# radius is the radius of the cylinder
# node 1, node 2, and radius are defined through global variables in the function cylinder_characteristics
# cylinder characteristics should always be called before in_cylinder is called
def in_cylinder(x):
    # the cross product of the vectors is used to find the infinite projection of the cylinder along the vector between the nodes 
    print("line_node1 =", line_node1)
    print("Shape x-line_node1 =", (x - line_node1).shape)
    print("Shape line_node2 - line_node1 =", (line_node2 - line_node1).shape)
    distance = np.linalg.norm(np.cross(x - line_node1, line_node2 - line_node1, axisa = 0, axisb=0, axisc=0), axis=0) \
                / np.linalg.norm(line_node2 - line_node1)
    inside = distance <= cylinder_radius
    # this infinite projection needs to be reduced to only the space of the line between the vessel
    # we do this by calculating the length of the vectors which constitute the triangle of points
    # if the angle x N1 N2 and the angle x N2 N1 are both acute then the point is inside the cylinder space
    line_vector = np.linalg.norm(line_node2 - line_node1, axis = 0)
    point_vector1 = np.linalg.norm(x - line_node1, axis = 0)
    point_vector2 = np.linalg.norm(x - line_node2, axis = 0)

    acute1 = np.square(point_vector1) <= np.square(line_vector) + np.square(point_vector2)
    acute2 = np.square(point_vector2) <= np.square(line_vector) + np.square(point_vector1)

    both_acute = np.logical_and(acute1,acute2)
    marking = np.logical_and(both_acute, inside)

    return marking

# function to find if an evaluation is outside of a cylinder radiating from a line defined by two points with a radius
# point is the evaluated locationaxisa=0,axisb=0
# node 1 is the first point on the line
# node 2 is the second point on the line
# radius is the radius of the cylinder
# node 1, node 2, and radius are defined through global variables in the function cylinder_characteristics
# cylinder characteristics should always be called before out_cylinder is called
def out_cylinder(x):
    # the cross product of the vectors is used to find the infinite projection of the cylinder along the vector between the nodes 
    distance = np.linalg.norm(np.cross(x - line_node1, line_node2 - line_node1, axisa = 0, axisb=0, axisc=0), axis=0) \
                / np.linalg.norm(line_node2 - line_node1)
    outside = distance >= cylinder_radius

    # this infinite projection needs to be reduced to only the space of the line between the vessel
    # we do this by calculating the length of the vectors which constitute the triangle of points
    # if the angle x N1 N2 and the angle x N2 N1 are both acute then the point is inside the cylinder space
    line_vector = np.linalg.norm(line_node2 - line_node1, axis = 0)
    point_vector1 = np.linalg.norm(x - line_node1, axis = 0)
    point_vector2 = np.linalg.norm(x - line_node2, axis = 0)

    acute1 = np.square(point_vector1) >= np.square(line_vector) + np.square(point_vector2)
    acute2 = np.square(point_vector2) >= np.square(line_vector) + np.square(point_vector1)

    both_acute = np.logical_or(acute1,acute2)
    marking = np.logical_or(both_acute, outside)

    return marking

node1 = np.array([0.2,0.2,0.1])
node2 = np.array([0.5,0.4,0.6])
radius = 0.1
value = 5

def vessel_segment_bc(node1, node2, radius, value):
    cylinder_characteristics(node1,node2,radius)
    vessel_cells = locate_entities(mesh, mesh.topology.dim, in_cylinder)
    other_cells = locate_entities(mesh, mesh.topology.dim, out_cylinder)

    vessel_dofs = locate_dofs_geometrical(O, in_cylinder)
    bc_vessel = dirichletbc(ScalarType(value), vessel_dofs, O) 


    return bc_vessel

bcs = []
# bcs.append(vessel_segment_bc(np.array([0.2,0.2,0.1]),np.array([0.5,0.4,0.6]),0.05,1))
# bcs.append(vessel_segment_bc(np.array([0.5,0.4,0.6]),np.array([0.9,0.8,0.85]),0.05,1.1))
# bcs.append(vessel_segment_bc(np.array([0.5,0.4,0.6]),np.array([0.9,0.1,0.5]),0.08,0.9))

cylinder_characteristics(node1,node2,radius)


vessel_cells = locate_entities(mesh, mesh.topology.dim, in_cylinder)
other_cells = locate_entities(mesh, mesh.topology.dim, out_cylinder)

kappa_o = Function(K)
kappa_v = Function(K)

kappa_o.x.array[vessel_cells] = np.full_like(vessel_cells, 5, dtype=ScalarType)
kappa_o.x.array[other_cells] = np.full_like(other_cells, 0, dtype=ScalarType)

kappa_v.x.array[vessel_cells] = np.full_like(vessel_cells, 5, dtype=ScalarType)
kappa_v.x.array[other_cells] = np.full_like(other_cells, 0, dtype=ScalarType)

diffusivity_o = Constant(mesh, PETSc.ScalarType(0))
diffusion_o = diffusivity_o * inner(grad(o_trial),grad(o_test)) * dx

permeability_o = Constant(mesh, PETSc.ScalarType(1000))
source_o = inner(2 * np.pi * kappa_o * permeability_o * o_trial, o_test) * dx

decay_o = Constant(mesh, PETSc.ScalarType(0.01))
sink_o = inner(decay_o * o_trial, o_test) * dx

function_o_lhs = diffusion_o + source_o + sink_o

vessel_source_o = Constant(mesh, PETSc.ScalarType(1))
function_o_rhs =  inner(2 * np.pi * kappa_o * permeability_o * vessel_source_o, o_test) * dx

# bilinear_o = fem.form(function_o_lhs)
# linear_o = fem.form(function_o_rhs)

# A = fem.petsc.assemble_matrix(bilinear_o, bcs)
# A.assemble()
# b = fem.petsc.create_vector(linear_o)

problem = LinearProblem(function_o_lhs, function_o_rhs, bcs=bcs, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})

oh = problem.solve()

xdmf = XDMFFile(mesh.comm, "vessel_trace.xdmf", "w")
xdmf.write_mesh(mesh)
xdmf.write_function(kappa_o)
xdmf.close()

xdmf = XDMFFile(mesh.comm, "oxygen_tissue.xdmf", "w")
xdmf.write_mesh(mesh)
xdmf.write_function(oh)
#xdmf.write_function(kappa_o)

xdmf.close()

diffusivity_v = Constant(mesh, PETSc.ScalarType(1))
diffusion_v = diffusivity_v * inner(grad(v_trial),grad(v_test)) * dx

permeability_v = Constant(mesh, PETSc.ScalarType(1000))
#source_o = inner(2 * np.pi * kappa_v * permeability_v * v_trial, v_test) * dx

decay_v = Constant(mesh, PETSc.ScalarType(0.1))
sink_v = inner(decay_v * v_trial, v_test) * dx + inner(2 * np.pi * kappa_v * permeability_v * v_trial, v_test) * dx

function_v_lhs = diffusion_v + sink_v

rate_modulator = Constant(mesh, PETSc.ScalarType(10))
response_function = rate_modulator * (1 + 5 * ((20 - oh)/19)**3)

function_v_rhs =  inner(response_function, v_test) * dx

problem = LinearProblem(function_v_lhs, function_v_rhs, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})

vh = problem.solve()

xdmf = XDMFFile(mesh.comm, "vegf_tissue.xdmf", "w")
xdmf.write_mesh(mesh)
xdmf.write_function(vh)
#xdmf.write_function(kappa_o)

xdmf.close()