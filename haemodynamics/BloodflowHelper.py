from mpi4py import MPI
from petsc4py import PETSc
from geometry import geometry
import numpy as np
import pyvista
import matplotlib.pyplot as plt

from dolfinx import geometry
from dolfinx import fem

from dolfinx.fem import Constant,Function, FunctionSpace, assemble_scalar, dirichletbc, form, locate_dofs_geometrical, Function
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, create_vector, set_bc, LinearProblem
from dolfinx.io import XDMFFile, VTKFile
from dolfinx.mesh import create_unit_square,create_box, locate_entities, create_interval
from dolfinx.plot import create_vtk_mesh
from ufl import (FacetNormal, FiniteElement, Identity,TestFunction, TrialFunction, VectorElement,
                 div, dot, ds, dx, inner, lhs, nabla_grad, rhs, sym, grad)

from petsc4py.PETSc import ScalarType



# a function to create a mesh of a 1D vessel segment and the pressure and velocity elements on that mesh 
# given the two nodes that constitute that segment
# node 1 is the first point on the line
# node 2 is the second point on the line

def gen_segment_elements(node1,node2):
    num_cells = 10
    length = geometry.segment_length(node1,node2)
    mesh = create_interval(MPI.COMM_WORLD,num_cells,[0, length])

    p_element = FiniteElement("CG", mesh.ufl_cell(), 1)
    v_element = FiniteElement("CG", mesh.ufl_cell(), 2)

    return mesh, p_element, v_element

    
