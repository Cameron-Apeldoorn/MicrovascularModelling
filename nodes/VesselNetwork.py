import sys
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
import copy


class Node(object):
    '''
    This class is to define the nodes that represent the spatial location in three dimensions

    Arguments
    ------------

    Boundary : int
        0 if not an explicit boundary type, 1 if arterial boundary, 2 if venous boundary, 3 if 3 way junction.

    Location : [float,float,float]
        Coordinates in [x,y,z] space, upper and lower bounds defined by the size of the tissue region.

    Population : int
        An integer which indicates how manny vessels connect to this node. This value cannot exceed 3.

    NodeTag : int
        An integer value identifying which node this is specifically

    Vessel1 : int
        An integer value identifying the VesselTag of the first connected vessel (Never empty)

    Vessel2 : int
        An integer value identifying the VesselTag of the second connected vessel (empty at edge boundaries)

    Vessel3 : int
        An integer value identifying the VesselTag of the third connected vessel (only populated at 3 way junctions)
    '''
    def __init__(self, NodeTag, param):
        self.NodeTag = NodeTag
        self.param = copy.deepcopy(param)
        self.param["Boundary"] = param["Boundary"][NodeTag]
        self.param["Location"] = param["Location"][NodeTag]
        self.param["Population"] = param["Population"][NodeTag]
        self.param["Vessel1"] = param["Vessel1"][NodeTag]
        self.param["Vessel2"] = param["Vessel2"][NodeTag]
        self.param["Vessel3"] = param["Vessel3"][NodeTag]

        




class Vessel(object):
    '''
    This class is to define a 1D segment connecting two Nodes

    Arguments
    ------------

    Node1 : int
        An integer value identifying the NodeTag of the first node in the segment

    Node2 : int
        An integer value identifying the NodeTag of the second node in the segment

    Radius : float
        The radius value of this specific vessel segment

    CurveVector : [float, float, float]
        A vector in 3D space which indicates the direction of curvature of the vessel

    CurveValue : float
        A value indicating the degree of curvature of the vessel

    VesselTag : int
        An integer value identifying which vessel this is specifically
    '''
    def __init__(self, Node1, Node2, Radius, CurveVector, CurveValue, VesselTag):
        self.Node1 = Node1
        self.Node2 = Node2
        self.Radius = Radius
        self.CurveVector = CurveVector
        self.CurveValue = CurveValue
        self.VesselTag = VesselTag

    def vessel_geometry(self, param):
        '''
        A function to calculate the geometry of a vessel based on its node information
        '''
        position1 = param["Location"][self.Node1]
        position2 = param["Location"][self.Node2]

        difference = position1 - position2
        a,b,c = difference
        length = np.sqrt(a*a+b*b+c*c)

        return length



    def generate_vessel(self,param):
        '''
        A function to generate the vessel in Fenicsx
        '''
        self.length = vessel_geometry(self, param)
        self.vessel_mesh = create_interval(MPI.COMM_WORLD, 10, [0, self.length])
        self.pressure_element = FiniteElement("CG", self.vessel_mesh.ufl_cell(), 1)
        self.velocity_element = VectorElement("CG", self.vessel_mesh.ufl_cell(), 2)

        self.P = FunctionSpace(self.vessel_mesh, self.pressure_element)
        self.V = FunctionSpace(self.vessel_mesh, self.velocity_element)



    

    def apply_boundaries(self,param,vessel_mesh, P, V)
        '''
        A function to apply boundary conditions to the generated vessel based on the node information
        '''

        self.bc_type1 = param["Boundary"][self.Node1]
        self.bc_type2 = param["Boundary"][self.Node2]

        def inlet(x):
            return np.isclose(x[0],0)

        def outlet(x):
            return np.isclose(x[0],1)

        inlet_dofs = locate_dofs_geometrical(self.P, inlet)
        outlet_dofs = locate_dofs_geometrical(self.P, outlet)
        
        if bc_type1 == 1:
            bc1 = dirichletbc(arterial_boundary, inlet_dofs, self.P)
        elif bc_type1 == 2:
            bc1 = dirichletbc(venous_boundary, inlet_dofs, self.P)
        else:
            bc1 = calculate_junction()

        if bc_type2 == 1:
            bc2 = dirichletbc(arterial_boundary, outlet_dofs, self.P)
        elif bc_type2 == 2:
            bc2 = dirichletbc(venous_boundary, outlet_dofs, self.P)
        else:
            bc2 = calculate_junction()

        bcs = [bc1, bc2]
        return bcs

class Network(object):
    '''
    This class is to define the network of 1D segments connecting the nodes

    Arguments
    ------------

    Node1 : int
        An integer value identifying the NodeTag of the first node in the segment

    Node2 : int
        An integer value identifying the NodeTag of the second node in the segment

    Radius : float
        The radius value of this specific vessel segment

    CurveVector : [float, float, float]
        A vector in 3D space which indicates the direction of curvature of the vessel

    CurveValue : float
        A value indicating the degree of curvature of the vessel

    VesselTag : int
        An integer value identifying which vessel this is specifically
    '''




