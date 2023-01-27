from classes.GeometryClasses import Tree, Segment, Node, Junction
import json
import numpy as np
from petsc4py import PETSc
from geometry_helper.geometry import vessel_area, segment_length, inlet, outlet
from haemodynamics import BloodflowHelper
from dolfinx.mesh import create_interval
from dolfinx import fem
from dolfinx.fem import Constant, Function, FunctionSpace, assemble_scalar, dirichletbc, form, locate_dofs_topological, locate_dofs_geometrical
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, create_vector, set_bc
from dolfinx.io import XDMFFile
from ufl import (FacetNormal, FiniteElement, Identity,TestFunction, TrialFunction, VectorElement, Measure, TestFunctions, TrialFunctions,
                 div, dot, ds, dx, inner, lhs, nabla_grad, rhs, sym, grad, SpatialCoordinate, transpose, rank)
from dolfinx.mesh import (CellType, GhostMode, meshtags, locate_entities, locate_entities_boundary)
from mpi4py import MPI
from petsc4py import PETSc
from mpi4py import MPI
from haemodynamics.BloodflowHelper import haematocrit_distribution_function

class FenicsHandler1D(Tree):
    """
    A class used to handle the Fenics implementation for the generation of segment specific submatricies.

    ----------
    Class Attributes
    ----------
    None

    ----------
    Instance Attributes
    ----------
    pressure_inlet : int
        An integer stating the pressure boundary condition at the inlet

    pressure_outlet : int
        An integer stating the pressure boundary condition at the inlet

    haematocrit_inlet: int
        An integer stating the Haematocrit boundary condition at the inlet

    __OXYGEN_BOUNDARIES: ---
        --- stating the Oxygen boundary condition

    num_cells : int
        An integer defining the number of elements used to generate the submatrix for each segment    

    ----------
    Class Methods
    ----------  
    load_config(filename)
        Returns a class instance from file

    ----------
    Instance Methods
    ----------  
    save_config(filename)
        Saves a class instance to file

    haemodynamic_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], h_solution_partial)
        Returns a segment specific submatrix and subvector for the haemodynamics (Pressure and Velocity)

    haematocrit_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], u_solution_partial)
        Returns a segment specific submatrix and subvector for the Haematocrit dynamics

    oxygen_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], h_solution_partial, u_solution_partial)
        Returns a segment specific submatrix and subvector for the Oxygen dymanics
    """

    def __init__(self, p_inlet, p_outlet, h_inlet, num_cells = 1):
        self.pressure_inlet = p_inlet
        self.pressure_outlet = p_outlet
        self.haematocrit_inlet = h_inlet
        self.num_cells = num_cells

    @classmethod
    def load_config(cls, filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls(data["pressure_inlet"],data["pressure_outlet"],data["haematocrity_inlet"],data["num_cells"])

    def save_config(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.__dict__, f)

    def hameodynamic_submatrix(self, segment_id, tree, h_solution=0.45):

        length = tree.segment_dict[segment_id].length()
        mesh = create_interval(MPI.COMM_WORLD,self.num_cells,[0, length])

        p_element = FiniteElement("CG", mesh.ufl_cell(), 1)
        v_element = VectorElement("CG", mesh.ufl_cell(), 2)

        inlet_pressure = PETSc.ScalarType(self.pressure_inlet)
        outlet_pressure = PETSc.ScalarType(self.pressure_outlet)
        R = tree.segment_dict[segment_id].radius()
        mu_v = BloodflowHelper.pries_viscosity(h_solution, R)

        # Establish Function Spaces
        P = FunctionSpace(mesh, p_element)
        V = FunctionSpace(mesh, v_element)

        # Establish Trial and Test functions
        u = TrialFunction(V)
        v = TestFunction(V)
        p = TrialFunction(P)
        q = TestFunction(P)

        # Locate the mesh facets associated with the inlet and outlet boundaries
        fdim = mesh.topology.dim - 1
        inlet_facets = locate_entities_boundary(mesh, fdim, inlet)
        outlet_facets = locate_entities_boundary(mesh, fdim, outlet)

        # Create boundary conditions associated with the inlet and outlet boundaries
        inlet_dofs = locate_dofs_topological(P, fdim, inlet_facets)
        bc_inlet = dirichletbc(inlet_pressure, inlet_dofs, P)

        outlet_dofs = locate_dofs_topological(P, fdim, outlet_facets)
        bc_outlet = dirichletbc(outlet_pressure, outlet_dofs, P)

        #bcp = [bc_inlet,bc_outlet]

        # Mark and tag the inlet and outlet facets
        marked_facets = np.hstack([inlet_facets, outlet_facets])
        marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
        sorted_facets = np.argsort(marked_facets)
        facet_tag = meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
        facet_tag.name = "Facet tag"

        # Create an integration measure associated with specific boundaries
        ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)

        # Construct the block components of the Matrix in the linear system
        a_uv = inner(float(-2 * (mu_v/(R*R)) * -4) * vessel_area(R) * u, v) * dx
        a_pv = - inner(p * (vessel_area(R)), div(v)) * dx
        a_uq = inner(vessel_area(R)* div(u), q) * dx
        a_pq = inner(Constant(mesh, PETSc.ScalarType(0)) * p, q) * dx

        # Construct the block components of the Vector in the linear system
        flux_in = Constant(mesh, [inlet_pressure * vessel_area(R)])
        flux_out = Constant(mesh, [outlet_pressure * vessel_area(R)])

        b_u = inner(Constant(mesh, [PETSc.ScalarType(0)]), v) * dx

        if tree.node_dict[tree.segment_dict[segment_id].node_1_id].node_type() == 'Inlet':
            b_u += inner(flux_in, v) * ds(1)
            #bcp.append(bc_inlet)

        if tree.node_dict[tree.segment_dict[segment_id].node_2_id].node_type() == 'Outlet':
            b_u += -inner(flux_out, v) * ds(2)
            #bcp.append(bc_inlet)

        b_p = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx

        # Build the matrix and vector
        a_mat = form([[a_uv,a_pv],[a_uq,a_pq]])
        b_vec = form([b_u,b_p])

        # Assemble the matrix in memory
        #A = fem.petsc.assemble_matrix_block(a_mat, bcs=bcp)
        A = fem.petsc.assemble_matrix_block(a_mat)
        A.assemble()

        # Assemble the vector in memory 
        #b = fem.petsc.assemble_vector_block(b_vec, a_mat, bcs=bcp)
        b = fem.petsc.assemble_vector_block(b_vec, a_mat)

        x = A.createVecLeft()

        ux = Function(V)
        px = Function(P)

        return A, b, ux, px, x

    def haematocrit_submatrix(self, segment_id, tree, u_results):
        # Esablish the elements, function spaces, and functions for Haematocrit
        length = tree.segment_dict[segment_id].length()
        mesh = create_interval(MPI.COMM_WORLD,self.num_cells,[0, length])
        h_element = FiniteElement("CG", mesh.ufl_cell(), 2)
        H = FunctionSpace(mesh, h_element)
        h = TrialFunction(H)
        h_prime = TestFunction(H)
        h_output = Function(H)
        H_in = PETSc.ScalarType(self.haematocrit_inlet)
        R = tree.segment_dict[segment_id].radius()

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
        if tree.node_dict[tree.segment_dict[segment_id].node_2_id].node_type() == 'Outlet':
            Oh = inner(vessel_area(R) * u_results[0] * h, h_prime) * ds(2)
            Bh = Bh + Oh
            

        # Create the components of the Vector haematocrit calculation
        Fh = inner(Constant(mesh, PETSc.ScalarType(0)), h_prime) * dx
        if tree.node_dict[tree.segment_dict[segment_id].node_1_id].node_type() == 'Inlet':
            Fh += inner(vessel_area(R) * u_results[0] * H_in, h_prime) * ds(1)
        

        # Build the matrix and vector
        a_h = form(Bh)
        L_h = Fh

        # Assemble the matrix in memory
        A_h = fem.petsc.assemble_matrix(a_h)
        A_h.assemble()

        # Assemble the vector in memory
        b_h = fem.petsc.assemble_vector(form(L_h))

        x = A_h.createVecLeft()

        hx = Function(H)

        return A_h, b_h, hx, x



    

class MatrixHandler1D(Tree):
    """
    A class used to handle the PETSc Matrix assemble processes.

    ----------
    Class Attributes
    ----------
    __INTIAL_GUESS_VALUES: dict
        A set of values associated with the initial solution guesses

    ----------
    Instance Attributes
    ----------
    submatrix_A_list: list of matricies
        A list of interaction submatricies generated by the Fenics Handler

    subvector_x_list: list of vectors
        A list of solution subvectors produced by the initial guess or the Solver Handler

    subvector_b_list: list of vectors
        A list of forcing subvectors generated by the Fenics Handler

    block_size : int
        An integer recording the size of the block associated with the problem being solved

    num_blocks : int
        An integer recording the number of blocks in the system.

    fenics_handler : object
        An object containing a class instance of the FenicsHandler1D class

    matrix_type : string
        A string indicating whether the handler is for Haemodynamics, Haematocrit, or Oxygen

    ----------
    Class Methods
    ----------  
    increment_count(amount=0)
        Adds or subtracts from the __SUBMATRIX_COUNT Attribute

    ----------
    Instance Methods
    ----------  
    load_matrix(filename)
        Returns a class instance from file
    
    save_matrix(filename)
        Saves a class instance to file

    call_fenics_for_each_segment(tree)
        Populates the submatrix_A_list and subvector_b_list 


    decompose_solution(vector: x)
        Breaks down the full vector x into the segement specific list of subvectors of x

    full_matrix_size()
        Returns the size of the full matrix A
    
    full_vector_size()
        Returns the length of the full vector b

    build_matrix()
        Returns the full matrix A, as assembled from the submatricies

    build_vector()
        Returns the full vector b, as assembled from the submatricies

    """

    def __init__(self, tree, type, fenics_handler, load=False):
        
        if type == "Haemodynamic":
            self.block_size = 5
        elif type == "Haematocrit":
            self.block_size = 3
        elif type == "Oxygen":
            self.block_size = 3
        else:
            raise ValueError("The 'type' input must be one of the following strings 'Haemodynamic', 'Haematocrit', 'Oxygen'")
        
        self.matrix_type = type
        self.num_blocks = tree.count_segments()
        self.submatrix_A_dict = {}
        self.subvector_x_dict = {}
        self.subvector_b_dict = {}
        self.function_spaces = {}
        self.fenics_handler = fenics_handler

    def make_empty_block(self):
        block = PETSc.Mat().create(comm=MPI.COMM_WORLD)
        block.setSizes(((None, self.block_size), (None, self.block_size)))
        block.setType('seqaij')
        block.setFromOptions()
        block.setUp()
        block.assemble()
        return block

    def make_empty_mat(self):
        empty = self.make_empty_block()
        nest_list_columns = []
        for i in range(self.num_blocks):
            nest_list_columns.append(empty)

        nest_list = []
        for i in range(self.num_blocks):
            nest_list.append(nest_list_columns)

        return nest_list

    def call_fenics_for_each_segment(self, tree, solution = None):
        for keys in tree.segment_dict.keys():
            if self.type == "Haemodynamic":
                if solution == None:
                    A, b, ux, px, x = self.fenics_handler.haemodynamic_submatrix(keys, tree)
                else:
                    A, b, ux, px, x = self.fenics_handler.haemodynamic_submatrix(keys, tree, solution)
                self.submatrix_A_dict.update({keys:A})
                self.subvector_b_dict.update({keys:b})
                self.subvector_x_dict.update({keys:x})
                self.function_spaces.update({keys,[ux,px]})
            if self.type == "Haematocrit":
                if solution == None:
                    raise ValueError("The haematocrit submatricies require a velocity solution")
                else:
                    A, b, hx, x = self.fenics_handler.haematocrit_submatrix(keys, tree, solution)
                self.submatrix_A_dict.update({keys:A})
                self.subvector_b_dict.update({keys:b})
                self.subvector_x_dict.update({keys:x})
                self.function_spaces.update({keys,hx})

    def full_matrix_size(self, verbose=False):
        m = self.block_size * len(self.num_blocks)
        if verbose == True:
            print("The full Matrix will have a size of ", m, "by ", m)
        return [m,m]

    def full_vector_size(self, verbose=False):
        m = self.block_size * len(self.num_blocks)
        if verbose == True:
            print("The full Vector will have a length of ", m)
        return m

    def build_matrix(self):
        size = self.full_matrix_size()
        A = PETSc.Mat().create()
        A.setSizes(size)
        A.setFromOptions()
        A.setUp()
        for keys in self.submatrix_A_dict.keys():
            for il in range(size[0]):
                for jl in range(size[1]):
                    A.setValue(il+size[0]*keys, jl+size[1]*keys, self.submatrix_A_dict[keys].getValue(il,jl))

        A.assemble()

        return A

    def build_vector(self):
        vec_list = None * self.num_blocks
        for keys in self.subvector_b_dict.keys():
            vec_list[keys] = self.subvector_b_dict[keys]
        
        b = PETSc.Vec()
        b.createNest(vec_list,comm=MPI.COMM_WORLD)
        b.assemble()
        for vec_sub in b.getNestSubVecs():
            vec_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

        return b



class ConstraintMatrixHandler1D(Tree):
    """
    A class used to handle the generation of the degree of freedom constraint matrix P.

    ----------
    Class Attributes
    ----------
    None

    ----------
    Instance Attributes
    ----------
    constraint_matrix_P: Matrix

    ----------
    Class Methods
    ----------  
    None

    ----------
    Instance Methods
    ----------  
    from_file(filepath)
        Returns class instance from file

    save_file(filepath)
        Saves class instance to file

    generate_constraint_matrix()
        Use information about the size of the full matrix A and the junctions 
        to construct a matrix which constrains the appropriate degrees of freedom

    """

    def __init__(self, tree, type):
        self.num_junctions = tree.count_junctions()
        self.num_blocks = tree.count_segments()
        if type == "Haemodynamic":
            self.block_size = 5
        elif type == "Haematocrit":
            self.block_size = 3
        elif type == "Oxygen":
            self.block_size = 3
        else:
            raise ValueError("The 'type' input must be one of the following strings 'Haemodynamic', 'Haematocrit', 'Oxygen'")
        self.type = type

    def build_constraint_matrix():
        P = PETSc.Mat().create()
        return P
    
class MatrixSolver1D():
    """
    A class used to solve the problem: Pt A P xr = Pt b. 
    To obtain the solution vector: x = P xr.

    ----------
    Class Attributes
    ----------
    None

    ----------
    Instance Attributes
    ----------
    constraint_matrix_P: Matrix

    matrix_A: Matrix

    vector_b: Vector

    solution_x : Vector

    ----------
    Class Methods
    ----------  
    None
    
    ----------
    Instance Methods
    ----------  
    solve(verbose = False)
        Returns a solution vector x

    """    
