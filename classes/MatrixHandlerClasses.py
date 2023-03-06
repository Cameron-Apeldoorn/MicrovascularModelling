from cmath import nan
from classes.GeometryClasses import TissueHandler, Tree, Segment, Node, Junction, Tissue
import json
import numpy as np
from petsc4py import PETSc
from haemodynamics import BloodflowHelper
from dolfinx.mesh import create_interval, create_box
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
from scipy.special import logit, expit
import pyvista as pv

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
        #self.o2_inlet = o2_inlet
        #self.o2_outlet = o2_outlet
        self.num_cells = num_cells

    @staticmethod
    def inlet(x):
        return np.isclose(x[0],0)

    @staticmethod
    def outlet(x):
        return np.isclose(x[0], np.amax(x[0]))

    @classmethod
    def load_config(cls, filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls(data["pressure_inlet"],data["pressure_outlet"],data["haematocrit_inlet"],data["num_cells"])

    def save_config(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.__dict__, f)

    def haemodynamic_submatrix(self, segment_id, tree, h_solution=0.45, mesh = None):
        if mesh == None:
            length = tree.length(segment_id)
            mesh = create_interval(MPI.COMM_WORLD,self.num_cells,[0, length])
            

        p_element = FiniteElement("CG", mesh.ufl_cell(), 1)
        v_element = VectorElement("CG", mesh.ufl_cell(), 2)

        inlet_pressure = PETSc.ScalarType(self.pressure_inlet)
        outlet_pressure = PETSc.ScalarType(self.pressure_outlet)
        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()
        mu_v = BloodflowHelper.pries_viscosity(h_solution, R*1e6) * 1e-3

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
        inlet_facets = locate_entities_boundary(mesh, fdim, self.inlet)
        outlet_facets = locate_entities_boundary(mesh, fdim, self.outlet)

        # Create boundary conditions associated with the inlet and outlet boundaries
        inlet_dofs = locate_dofs_topological(P, fdim, inlet_facets)
        #bc_inlet = dirichletbc(inlet_pressure, inlet_dofs, P)

        outlet_dofs = locate_dofs_topological(P, fdim, outlet_facets)
        #bc_outlet = dirichletbc(outlet_pressure, outlet_dofs, P)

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
        a_uv = inner(float(-2 * (mu_v/(R*R)) * -4) * area * u, v) * dx
        a_pv = - inner(p * (area), div(v)) * dx
        a_uq = inner(area* div(u), q) * dx
        a_pq = inner(Constant(mesh, PETSc.ScalarType(0)) * p, q) * dx

        # Construct the block components of the Vector in the linear system
        flux_in = Constant(mesh, [inlet_pressure * area])
        flux_out = Constant(mesh, [outlet_pressure * area])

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

        return A, b, ux, px, mesh, x

    def haematocrit_submatrix(self, segment_id, tree, u_results, mesh):
        # Esablish the elements, function spaces, and functions for Haematocrit
        h_element = FiniteElement("CG", mesh.ufl_cell(), 2)
        H = FunctionSpace(mesh, h_element)
        h = TrialFunction(H)
        h_prime = TestFunction(H)
        H_in = PETSc.ScalarType(self.haematocrit_inlet)
        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()

        # Locate the mesh facets associated with the inlet and outlet boundaries
        fdim = mesh.topology.dim - 1
        inlet_facets = locate_entities_boundary(mesh, fdim, self.inlet)
        outlet_facets = locate_entities_boundary(mesh, fdim, self.outlet)

        # Mark and tag the inlet and outlet facets
        marked_facets = np.hstack([inlet_facets, outlet_facets])
        marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
        sorted_facets = np.argsort(marked_facets)
        facet_tag = meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
        facet_tag.name = "Facet tag"

        # Create an integration measure associated with specific boundaries
        ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)

        # Create the components of the Matrix haematocrit calculation
        Bh = inner(area * u_results * h, grad(h_prime)) * dx
        if tree.node_dict[tree.segment_dict[segment_id].node_2_id].node_type() == 'Outlet':
            Oh = inner(area * u_results[0] * h, h_prime) * ds(2)
            Bh = Bh + Oh
            

        # Create the components of the Vector haematocrit calculation
        Fh = inner(Constant(mesh, PETSc.ScalarType(0)), h_prime) * dx
        if tree.node_dict[tree.segment_dict[segment_id].node_1_id].node_type() == 'Inlet':
            Fh += inner(area * u_results[0] * H_in, h_prime) * ds(1)
        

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

    def oxygen_submatrix(self, segment_id, tree, u_results, h_results, mesh, o_results = None):
        # Esablish the elements, function spaces, and functions for Oxygen
        o_element = FiniteElement("CG", mesh.ufl_cell(), 1)
        O = FunctionSpace(mesh, o_element)
        o = TrialFunction(O)
        o_prime = TestFunction(O)
        #o_output = Function(O)

        # Establish parameters specific to the oxygen system
        diffusivity_O2_v = float(2.18e-9)
        kappa1 = PETSc.ScalarType(0.5)
        solubility_O2 =3.1e-5
        half_saturation = 38
        hill_exponent = 3
        kappa2 = PETSc.ScalarType((solubility_O2 * half_saturation)**hill_exponent)
        P_O2_in = 50
        C_O2_in = solubility_O2 * P_O2_in
        betav = PETSc.ScalarType(0)
        P_O2_out = 35
        o_outlet = PETSc.ScalarType(P_O2_out * solubility_O2)
        h_results = h_results.x.array[0]
        #u_results = u_results.x.array

        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()
        o_k = Function(O)

        if o_results == None:
            def o_initial(x):
                return 0 * x[0] #+ C_O2_in
            # Establish the initial value of the previous iteration variable
            o_k = Function(O)
            o_k.interpolate(o_initial)
        else:
            o_k = o_results
            
        # print("velocity_input =", u_results.x.array)
        # print("haematocrit_input =", h_results.x.array)
        # print("oxygen_input =", o_k.x.array)


        # Locate the mesh facets associated with the inlet and outlet boundaries
        fdim = mesh.topology.dim - 1
        inlet_facets = locate_entities_boundary(mesh, fdim, self.inlet)
        outlet_facets = locate_entities_boundary(mesh, fdim, self.outlet)

        inlet_dofs = locate_dofs_topological(O, fdim, inlet_facets)

        # Mark and tag the inlet and outlet facets
        marked_facets = np.hstack([inlet_facets, outlet_facets])
        marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
        sorted_facets = np.argsort(marked_facets)
        facet_tag = meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
        facet_tag.name = "Facet tag"

        # Create an integration measure associated with specific boundaries
        ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)

        def modify_velocity(Ck):
            return (kappa1 * h_results * ((Ck**(hill_exponent-1))/((Ck**hill_exponent) + kappa2)))

        def grad_modify (Ck):
            grad_1 = (grad(u_results[0]) * (1 + modify_velocity(Ck)))[0]
            #print(rank(grad_1))
            #grad_2 = u_results[0] * kappa1 * grad(h_results)[0] * ((Ck**(hill_exponent-1))/((Ck**hill_exponent) + kappa2))
            #print(rank(grad_2))
            f = (Ck**(hill_exponent-1))
            g = ((Ck**hill_exponent) + kappa2)
            grad_f_over_g = (-f * grad(g)+ g * grad(f))/(g*g)

            grad_3 = (u_results[0] * kappa1 * h_results * grad_f_over_g)[0] #((-Ck**4 + kappa2*Ck)/(Ck**3 + kappa2)**2)
            #grad_3 = u_results[0] * kappa1 * h_results * ((-Ck**4 + 2*kappa2*Ck)/(Ck**3 + kappa2)**2)
            #print(rank(grad_3))
            #print(str(grad_1 + grad_2 + grad_3))
            #print((grad_1 + grad_2 + grad_3))
            return grad_1 + grad_3


        """ 
        print("kappa1 =", kappa1, "H =", h_results.x.array[0])
        print("numerator =", o_k.x.array[0]**(hill_exponent-1))
        print("denominator =", (o_k.x.array[0]**hill_exponent + kappa2))
        print("denominator 1 =", o_k.x.array[0]**hill_exponent, "denominator 2 =", kappa2)

        print("modify_velocity = ",kappa1 * h_results.x.array[0] * ((o_k.x.array[0]**(hill_exponent-1))/(o_k.x.array[0]**hill_exponent + kappa2)))
        """
        
        Dov = inner(area * diffusivity_O2_v * grad(o)[0], grad(o_prime)[0]) * dx

        Aov = inner(area * u_results[0] * (1 + modify_velocity(o_k)) * grad(o)[0], o_prime) * dx

        Aov += inner(area * grad_modify(o_k) * o, o_prime) * dx
        #Aov += inner(area * grad(u_results[0] * (1 + modify_velocity(o_k)))[0] * o, o_prime) * dx
        

        # Aov_free = inner(area * u_results[0] * (1) * grad(o)[0], o_prime) * dx
        # Aov_bound = inner(area * u_results[0] * (modify_velocity(o_k)) * grad(o)[0], o_prime) * dx
        # Aov_free += inner(area * grad(u_results[0] * (1))[0] * o, o_prime) * dx
        # Aov_bound += inner(area * grad(u_results[0] * (modify_velocity(o_k)))[0] * o, o_prime) * dx

        # Aov = Aov_free + Aov_bound
        Fov = inner(Constant(mesh, PETSc.ScalarType(0)), o_prime) * dx 

        if tree.node_dict[tree.segment_dict[segment_id].node_2_id].node_type() == 'Outlet':
            Aov += inner(area * betav * o, o_prime) * ds(2) 
            Fov += - inner(area * betav * o_outlet, o_prime) * ds(2) 

        a_o = form(Dov + Aov)
        L_o = Fov            
        b_o = fem.petsc.assemble_vector(form(L_o))

        if tree.node_dict[tree.segment_dict[segment_id].node_1_id].node_type() == 'Inlet':
            # bc_O2_inlet = dirichletbc(C_O2_in, inlet_dofs, O)
            # bcsO2 = [bc_O2_inlet]
            # A_o = fem.petsc.assemble_matrix(a_o, bcs = bcsO2, diagonal = 1.0e-12)
            # fem.petsc.apply_lifting(b_o, [a_o], bcs=[bcsO2])
            # b_o.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            # fem.petsc.set_bc(b_o, bcsO2, scale = 1.0e-12)
            # A_o.assemble()

            A_o = fem.petsc.assemble_matrix(a_o)
            A_o.assemble()
            A_o.zeroRows([0], diag = 1.0e-12)
            b_o[0] = C_O2_in*1.0e-12

        else:
            A_o = fem.petsc.assemble_matrix(a_o)
            A_o.assemble()
            

        #A_o.assemble()
        x = A_o.createVecLeft()

        ox = Function(O)

        return A_o, b_o, o_k, x


    def __str__(self):
        return f"""
        Fenics Settings:
          Inlet Pressure: {self.pressure_inlet}
          Outlet Pressure: {self.pressure_outlet}
          Inlet Haematocrit: {self.haematocrit_inlet}
          Cells per segment: {self.num_cells}
        """ 

    

class MatrixHandler1D(Tree):
    """
    A class used to handle the PETSc Matrix assemble processes for the 1D geometry.

    ----------
    Class Attributes
    ----------
    __INTIAL_GUESS_VALUES: dict
        A set of values associated with the initial solution guesses

    ----------
    Instance Attributes
    ----------
    tree : object
        An object containing the tree geometry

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

    full_matrix_size()
        Returns the size of the full matrix A
    
    full_vector_size()
        Returns the length of the full vector b

    build_matrix()
        Returns the full matrix A, as assembled from the submatricies

    build_vector()
        Returns the full vector b, as assembled from the submatricies

    build_constraint_matrix()
        Use information about the size of the full matrix A and the junctions 
        to construct a matrix which constrains the appropriate degrees of freedom

    feedback_solution()
        Updates the solution information based on the vector x produced by the solver

    set_matrix_type()
        Sets the matrix type variable to the specified type

    visualize_pressure()
        Plots the pressure along the tree geometry

    visualize_velocity()
        Plots the velocity along the tree geometry

    visualize_haematocrit()
        Plots the haematocrit along the tree geometry

    visualize_oxygen()
        Plots the oxygen along the tree geometry

    visualize_all()
        Plots the pressure, velocity, haematocrit, and oxygen along the tree geometry

    """



    def __init__(self, tree, matrix_type, fenics_handler):
        self.fenics_handler = fenics_handler
        self.set_matrix_type(matrix_type)
        
        self.tree = tree
        self.num_blocks = tree.count_segments()
        self.submatrix_A_dict = {}
        self.x_dict = {}
        self.subvector_b_dict = {}
        self.function_spaces = {}
        self.mesh_dict = {}
        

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

    def call_fenics_for_each_segment(self):
        for keys in self.tree.segment_dict.keys():
            if self.matrix_type == "Haemodynamic":
                if "hx" in self.function_spaces.values():
                    A, b, ux, px, mesh, x = self.fenics_handler.haemodynamic_submatrix(keys, self.tree,\
                         self.function_spaces[keys]["hx"], self.mesh_dict[keys])
                else:
                    A, b, ux, px, mesh, x = self.fenics_handler.haemodynamic_submatrix(keys, self.tree)

                self.submatrix_A_dict.update({keys:A})
                self.subvector_b_dict.update({keys:b})
                self.function_spaces.update({keys:{"ux":ux,"px":px}})
                self.mesh_dict.update({keys:mesh})

            if self.matrix_type == "Haematocrit":
                if "ux" in self.function_spaces[keys]:
                    A, b, hx, x = self.fenics_handler.haematocrit_submatrix(keys, self.tree, self.function_spaces[keys]["ux"],\
                         self.mesh_dict[keys])
                else:
                    raise ValueError("The haematocrit submatricies require a velocity solution")

                self.submatrix_A_dict.update({keys:A})
                self.subvector_b_dict.update({keys:b})
                self.function_spaces[keys].update({"hx":hx})

            if self.matrix_type == "Oxygen":
                if "ox" in self.function_spaces[keys]:
                    A, b, ox, x = self.fenics_handler.oxygen_submatrix(keys, self.tree, self.function_spaces[keys]["ux"],\
                         self.function_spaces[keys]["hx"], self.mesh_dict[keys], self.function_spaces[keys]["ox"])
                else:
                    A, b, ox, x = self.fenics_handler.oxygen_submatrix(keys, self.tree, self.function_spaces[keys]["ux"],\
                         self.function_spaces[keys]["hx"], self.mesh_dict[keys])

                self.submatrix_A_dict.update({keys:A})
                self.subvector_b_dict.update({keys:b})
                self.function_spaces[keys].update({"ox":ox})

    def full_matrix_size(self, verbose=False):
        m = self.block_size * self.num_blocks
        if verbose == True:
            print("The full Matrix will have a size of ", m, "by ", m)
        return [m,m]

    def full_vector_size(self, verbose=False):
        m = self.block_size * self.num_blocks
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
            for il in range(self.block_size):
                for jl in range(self.block_size):
                    A.setValue(il+self.block_size*keys, jl+self.block_size*keys, self.submatrix_A_dict[keys].getValue(il,jl))

        A.assemble()

        return A

    def build_forcing_vector(self):
        vec_list = [None] * self.num_blocks
        for keys in self.subvector_b_dict.keys():
            vec_list[keys] = self.subvector_b_dict[keys]
        
        b = PETSc.Vec()
        b.createNest(vec_list,comm=MPI.COMM_WORLD)
        b.assemble()
        for vec_sub in b.getNestSubVecs():
            vec_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

        return b

    @staticmethod
    def haematocrit_distribution_function(tree, function_spaces, seg_1, seg_2, seg_3, block_size):
        r_parent  = tree.segment_dict[seg_1].radius * 10**6
        r_alpha = tree.segment_dict[seg_2].radius * 10**6
        r_beta = tree.segment_dict[seg_3].radius * 10**6

        u_parent = function_spaces[seg_1]["ux"].x.array[block_size-2]#u_results[5*seg_1+1]
        u_alpha = function_spaces[seg_2]["ux"].x.array[0]#u_results[5*seg_2+0]
        u_beta = function_spaces[seg_3]["ux"].x.array[0]#u_results[5*seg_3+0]
        
        H_parent =  function_spaces[seg_1]["hx"].x.array[0]#h_results[3*seg_1+0]

        scale_parent = (1-H_parent) / (2*r_parent)
        A = -13.29*((((2*r_alpha)**2 / (2*r_beta)**2) - 1) / (((2*r_alpha)**2 / (2*r_beta)**2) + 1) ) * scale_parent
        B = 1 + 6.98 * scale_parent
        X0 = 0.964 * scale_parent

        q_parent = tree.segment_dict[seg_1].area() * u_parent
        q_alpha = tree.segment_dict[seg_2].area() * u_alpha
        q_beta = tree.segment_dict[seg_3].area() * u_beta

        step_1 = (q_alpha/q_parent - X0) / (1 - 2*X0)
        step_2 = A + B * logit(step_1)
        step_3 = expit(step_2)

        frac_alpha = step_3 * q_parent / q_alpha
        frac_beta = (1-step_3) * q_parent / q_beta
        return frac_alpha, frac_beta

    @staticmethod
    def oxygen_distribution_function(tree, function_spaces, seg_1, seg_2, seg_3):
        a_parent  = tree.segment_dict[seg_1].area()
        a_alpha = tree.segment_dict[seg_2].area()
        a_beta = tree.segment_dict[seg_3].area()

        u_parent = function_spaces[seg_1]["ux"].x.array[-2]#u_results[5*seg_1+1]
        u_alpha = function_spaces[seg_2]["ux"].x.array[0]#u_results[5*seg_2+0]
        u_beta = function_spaces[seg_3]["ux"].x.array[0]#u_results[5*seg_3+0]
        
        H_parent =  function_spaces[seg_1]["hx"].x.array[-2]
        H_alpha =  function_spaces[seg_2]["hx"].x.array[0]
        H_beta =  function_spaces[seg_3]["hx"].x.array[0]

        def modify_velocity(Ck,H):
            kappa1 = PETSc.ScalarType(0.5)
            solubility_O2 = 3.1e-5
            half_saturation = 38
            hill_exponent = 3
            kappa2 = PETSc.ScalarType((solubility_O2 * half_saturation)**hill_exponent)
            return (kappa1 * H * ((Ck**(hill_exponent-1))/((Ck**hill_exponent) + kappa2)))

        mass_flow_parent = a_parent * u_parent * (1 + modify_velocity(function_spaces[seg_1]["ox"].x.array[-1],H_parent))
        mass_flow_alpha = a_alpha * u_alpha * (1 + modify_velocity(function_spaces[seg_2]["ox"].x.array[0],H_alpha))
        mass_flow_beta = a_beta * u_beta * (1 + modify_velocity(function_spaces[seg_3]["ox"].x.array[0],H_beta))

        frac_alpha = mass_flow_alpha / mass_flow_parent
        frac_beta = mass_flow_beta / mass_flow_parent

        return frac_alpha, frac_beta

    @staticmethod
    def collumn_correction(row_col_dict):
        key_list = row_col_dict.keys()
        for row, row_info in row_col_dict.items():
            num_cols_to_remove = []
            col_positions = []
            for pos, col in enumerate(row_info["cols"]):
                num_cols_to_remove.append(sum(1 for i in key_list if i < col))
                col_positions.append(row_col_dict[row]["cols"][pos] - num_cols_to_remove[pos])

            row_col_dict[row]["cols"] = col_positions

                
        return row_col_dict

    def build_constraint_matrix(self):
        m = self.block_size * self.num_blocks
        n = m - self.tree.count_junctions() * self.constraints_per_junction

        P = PETSc.Mat().create()
        P.setSizes(((None, m),(None, n)))
        P.setType('seqaij')
        P.setFromOptions()
        P.setUp()

        row_dict = {}

        for key in self.tree.junction_dict:
            seg_1 = self.tree.junction_dict[key].segment_1_id
            seg_2 = self.tree.junction_dict[key].segment_2_id
            seg_3 = self.tree.junction_dict[key].segment_3_id

            if self.matrix_type == "Haemodynamic":
                area_1 = self.tree.segment_dict[seg_1].area()
                area_2 = self.tree.segment_dict[seg_2].area()
                area_3 = self.tree.segment_dict[seg_3].area()
                flux_constraint_row = seg_1*self.block_size + 1*self.sub_block_size-2
                flux_constraint_cols = [seg_2*self.block_size, seg_3*self.block_size]
                flux_constraint_vals = [area_2/area_1, area_3/area_1]
                row_dict.update({flux_constraint_row:{"cols":flux_constraint_cols,"vals":flux_constraint_vals}})

                pressure_constraint_row_1 = seg_2*self.block_size + 2*self.fenics_handler.num_cells + 1
                pressure_constraint_col_1 = [seg_1*self.block_size + 3*self.fenics_handler.num_cells + 1]
                row_dict.update({pressure_constraint_row_1:{"cols":pressure_constraint_col_1,"vals":[1]}})

                pressure_constraint_row_2 = seg_3*self.block_size + 2*self.fenics_handler.num_cells + 1
                pressure_constraint_col_2 = [seg_1*self.block_size + 3*self.fenics_handler.num_cells + 1]
                row_dict.update({pressure_constraint_row_2:{"cols":pressure_constraint_col_2,"vals":[1]}})

            if self.matrix_type == "Haematocrit":
                alpha, beta = self.haematocrit_distribution_function(self.tree, self.function_spaces, seg_1, seg_2, seg_3, self.block_size)

                haematocrit_constraint_row_a = seg_2*self.block_size
                haematocrit_constraint_col_a = [seg_1*self.block_size + 1*self.block_size-2]
                row_dict.update({haematocrit_constraint_row_a:{"cols":haematocrit_constraint_col_a,"vals":[alpha]}})

                haematocrit_constraint_row_b = seg_3*self.block_size
                haematocrit_constraint_col_b = [seg_1*self.block_size + 1*self.block_size-2]
                row_dict.update({haematocrit_constraint_row_b:{"cols":haematocrit_constraint_col_b,"vals":[beta]}})

            if self.matrix_type == "Oxygen":
                oxygen_constraint_row_a = seg_2*self.block_size + 0
                oxygen_constraint_col_a = [seg_1*self.block_size + 1*self.block_size-1]
                row_dict.update({oxygen_constraint_row_a:{"cols":oxygen_constraint_col_a,"vals":[1]}})

                oxygen_constraint_row_b = seg_3*self.block_size + 0
                oxygen_constraint_col_b = [seg_1*self.block_size + 1*self.block_size-1]
                row_dict.update({oxygen_constraint_row_b:{"cols":oxygen_constraint_col_b,"vals":[1]}})

                # alpha, beta = self.oxygen_distribution_function(self.tree, self.function_spaces, seg_1, seg_2, seg_3, self.block_size)
                # oxygen_constraint_row = seg_1*self.block_size + 1*self.sub_block_size-2
                # oxygen_constraint_cols = [seg_2*self.block_size, seg_3*self.block_size]
                # oxygen_constraint_vals = [alpha, beta]
                




        row_dict = self.collumn_correction(row_dict)
        
        col = 0
        for row in range(m):
            if row in row_dict:
                for pos, col_constraint in enumerate(row_dict[row]["cols"]):
                    val = row_dict[row]["vals"][pos]
                    P[row, col_constraint] = val

            else:
                P[row,col] = 1
                col += 1
        
        P.assemble()
        return P


    def lagrange_matrix(self):
        A = self.build_matrix()
        L_rows = PETSc.Mat().create()
        size = self.full_matrix_size()
        extra_rows = self.tree.count_junctions()*(self.constraints_per_junction+1)
        # size_lagrange = [x+extra_rows for x in size]
        # print(size_lagrange)
        L_rows.setSizes([extra_rows,size[0]])
        L_rows.setFromOptions()
        L_rows.setUp()
        for key in self.tree.junction_dict:
            seg_1 = self.tree.junction_dict[key].segment_1_id
            seg_2 = self.tree.junction_dict[key].segment_2_id
            seg_3 = self.tree.junction_dict[key].segment_3_id

            # the first constraint is equivalence between seg_1 and seg_2
            constraint_1_row = key*self.constraints_per_junction + 0
            seg_1_col = seg_1*self.block_size + 1*self.block_size-1
            seg_2_col = seg_2*self.block_size + 0
            seg_3_col = seg_3*self.block_size + 0
            L_rows[constraint_1_row,seg_1_col] = 1
            L_rows[constraint_1_row,seg_2_col] = -1

            # the second constraint is equivalence between seg_1 and seg_3
            constraint_2_row = key*self.constraints_per_junction + 1
            L_rows[constraint_2_row,seg_1_col] = 1
            L_rows[constraint_2_row,seg_3_col] = -1


            # the third constraint is Mass Balance
            constraint_3_row = key*self.constraints_per_junction + 2
            def modify_velocity(Ck,H):
                kappa1 = PETSc.ScalarType(0.5)
                solubility_O2 = 3.1e-5
                half_saturation = 38
                hill_exponent = 3
                kappa2 = PETSc.ScalarType((solubility_O2 * half_saturation)**hill_exponent)
                return (kappa1 * H * ((Ck**(hill_exponent-1))/((Ck**hill_exponent) + kappa2)))
            
            a_1 = self.tree.segment_dict[seg_1].area()
            u_1 = self.function_spaces[seg_1]["ux"].x.array[-2]
            O_1 = self.function_spaces[seg_1]["ox"].x.array[-1]
            H_1 =  self.function_spaces[seg_1]["hx"].x.array[-2]
            L_rows[constraint_3_row,seg_1_col] = a_1 * u_1 * (1 + modify_velocity(O_1, H_1))

            a_2 = self.tree.segment_dict[seg_2].area()
            u_2 = self.function_spaces[seg_2]["ux"].x.array[0]
            O_2 = self.function_spaces[seg_2]["ox"].x.array[0]
            H_2 =  self.function_spaces[seg_2]["hx"].x.array[0]
            L_rows[constraint_3_row,seg_2_col] = -a_2 * u_2 * (1 + modify_velocity(O_2, H_2))

            a_3 = self.tree.segment_dict[seg_3].area()
            u_3 = self.function_spaces[seg_3]["ux"].x.array[0]
            O_3 = self.function_spaces[seg_3]["ox"].x.array[0]
            H_3 =  self.function_spaces[seg_3]["hx"].x.array[0]
            L_rows[constraint_3_row,seg_3_col] = -a_3 * u_3 * (1 + modify_velocity(O_3, H_3))
            

        L_rows.assemble()
        #print("L_rows created")
        #L_rows.view()
        L_cols = PETSc.Mat().create()
        L_cols.setSizes([size[0],extra_rows])
        L_cols.setFromOptions()
        L_cols.setUp()
        L_cols.createTranspose(L_rows)
        L_cols.assemble()
        #print("L_cols created")
        #L_cols.view()

        diag = PETSc.Vec().create()
        diag.setSizes(extra_rows)
        diag.setFromOptions()
        diag.set(1e-10)

        Empty_box = PETSc.Mat().create()
        Empty_box.setSizes([extra_rows,extra_rows])
        Empty_box.setFromOptions()
        Empty_box.setUp()
        Empty_box.setDiagonal(diag)
        Empty_box.assemble()
        

        L = PETSc.Mat().createNest([[A, L_cols], [L_rows, None]])
        #print("Nested Lagrange Matrix created")
        #L.view()


        b = self.build_forcing_vector()
        
        lagrange_vec = PETSc.Vec()
        lagrange_vec.create()
        lagrange_vec.setSizes(extra_rows)
        lagrange_vec.setFromOptions()
        lagrange_vec.set(0)
        lagrange_vec.assemble()

        vec_list = [b,lagrange_vec]

        
        bl = PETSc.Vec()
        bl.createNest(vec_list,comm=MPI.COMM_WORLD)
        bl.assemble()

        #print("Lagrange Forcing Vector created")
        #bl.view()

        return L,bl

    def feedback_solution(self, x):
        self.x_dict.update({self.matrix_type:x})
        if self.matrix_type == "Haemodynamic":
            for keys in self.function_spaces:
                self.function_spaces[keys]["ux"].x.array[:] = x.array_r[self.block_size*keys:self.block_size*keys+self.sub_block_size]
                self.function_spaces[keys]["ux"].x.scatter_forward()
                self.function_spaces[keys]["px"].x.array[:] = x.array_r[self.block_size*keys+self.sub_block_size:self.block_size*keys+self.block_size]
                self.function_spaces[keys]["px"].x.scatter_forward()
        elif self.matrix_type == "Haematocrit":
            for keys in self.function_spaces:
                self.function_spaces[keys]["hx"].x.array[:] = x.array_r[self.block_size*keys:self.block_size*keys+self.block_size]
                self.function_spaces[keys]["hx"].x.scatter_forward()
        elif self.matrix_type == "Oxygen":
            for keys in self.function_spaces:
                self.function_spaces[keys]["ox"].x.array[:] = x.array_r[self.block_size*keys:self.block_size*keys+self.block_size]
                self.function_spaces[keys]["ox"].x.scatter_forward()
                

    def set_matrix_type(self, matrix_type):
        if matrix_type == "Haemodynamic":
            self.sub_block_size = 2 * self.fenics_handler.num_cells + 1
            self.block_size = 3*self.fenics_handler.num_cells + 2
            self.constraints_per_junction = 3
            self.matrix_type = matrix_type
        elif matrix_type == "Haematocrit":
            self.block_size = 2*self.fenics_handler.num_cells + 1
            self.constraints_per_junction = 2
            self.matrix_type = matrix_type
        elif matrix_type == "Oxygen":
            self.block_size = self.fenics_handler.num_cells + 1
            self.constraints_per_junction = 2
            self.matrix_type = matrix_type
        else:
            raise ValueError("The 'matrix_type' input must be one of the following strings 'Haemodynamic', 'Haematocrit', 'Oxygen'")

    def visualize_pressure(self, display = True):
        point_list = []
        for keys in self.tree.node_dict.keys():
            point_list.append(self.tree.node_dict[keys].spatial_location)

        line_connectivity = []
        for keys in self.tree.segment_dict.keys():
            line_connectivity.extend([2, self.tree.segment_dict[keys].node_1_id, self.tree.segment_dict[keys].node_2_id])

        number_of_lines = self.tree.count_segments()

        mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)

        pressure_point_list = [None] * len(point_list)
        for keys in self.tree.segment_dict.keys():
            pressure_point_list[self.tree.segment_dict[keys].node_1_id] = self.function_spaces[keys]["px"].x.array[0]
            pressure_point_list[self.tree.segment_dict[keys].node_2_id] = self.function_spaces[keys]["px"].x.array[self.fenics_handler.num_cells]


        mesh.point_data["Pressure"] = pressure_point_list

        if display:
            plot = pv.Plotter()
            plot.add_mesh(mesh, show_edges=True, line_width=5)
            label_coords = mesh.points + [0, 0, 0]
            point_labels = [f'Node {i}' for i in range(mesh.n_points)]
            plot.add_point_labels(label_coords, point_labels, font_size=25, point_size=20)
            plot.show()

        return mesh

    def visualize_oxygen(self, display = True):
        point_list = []
        for keys in self.tree.node_dict.keys():
            point_list.append(self.tree.node_dict[keys].spatial_location)

        line_connectivity = []
        for keys in self.tree.segment_dict.keys():
            line_connectivity.extend([2, self.tree.segment_dict[keys].node_1_id, self.tree.segment_dict[keys].node_2_id])

        number_of_lines = self.tree.count_segments()

        mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)

        pressure_point_list = [None] * len(point_list)
        for keys in self.tree.segment_dict.keys():
            pressure_point_list[self.tree.segment_dict[keys].node_1_id] = self.function_spaces[keys]["ox"].x.array[0]
            pressure_point_list[self.tree.segment_dict[keys].node_2_id] = self.function_spaces[keys]["ox"].x.array[self.fenics_handler.num_cells]


        mesh.point_data["Oxygen"] = pressure_point_list

        if display:
            plot = pv.Plotter()
            plot.add_mesh(mesh, show_edges=True, line_width=5)
            label_coords = mesh.points + [0, 0, 0]
            point_labels = [f'Node {i}' for i in range(mesh.n_points)]
            plot.add_point_labels(label_coords, point_labels, font_size=25, point_size=20)
            plot.show()

        return mesh
        
    def visualize_velocity(self, display = True):
        point_list = []
        for keys in self.tree.node_dict.keys():
            point_list.append(self.tree.node_dict[keys].spatial_location)

        line_connectivity = []
        point_cell_data = []
        for keys in self.tree.segment_dict.keys():
            line_connectivity.extend([2, self.tree.segment_dict[keys].node_1_id, self.tree.segment_dict[keys].node_2_id])

            cell_point_1 = self.function_spaces[keys]["ux"].x.array[0]
            cell_point_2 = self.function_spaces[keys]["ux"].x.array[self.fenics_handler.num_cells]
            point_cell_data.extend([cell_point_1,cell_point_2])

        number_of_lines = self.tree.count_segments()

        mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
        mesh = mesh.cast_to_unstructured_grid()
        split_cells = mesh.separate_cells()

        split_cells.point_data["Velocity"] = point_cell_data

        if display:
            plot = pv.Plotter()
            plot.add_mesh(split_cells, show_edges=True, line_width=5)
            label_coords = mesh.points + [0, 0, 0]
            point_labels = [f'Node {i}' for i in range(mesh.n_points)]
            plot.add_point_labels(label_coords, point_labels, font_size=25, point_size=20)
            plot.show()

        return split_cells

    def visualize_haematocrit(self, display = True):
        point_list = []
        for keys in self.tree.node_dict.keys():
            point_list.append(self.tree.node_dict[keys].spatial_location)

        line_connectivity = []
        point_cell_data = []
        for keys in self.tree.segment_dict.keys():
            line_connectivity.extend([2, self.tree.segment_dict[keys].node_1_id, self.tree.segment_dict[keys].node_2_id])

            cell_point_1 = self.function_spaces[keys]["hx"].x.array[0]
            cell_point_2 = self.function_spaces[keys]["hx"].x.array[self.block_size-2]
            point_cell_data.extend([cell_point_1,cell_point_2])

        number_of_lines = self.tree.count_segments()

        mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
        mesh = mesh.cast_to_unstructured_grid()
        split_cells = mesh.separate_cells()

        split_cells.point_data["Haematocrit"] = point_cell_data

        if display:
            plot = pv.Plotter()
            plot.add_mesh(split_cells, show_edges=True, line_width=5)
            label_coords = mesh.points + [0, 0, 0]
            point_labels = [f'Node {i}' for i in range(mesh.n_points)]
            plot.add_point_labels(label_coords, point_labels, font_size=25, point_size=20)
            plot.show()

        return split_cells

    def visualize_all(self):
        plotter = pv.Plotter(shape = (2,2))

        plotter.subplot(0,0)
        plotter.add_text("Pressure Plot")
        p_data = self.visualize_pressure(False)
        plotter.add_mesh(p_data, show_edges=True, line_width=5)
        label_coords = p_data.points + [0, 0, 0]
        point_labels = [f'Node {i}' for i in range(p_data.n_points)]
        plotter.add_point_labels(label_coords, point_labels, font_size=15, point_size=10)

        plotter.subplot(0,1)
        plotter.add_text("Velocity Plot")
        v_data = self.visualize_velocity(False)
        plotter.add_mesh(v_data, show_edges=True, line_width=5)
        plotter.add_point_labels(label_coords, point_labels, font_size=15, point_size=10)

        plotter.subplot(1,0)
        plotter.add_text("Haematocrit Plot")
        h_data = self.visualize_haematocrit(False)
        plotter.add_mesh(h_data, show_edges=True, line_width=5)
        plotter.add_point_labels(label_coords, point_labels, font_size=15, point_size=10)

        plotter.subplot(1,1)
        plotter.add_text("Oxygen Plot")
        o_data = self.visualize_oxygen(False)
        plotter.add_mesh(o_data, show_edges=True, line_width=5)
        plotter.add_point_labels(label_coords, point_labels, font_size=15, point_size=10)

        plotter.show()

    def oxygen_summary(self):
        solubility_O2 =3.1e-5
        half_saturation = 38
        hill_exponent = 3
        kappa2 = (solubility_O2 * half_saturation)**hill_exponent

        for keys in self.function_spaces:
            
            H = self.function_spaces[keys]["hx"].x.array[0]

            print("#########################################################")
            print("Free oxygen concentration in segment ", keys, "is:")
            oxygen = self.function_spaces[keys]["ox"].x.array
            print(oxygen)

            print("O2 Partial Pressure (mmHG) in segment ", keys, "is:")
            print(oxygen/solubility_O2)

            print("Bound oxygen concentration in segment ", keys, "is:")
            bound_oxygen = 0.5 * H * (np.power(oxygen,3)/(np.power(oxygen,3) + kappa2))
            print(bound_oxygen)

            print("Total oxygen mass flux in segment ", keys, "is:")
            area = self.tree.segment_dict[keys].area()
            velocity = self.function_spaces[keys]["ux"].x.array[0]
            mass_flux = area * velocity * (oxygen+bound_oxygen)
            print(mass_flux)
            print("#########################################################")


    
class MatrixSolver1D(MatrixHandler1D):
    """
    A class used to solve the problem: Pt A P xr = Pt b. 
    To obtain the solution vector: x = P xr.

    ----------
    Class Attributes
    ----------
    __TOL: int
        A tolerance value indicating the cessation of an iterative solve

    __MAXITER: int
        A limit on the maximum number of iterations that will be performed when doing an iterative solve

    ----------
    Instance Attributes
    ----------
    P: Matrix
        A degree of pfreedom constricting matrix

    A: Matrix
        A matrix containing the information on the equation determined relationships

    b: Vector
        A forcing vector containing external forces acting on the system

    x : Vector
        A solution vector containing the output of the solve or an initial guess

    ----------
    Class Methods
    ----------  
    None
    
    ----------
    Instance Methods
    ----------  
    solve()
        Returns a solution vector x

    picard_solve()
        Returns a solution vector x for the problem after a series of picard iterations

    """    

    __TOL = 1.0E-6        # tolerance
    __MAXITER = 100       # max no of iterations allowed

    def __init__(self, A = None, b = None, P = None, x = None, mat_handler = None):
        if mat_handler != None:
            self._mat_handler = mat_handler
            self.A = self._mat_handler.build_matrix()
            self.b = self._mat_handler.build_forcing_vector()
            self.P = self._mat_handler.build_constraint_matrix()
        else:
            self._mat_handler = None
            if A == None or b == None or P == None:
                raise ValueError("If a MatrixHandler Object is not passed as an argument, A, b, and P must be specified")
            self.A = A
            self.b = b
            self.P = P

        if x != None:
            self.x = x
        else:
            self.x = PETSc.Vec()
            self.x.create()
            self.x.setSizes(self.b.getSize())
            self.x.setFromOptions()
            self.x.set(0)
            self.x.assemble()
        
        self.x_old = PETSc.Vec()
        self.x_old.create()
        self.x_old.setSizes(self.x.getSize())
        self.x_old.setFromOptions()
        self.x_old.set(0)
        self.x_old.assemble()

    def solve(self):
        Ptb = PETSc.Vec()
        Ptb.create()
        Ptb.setSizes(self.P.getSize()[1])
        Ptb.setFromOptions()

        self.P.multTranspose(self.b, Ptb)

        xr = PETSc.Vec()
        xr.create()
        xr.setSizes(self.P.getSize()[1])
        xr.setFromOptions()

        self.P.multTranspose(self.x, xr)

        PtA = self.P.transposeMatMult(self.A)
        PtAP = PtA.matMult(self.P)

        ksp = PETSc.KSP().create(MPI.COMM_WORLD)
        ksp.setOperators(PtAP)
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("superlu_dist")

        ksp.solve(Ptb,xr)
        self.P.mult(xr,self.x)

        #print(self.x)
        return self.x

    def picard_solve(self, verbose = False):
        if self._mat_handler == None:
            raise ValueError("The Matrix solver needs access to an MatrixHandler object to do iterative solving processes")
        
        eps = 100
        iter = 0
        while eps > self.__TOL and iter < self.__MAXITER:
            iter += 1

            self._mat_handler.call_fenics_for_each_segment()
            self.A = self._mat_handler.build_matrix()
            #self.b = self.mat_handler.build_forcing_vector()
            #self.P = self.mat_handler.build_constraint_matrix()

            self.x.copy(self.x_old)
            self.x = self.solve()
            self._mat_handler.feedback_solution(self.x)
            if np.linalg.norm(self.x_old.array_r) == 0:
                eps = 100
            else:
                diff = (self.x.array_r - self.x_old.array_r)/(np.linalg.norm(self.x_old.array_r))
                eps = (np.linalg.norm(diff, ord=np.Inf))
            print('iter=%d: norm=%g' % (iter, eps))
            if verbose:
                self.A.view()
                self.b.view()
                self.P.view()
                self.x.view()
        
        return self.x

    def lagrange_solve(self):
        self._mat_handler.call_fenics_for_each_segment()
        self.A, self.b = self._mat_handler.lagrange_matrix()
        self.x = self.b.duplicate()
        # self.x = PETSc.Vec()
        # self.x.create()
        # self.x.setSizes(self.b.getSize())
        # self.x.setFromOptions()
        # self.x.set(0)
        # self.x.assemble()

        # ksp = PETSc.KSP().create(MPI.COMM_WORLD)
        # ksp.setOperators(self.A)
        # ksp.setType("preonly")
        # ksp.getPC().setType("lu")
        # ksp.getPC().setFactorSolverType("superlu_dist")

        # ksp.solve(self.b,self.x)

        

        ksp = PETSc.KSP().create(MPI.COMM_WORLD)
        ksp.setOperators(self.A)
        nested_IS = self.A.getNestISs()
        #print(nested_IS)
        ksp.setTolerances(rtol=1e-9)
        ksp.setType("minres")

        #ksp.setType("preonly")
        #ksp.getPC().setType("lu")
        #ksp.getPC().setFactorSolverType("superlu_dist")

        # ksp.getPC().setType("fieldsplit")
        # ksp.getPC().setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
        # ksp.getPC().setFieldSplitIS(
        #     ("O2", nested_IS[0][0]),
        #     ("LT", nested_IS[0][1]),
        #     ("L", nested_IS[1][0]))

        # print("Displaying the problem matrix A!!!")
        # self.A.getNestSubMatrix(1, 0).view()
        # print("Displaying the forcing vector b!!!")
        # self.b.view()
        # subksps = ksp.getPC().getFieldSplitSubKSP()
        # subksps[0].setType("preonly")
        # subksps[0].getPC().setType("lu")
        # subksps[0].getPC().setFactorSolverType("superlu_dist")
        # subksps[1].setType("preonly")
        # subksps[1].getPC().setType("jacobi")
        # subksps[2].setType("preonly")
        # subksps[2].getPC().setType("jacobi")
        #subksps[1].getPC().setFactorSolverType("superlu_dist")

        ksp.setFromOptions()
        ksp.solve(self.b,self.x)

        #print(self.x)
        return self.x

    def picard_lagrange(self, verbose=False):
        if self._mat_handler == None:
            raise ValueError("The Matrix solver needs access to an MatrixHandler object to do iterative solving processes")
        self.A, self.b = self._mat_handler.lagrange_matrix()
        self.x_old = self.b.duplicate()
        
        # self.x_old = PETSc.Vec()
        # self.x_old.create()

        # size = self._mat_handler.tree.count_junctions()*self._mat_handler.constraints_per_junction + self._mat_handler.full_vector_size()
        # self.x_old.setSizes(size)
        # self.x_old.setFromOptions()
        # self.x_old.set(0)
        # self.x_old.assemble()



        eps = 1
        iter = 0
        while eps > self.__TOL and iter < self.__MAXITER and eps!=nan:
            iter += 1
            if iter != 1:
                self.x.copy(self.x_old)
            self.x = self.lagrange_solve()
            #self.b = self.mat_handler.build_forcing_vector()
            #self.P = self.mat_handler.build_constraint_matrix()

            
            
            self._mat_handler.feedback_solution(self.x)
            diff = (self.x.array_r - self.x_old.array_r)/(np.linalg.norm(self.x_old.array_r))
            eps = (np.linalg.norm(diff, ord=np.Inf))
            if eps != eps:
                eps = 1000000
            print('iter=%d: norm=%g' % (iter, eps))
            if verbose:
                self.A.getNestSubMatrix(1, 0).view()
                #self.b.view()
                self.x.view()

        # self.A.getNestSubMatrix(0, 0).view()
        # self.b.view()
        # self.x.view()
        return self.x





        

class MatrixHandler3D(Tree, TissueHandler):
    """
    A class used to handle the PETSc Matrix assemble processes for the 3D geometry.

    ----------
    Class Attributes
    ----------
    __INTIAL_GUESS_VALUES: dict
        A set of values associated with the initial solution guesses

    ----------
    Instance Attributes
    ----------
    tree : object
        An object containing the tree geometry

    fenics_handler : object
        An object containing a class instance of the FenicsHandler1D class

    matrix_type : string
        A string indicating whether the handler is for Haemodynamics, Oxygen, or VEGF

    ----------
    Class Methods
    ----------  

    ----------
    Instance Methods
    ----------  
    load_matrix(filename)
        Returns a class instance from file
    
    save_matrix(filename)
        Saves a class instance to file

    call_fenics_for_tissue()
        Populates matrix A for the tissue

    populate_forcing_from_tree(MatrixHandler1D)
        Populates the iteractions between the 1D tree and the 3D tissue

    feedback_solution()
        Updates the solution information based on the vector x produced by the solver

    set_matrix_type()
        Sets the matrix type variable to the specified type

    """
    
    def __init__(self, tree, tissue_handler, matrix_type, fenics_handler):
        
        self.set_matrix_type(matrix_type)
        self.tree = tree
        self.tissue_handler = tissue_handler
        self.fenics_handler = fenics_handler


    def set_matrix_type(self, matrix_type):
        if matrix_type == "Haemodynamic":
            self.matrix_type = matrix_type
        elif matrix_type == "Oxygen":
            self.matrix_type = matrix_type        
        elif matrix_type == "VEGF":
            self.matrix_type = matrix_type
        else:
            raise ValueError("The 'matrix_type' input must be one of the following strings 'Haemodynamic', 'Oxygen', 'VEGF'")

    

class FenicsHandler3D(Tissue,Tree):
    """
    A class used to handle the Fenics implementation for the generation of segment specific submatricies.

    ----------
    Class Attributes
    ----------
    None

    ----------
    Instance Attributes
    ----------
    corner_1 : [int,int,int]
        An array of ints specifying the location of base corner of the 3D tissue mesh

    corner_2 : [int,int,int]
        An array of ints specifying the location of the opposite corner of the 3D tissue mesh

    num_cells : [int,int,int]
        An array of ints specifying the number of cells in each of the XYZ directions in the mesh

    pressure_boundary : int
        An integer stating the pressure boundary condition at the inlet  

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

    def __init__(self, distant_pressure, boundary_conductivity, tissue_hydraulic_conductivity, interstitial_viscosity, wall_hydraulic_conductivity, oncotic_gradient):
        self.distant_pressure = distant_pressure
        self.boundary_conductivity = boundary_conductivity
        self.tissue_hydraulic_conductivity = tissue_hydraulic_conductivity
        self.interstitial_viscosity = interstitial_viscosity
        self.wall_hydraulic_conductivity = wall_hydraulic_conductivity
        self.oncotic_gradient = oncotic_gradient

    @classmethod
    def load_config(cls, filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls(data["distant_pressure"],data["boundary_conductivity"],data["tissue_hydraulic_conductivity"],data["interstitial_viscosity"],data["wall_hydraulic_conductivity"],data["oncotic_gradient"])

    def save_config(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.__dict__, f)

    def _make_mesh(self, tissue):
        return create_box(MPI.COMM_WORLD,[tissue.bottom_corner(), tissue.top_corner()], tissue.num_cells)

    def _walls(self,x):
        x_min = np.isclose(x[0],self.corner_1[0])
        x_max = np.isclose(x[0],self.corner_2[0])
        y_min = np.isclose(x[1],self.corner_1[1])
        y_max = np.isclose(x[1],self.corner_2[1])
        z_min = np.isclose(x[2],self.corner_1[2])
        z_max = np.isclose(x[2],self.corner_2[2])
        condition = [x_min, x_max, y_min, y_max, z_min, z_max]
        return any(condition) 

    # function to find if an evaluation is within a cylinder radiating from a line defined by two points with a radius
    # point is the evaluated location
    # node 1 is the first point on the line
    # node 2 is the second point on the line
    # radius is the radius of the cylinder
    # node 1, node 2, and radius are defined through global variables in the function cylinder_characteristics
    # cylinder characteristics should always be called before in_cylinder is called
    def in_segment(self, x):
        # the cross product of the vectors is used to find the infinite projection of the cylinder along the vector between the nodes

        seg_id = self.current_seg_id
        node_1_pos = self.tree.node_dict[self.tree.segment_dict[seg_id].node_1_id].spatial_position
        node_2_pos = self.tree.node_dict[self.tree.segment_dict[seg_id].node_2_id].spatial_position
        radius = self.tree.segment_dict[seg_id].radius

        distance = np.linalg.norm(np.cross(x - node_1_pos, node_2_pos - node_1_pos, axisa = 0, axisb=0, axisc=0), axis=0) \
                    / np.linalg.norm(node_2_pos - node_1_pos)
        inside = distance <= radius

        # this infinite projection needs to be reduced to only the space of the line between the vessel
        # we do this by calculating the length of the vectors which constitute the triangle of points
        # if the angle x N1 N2 and the angle x N2 N1 are both acute then the point is inside the cylinder space
        line_vector = np.linalg.norm(node_2_pos - node_1_pos, axis = 0)
        point_vector1 = np.linalg.norm(x - node_1_pos, axis = 0)
        point_vector2 = np.linalg.norm(x - node_2_pos, axis = 0)

        acute1 = np.square(point_vector1) <= np.square(line_vector) + np.square(point_vector2)
        acute2 = np.square(point_vector2) <= np.square(line_vector) + np.square(point_vector1)

        both_acute = np.logical_and(acute1,acute2)
        marking = np.logical_and(both_acute, inside)

        return marking

    # function to find if an evaluation is outside of a cylinder radiating from a line defined by two points with a radius
    # point is the evaluated location
    # node 1 is the first point on the line
    # node 2 is the second point on the line
    # radius is the radius of the cylinder
    # node 1, node 2, and radius are defined through global variables in the function cylinder_characteristics
    # cylinder characteristics should always be called before out_cylinder is called
    def out_segment(self, x):
        # the cross product of the vectors is used to find the infinite projection of the cylinder along the vector between the nodes 

        seg_id = self.current_seg_id
        node_1_pos = self.tree.node_dict[self.tree.segment_dict[seg_id].node_1_id].spatial_position
        node_2_pos = self.tree.node_dict[self.tree.segment_dict[seg_id].node_2_id].spatial_position
        radius = self.tree.segment_dict[seg_id].radius

        distance = np.linalg.norm(np.cross(x - node_1_pos, node_2_pos - node_1_pos, axisa = 0, axisb=0, axisc=0), axis=0) \
                    / np.linalg.norm(node_2_pos - node_1_pos)
        outside = distance >= radius

        # this infinite projection needs to be reduced to only the space of the line between the vessel
        # we do this by calculating the length of the vectors which constitute the triangle of points
        # if the angle x N1 N2 and the angle x N2 N1 are both acute then the point is inside the cylinder space
        line_vector = np.linalg.norm(node_2_pos - node_1_pos, axis = 0)
        point_vector1 = np.linalg.norm(x - node_1_pos, axis = 0)
        point_vector2 = np.linalg.norm(x - node_2_pos, axis = 0)

        acute1 = np.square(point_vector1) >= np.square(line_vector) + np.square(point_vector2)
        acute2 = np.square(point_vector2) >= np.square(line_vector) + np.square(point_vector1)

        both_acute = np.logical_or(acute1,acute2)
        marking = np.logical_or(both_acute, outside)

        return marking

    def pressure_velocity_matrix(self, tree, tissue, mat_1d):
        mesh = self._make_mesh(tissue)
        self.tree = tree
        p_element = FiniteElement("CG", mesh.ufl_cell(), 1)
        v_element = FiniteElement("RT", mesh.ufl_cell(), 1)

        P = FunctionSpace(mesh, p_element)
        V = FunctionSpace(mesh, v_element)

        K = {}
        kappa_p = {}
        segment_pressures = {}
        W = P * V
        (p, u) = TrialFunctions(W)
        (q, v) = TestFunctions(W)

        ds = Measure("ds", domain=mesh)

        Ap1 = inner(div(u),q) * dx
        Ap2 = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx
        bp1 = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx

        for keys in tree.segment_dict:
            self.current_seg_id = keys
            K.update({keys:FunctionSpace(mesh, ("DG", 0))})

            vessel_cells = locate_entities(self.mesh, self.mesh.topology.dim, self.in_segment)
            other_cells = locate_entities(self.mesh, self.mesh.topology.dim, self.out_segment)

            kappa_p.update({keys:Function(K[keys])})
            segment_pressures.update({keys:np.average(mat_1d.function_spaces[keys]["px"].x.array)})

            kappa_p[keys].x.array[vessel_cells] = np.full_like(vessel_cells, 1, dtype=PETSc.ScalarType)
            kappa_p[keys].x.array[other_cells] = np.full_like(other_cells, 0, dtype=PETSc.ScalarType)

            Ap2 += inner(kappa_p[keys] * self.wall_hydraulic_conductivity * p,q) * dx

            bp1 += inner(kappa_p[keys] * self.wall_hydraulic_conductivity * segment_pressures[keys],q) * dx
            bp1 += - inner(kappa_p[keys] * self.wall_hydraulic_conductivity * self.oncotic_gradient,q) * dx

        wall_dofs = locate_dofs_geometrical(W, self._walls)

        Au1 = inner(self.interstitial_viscosity/self.tissue_hydraulic_conductivity * u, v) * dx
        Au2 = inner(p, div(v)) * dx

        bu1 = - inner(self.distant_pressure ,v) * ds
        
        a_pv = form(Ap1 + Ap2 + Au1 + Au2)
        L_pv = form(bp1 + bu1)

        # Assemble the matrix in memory
        A = fem.petsc.assemble_matrix(a_pv)
        A.assemble()

        # Assemble the vector in memory 
        b = fem.petsc.assemble_vector(L_pv)

        x = A.createVecLeft()

        uxpx = Function(W)

        return A, b, uxpx, self.mesh, x

    def oxygen_matrix(self):

        oxy_element = FiniteElement("CG", self.mesh.ufl_cell(), 1)
        vegf_element = FiniteElement("CG", self.mesh.ufl_cell(), 1)

        O = FunctionSpace(self.mesh, oxy_element)
        V = FunctionSpace(self.mesh, vegf_element)

        K = FunctionSpace(self.mesh, ("DG", 0))

        o_trial = TrialFunction(O)
        o_test = TestFunction(O)
        v_trial = TrialFunction(V)
        v_test = TestFunction(V)

        wall_dofs = locate_dofs_geometrical(O, self._walls)

        vessel_cells = locate_entities(self.mesh, self.mesh.topology.dim, self.in_segment)
        other_cells = locate_entities(self.mesh, self.mesh.topology.dim, self.out_segment)

        kappa_o = Function(K)
        kappa_v = Function(K)

        kappa_o.x.array[vessel_cells] = np.full_like(vessel_cells, 0, dtype=PETSc.ScalarType)
        kappa_o.x.array[other_cells] = np.full_like(other_cells, 0, dtype=PETSc.ScalarType)

        kappa_v.x.array[vessel_cells] = np.full_like(vessel_cells, 0, dtype=PETSc.ScalarType)
        kappa_v.x.array[other_cells] = np.full_like(other_cells, 0, dtype=PETSc.ScalarType)

        diffusivity_o = Constant(self.mesh, PETSc.ScalarType(0))
        diffusion_o = diffusivity_o * inner(grad(o_trial),grad(o_test)) * dx

        permeability_o = Constant(self.mesh, PETSc.ScalarType(1000))
        source_o = inner(2 * np.pi * kappa_o * permeability_o * o_trial, o_test) * dx

        decay_o = Constant(self.mesh, PETSc.ScalarType(0.01))
        sink_o = inner(decay_o * o_trial, o_test) * dx

        function_o_lhs = diffusion_o + source_o + sink_o

        vessel_source_o = Constant(self.mesh, PETSc.ScalarType(1))
        function_o_rhs =  inner(2 * np.pi * kappa_o * permeability_o * vessel_source_o, o_test) * dx

        # bilinear_o = fem.form(function_o_lhs)
        # linear_o = fem.form(function_o_rhs)

        # A = fem.petsc.assemble_matrix(bilinear_o, bcs)
        # A.assemble()
        # b = fem.petsc.create_vector(linear_o)

        problem = LinearProblem(function_o_lhs, function_o_rhs, bcs=bcs, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})

        oh = problem.solve()

        return 3

    def __str__(self):
      return f"""
        Fenics Settings:
          Distant Pressure (mmHg): {self.distant_pressure}
          Boundary Conductivity: {self.boundary_conductivity}
          Tissue Hydraulic Conductivity: {self.tissue_hydraulic_conductivity}
          Interstitial Viscosity: {self.interstitial_viscosity}
          Wall Hydraulic Conductivity: {self.wall_hydraulic_conductivity}
          Oncotic Gradient: {self.oncotic_gradient}
      """  


