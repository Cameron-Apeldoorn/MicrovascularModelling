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

################################################################################################################################################
######################################################     PHYSIOLOGICAL PARAMETERS     ########################################################
################################################################################################################################################
# set default physiological parameters (as used in all numerical tests unless otherwise specified)

# characteristic length | unit = m | value = 1x10^-4
d = PETSc.ScalarType(0.0001)
# characteristic length of the domain | unit = m | value = 1x10^-4
D = PETSc.ScalarType(0.0001) 
# average radius | unit = m | value = 4x10^-6
R = PETSc.ScalarType(4*10**-6) 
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
# blood viscosity | unit = cP | value = defined by Pries formula / Radius must be input in um 
mu_v = float(BloodflowHelper.pries_viscosity(H_in, R*10**6))


################################################################################################################################################
##############################################################    1D Haemodynamics      ########################################################
################################################################################################################################################
def pressure_velocity_1D_segment(node1, node2, inlet_pressure, outlet_pressure, R, mu_v = mu_v, num_cells=1):
    # Establish Geometry
    length = segment_length(node1,node2)
    mesh, p_element, v_element = BloodflowHelper.gen_segment_elements(node1, node2, num_cells)

    inlet_pressure = PETSc.ScalarType(inlet_pressure)
    outlet_pressure = PETSc.ScalarType(outlet_pressure)
    R = PETSc.ScalarType(R)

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

    bcp = [bc_inlet,bc_outlet]

    # Mark and tag the inlet and outlet facets
    marked_facets = np.hstack([inlet_facets, outlet_facets])
    marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
    sorted_facets = np.argsort(marked_facets)
    facet_tag = meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
    facet_tag.name = "Facet tag"

    # Create an integration measure associated with specific boundaries
    ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)

    # Construct the block components of the Matrix in the linear system
    a_uv = form(inner(float(-2 * (mu_v/(R*R)) * -4) * vessel_area(R) * u, v) * dx)
    a_pv = form(- inner(p * (vessel_area(R)), div(v)) * dx)
    a_uq = form(inner(vessel_area(R)* div(u), q) * dx)
    a_pq = form(inner(Constant(mesh, PETSc.ScalarType(0)) * p, q) * dx)

    # Construct the block components of the Vector in the linear system
    flux_in = -Constant(mesh, [inlet_pressure * vessel_area(R)])
    flux_out = -Constant(mesh, [outlet_pressure * vessel_area(R)])

    b_u = -(inner(flux_in, v) * ds(1) - inner(flux_out, v) * ds(2))
    b_p = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx

    # Build the matrix and vector
    a_mat = [[a_uv,a_pv],[a_uq,a_pq]]
    b_vec = form([b_u,b_p])

    # Assemble the matrix in memory
    #A = fem.petsc.assemble_matrix_block(a_mat, bcs=bcp)
    A = fem.petsc.assemble_matrix_block(a_mat)
    A.assemble()

    # Assemble the vector in memory 
    #b = fem.petsc.assemble_vector_block(b_vec, a_mat, bcs=bcp)
    b = fem.petsc.assemble_vector_block(b_vec, a_mat)


    # Build IndexSets for each field (global dof indices for each field)
    V_map = V.dofmap.index_map
    Q_map = P.dofmap.index_map

    print("##########SVD Condition Number PRESSURE/VELOCITY##########")
    solver = PETSc.KSP().create(mesh.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.CG)
    solver.getPC().setType(PETSc.PC.Type.SVD)

    opts = PETSc.Options()
    opts["ksp_monitor"] = None
    #opts["ksp_view"] = None
    opts["pc_svd_monitor"] = None
    #opts["ksp_monitor_singular_value"] = None
    solver.setFromOptions()
    x = A.createVecLeft()
    solver.solve(b,x)

    # Create LU solver
    ksp = PETSc.KSP().create(mesh.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("superlu_dist")

    # Compute solution
    x = A.createVecLeft()
    ksp.solve(b, x)

    b.view()
    x.view()

    # Create Functions and scatter x solution
    u_results, p_results = Function(V), Function(P)
    offset = V_map.size_local * V.dofmap.index_map_bs
    u_results.x.array[:offset] = x.array_r[:offset]
    p_results.x.array[:(len(x.array_r) - offset)] = x.array_r[offset:]

    norm_u = u_results.x.norm()
    norm_p = p_results.x.norm()
    if MPI.COMM_WORLD.rank == 0:
        print("(C) Norm of velocity coefficient vector (blocked, direct): {}".format(norm_u))
        print("(C) Norm of pressure coefficient vector (blocked, direct): {}".format(norm_p))

    # Write the solution to file
    with XDMFFile(MPI.COMM_WORLD, "out_stokes/velocity.xdmf", "w") as ufile_xdmf:
        u_results.x.scatter_forward()
        ufile_xdmf.write_mesh(mesh)
        ufile_xdmf.write_function(u_results)
        ufile_xdmf.write_meshtags(facet_tag)

    with XDMFFile(MPI.COMM_WORLD, "out_stokes/pressure.xdmf", "w") as pfile_xdmf:
        p_results.x.scatter_forward()
        pfile_xdmf.write_mesh(mesh)
        pfile_xdmf.write_function(p_results)
        pfile_xdmf.write_meshtags(facet_tag)

    return p_results, u_results, mesh


################################################################################################################################################
######################################################     Haematocrit Distribution     ########################################################
################################################################################################################################################

def haematocrit_1d_segment(mesh, u_results, H_in):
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
    B = A_h.convert("dense")
    #C = A_h.getDenseArray()
    #print(C)

    #print(b_h)
    #D = b_h.getArray()
    #print(D)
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

    # Create Krylov Solver for the problem
    solver = PETSc.KSP().create(mesh.comm)
    solver.setOperators(A_h)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)

    # Solve for the solution vector for the haematocrit
    h_output = Function(H)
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

    return h_output

################################################################################################################################################
#######################################################    1D  Partial Haemodynamics      ######################################################
################################################################################################################################################
def pressure_velocity_1D_partial(node1, node2, inlet_pressure, outlet_pressure, R, mu_v = mu_v, num_cells=1, node1_type = 'junction', node2_type = 'junction'):
    # Establish Geometry
    length = segment_length(node1,node2)
    mesh, p_element, v_element = BloodflowHelper.gen_segment_elements(node1, node2, num_cells)

    inlet_pressure = PETSc.ScalarType(inlet_pressure)
    outlet_pressure = PETSc.ScalarType(outlet_pressure)
    R = PETSc.ScalarType(R)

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

    bcp = []

    if node1_type == 'inlet':
        b_u += inner(flux_in, v) * ds(1)
        #bcp.append(bc_inlet)

    if node2_type == 'outlet':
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

    return A, b, mesh, ux, px, x

################################################################################################################################################
######################################################    1D Partial Haematocrit Distribution     ##############################################
################################################################################################################################################

def haematocrit_1d_segment_partial(mesh, u_results, H_in, node1_type = 'junction', node2_type = 'junction'):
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
    f_h = inner(Constant(mesh, [PETSc.ScalarType(0)]), h_prime) * dx
    if node1_type == 'inlet':
        f_h += inner(vessel_area(R) * u_results[0] * H_in, h_prime) * ds(1)
        #bcp.append(bc_inlet)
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
    B = A_h.convert("dense")
    #C = A_h.getDenseArray()
    #print(C)

    #print(b_h)
    #D = b_h.getArray()
    #print(D)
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

    # Create Krylov Solver for the problem
    solver = PETSc.KSP().create(mesh.comm)
    solver.setOperators(A_h)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)

    # Solve for the solution vector for the haematocrit
    h_output = Function(H)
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

    return h_output