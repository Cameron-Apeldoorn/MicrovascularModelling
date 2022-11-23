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
#########################################################     Oxygen Distribution     ##########################################################
################################################################################################################################################

def oxygen_1d_segment(mesh, u_results, h_output, R):
    # Esablish the elements, function spaces, and functions for Oxygen
    o_element = FiniteElement("CG", mesh.ufl_cell(), 1)
    O = FunctionSpace(mesh, o_element)
    o = TrialFunction(O)
    o_prime = TestFunction(O)
    o_k = Function(O)
    o_output = Function(O)

    # Establish parameters specific to the oxygen system
    diffusivity_O2_v = float(2.18*10**-9)
    kappa1 = PETSc.ScalarType(0.5)
    solubility_O2 =3.1*10**-5
    half_saturation = 38
    hill_exponent = 3
    kappa2 = PETSc.ScalarType((solubility_O2 * half_saturation)**hill_exponent)
    P_O2_in = 50
    C_O2_in = solubility_O2 * P_O2_in
    betav = PETSc.ScalarType(0)
    o_outlet = PETSc.ScalarType(30 * 3.1 * 10**-5)

    def o_initial(x):
        return 0 * x[0]
    # Establish the initial value of the previous iteration variable
    o_k.interpolate(o_initial)


    # Locate the mesh facets associated with the inlet and outlet boundaries
    fdim = mesh.topology.dim - 1
    inlet_facets = locate_entities_boundary(mesh, fdim, inlet)
    outlet_facets = locate_entities_boundary(mesh, fdim, outlet)

    inlet_dofs = locate_dofs_topological(O, fdim, inlet_facets)

    # Mark and tag the inlet and outlet facets
    marked_facets = np.hstack([inlet_facets, outlet_facets])
    marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
    sorted_facets = np.argsort(marked_facets)
    facet_tag = meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
    facet_tag.name = "Facet tag"


    bc_O2_inlet = dirichletbc(C_O2_in, inlet_dofs, O)
    bcsO2 = [bc_O2_inlet]
    # Create an integration measure associated with specific boundaries
    ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)

    def modify_velocity(Ck):
        return (kappa1 * h_output * ((Ck**(hill_exponent-1))/(Ck**hill_exponent + kappa2)))


    Dov = inner(vessel_area(R) * diffusivity_O2_v * grad(o)[0], grad(o_prime)[0]) * dx
    Aov1 = inner(vessel_area(R) * u_results[0] * (1 + modify_velocity(o_k)) * grad(o)[0], o_prime) * dx
    Aov2 = inner(vessel_area(R) * grad(u_results[0] * (1 + modify_velocity(o_k)))[0] * o, o_prime) * dx
    Aov3 = inner(vessel_area(R) * betav * o, o_prime) * ds(2) 
    Aov = Aov1 + Aov2 + Aov3

    Fov = inner(Constant(mesh, PETSc.ScalarType(0)), o_prime) * dx - inner(vessel_area(R) * betav * o_outlet, o_prime) * ds(2) 

    a_o = form(Dov + Aov)
    L_o = Fov


    A_o = fem.petsc.assemble_matrix(a_o, bcs = bcsO2, diagonal = 1.0*10**-12)
    A_o.assemble()

    b_o = fem.petsc.assemble_vector(form(L_o))

    fem.petsc.apply_lifting(b_o, [a_o], bcs=[bcsO2])
    b_o.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    fem.petsc.set_bc(b_o, bcsO2, scale = 1.0*10**-12)

    #B = A_o.convert("dense")
    # print("u_results rank:", rank(u_results))
    # print("o_output rank:", rank(o_output))
    # print("Modified Velocity rank: ", rank(div(modified_velocity)))
    # print("Grad(o) rank: ", rank(grad(o)[0]))
    # print("o_prime rank:", rank(o_prime))

    #fem.petsc.apply_lifting(b_h, [a_h], [bc_inlet])

    #B = A_h.convert("dense")
    #C = A_h.getDenseArray()
    #print(C)
    print("##########SVD Condition Number OXYGEN##########")
    svd = PETSc.KSP().create(mesh.comm)
    svd.setOperators(A_o)
    svd.setType(PETSc.KSP.Type.CG)
    svd.getPC().setType(PETSc.PC.Type.SVD)

    opts = PETSc.Options()
    opts["ksp_monitor"] = None
    #opts["ksp_view"] = None
    opts["pc_svd_monitor"] = None
    #opts["ksp_monitor_singular_value"] = None
    svd.setFromOptions()

    # Solve for the solution vector for the haematocrit
    svd_output = Function(O)
    

    solver = PETSc.KSP().create(mesh.comm)
    solver.setOperators(A_o)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)
    solver.getPC().setFactorSolverType("superlu_dist")

    # Picard iterations
    eps = 1.0           # error measure ||u-u_k||
    tol = 1.0E-5        # tolerance
    iter = 0            # iteration counter
    maxiter = 25        # max no of iterations allowed
    while eps > tol and iter < maxiter:
        iter += 1
        svd.solve(b_o, svd_output.vector)
        solver.solve(b_o, o_output.vector)
        diff = o_output.vector - o_k.vector
        eps = np.linalg.norm(diff, ord=np.Inf)
        print('iter=%d: norm=%g' % (iter, eps))
        o_k = o_output


    #h_output.x.scatter_forward()
    norm_o = o_output.x.norm()

    if MPI.COMM_WORLD.rank == 0:
        print("(C) Norm of Oxygen coefficient vector (blocked, direct): {}".format(norm_o))

    with XDMFFile(MPI.COMM_WORLD, "out_stokes/oxygen.xdmf", "w") as ofile_xdmf:
        o_output.x.scatter_forward()
        ofile_xdmf.write_mesh(mesh)
        ofile_xdmf.write_function(o_output)
        ofile_xdmf.write_meshtags(facet_tag)

    return o_output
