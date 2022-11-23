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

node1 = np.array([0,0,0])
node2 = np.array([50,0,0])
inlet_pressure = PETSc.ScalarType(32)
outlet_pressure = PETSc.ScalarType(28)

# calculate the circumference of a vessel slice given its radius
def vessel_circumference(radius):
    return PETSc.ScalarType(2*np.pi*radius)

# calculate the surface area of a vessel segment given its radius and its length
def vessel_surface(radius,length):
    circumference = vessel_circumference(radius)
    return PETSc.ScalarType(circumference*length)

# calculate the area of a vessel slice given its radius
def vessel_area(radius):
    return float(float(np.pi)*radius*radius)

# calculate the volume of a vessel segment given its radius and its length
def vessel_volume(radius,length):
    area = vessel_area(radius)
    return PETSc.ScalarType(area*length)

def pries_viscosity(haematocrit_discharge, radius, temperature=37):
    #basic establishing coefficients
    H = haematocrit_discharge
    diameter = 2 * radius
    #chain of viscosity calculations
    viscosity_water_0 = 1.808 #centipoise viscosity at 0 degrees celcius
    viscosity_ref = 1.8*viscosity_water_0/(1+0.0337*temperature+0.00022*temperature*temperature) #reference viscosity adjusting from water to blood
    viscosity_nominal = viscosity_ref*(6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645))) #value of a nominal viscosity with H=0.45
    C11 = (0.8+np.exp(-0.075*diameter)) #C is a diameter dependent parameter
    C12 = (-1+1/(1+np.power(diameter, 12)*10**-11))
    C1 = C11*C12
    C2 = 1/(1+np.power(diameter, 12)*10**-11)
    C = C1 + C2
    
    viscosity_vessel = viscosity_ref*((1+((viscosity_nominal/viscosity_ref)-1)*(np.power(1-H,C)-1)/(np.power(1-0.45,C)-1)*np.power((diameter/(diameter-1.1)),2))*np.power((diameter/(diameter-1.1)),2))

    return PETSc.ScalarType(viscosity_vessel)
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
mu_v = float(pries_viscosity(H_in, R*10**6))

################################################################################################################################################
##############################################################    1D Haemodynamics      ########################################################
################################################################################################################################################

# Establish Geometry
length = segment_length(node1,node2)
mesh1, p_element1, v_element1 = BloodflowHelper.gen_segment_elements(node1, node2, num_cells=3)
mesh2, p_element2, v_element2 = BloodflowHelper.gen_segment_elements(node1, node2, num_cells=3)
mesh3, p_element3, v_element3 = BloodflowHelper.gen_segment_elements(node1, node2, num_cells=3)
# Establish Function Spaces
P1 = FunctionSpace(mesh1, p_element1)
V1 = FunctionSpace(mesh1, v_element1)

P2 = FunctionSpace(mesh2, p_element2)
V2 = FunctionSpace(mesh2, v_element2)

P3 = FunctionSpace(mesh3, p_element3)
V3 = FunctionSpace(mesh3, v_element3)

# Establish Trial and Test functions
u1 = TrialFunction(V1)
v1 = TestFunction(V1)
p1 = TrialFunction(P1)
q1 = TestFunction(P1)

u2 = TrialFunction(V2)
v2 = TestFunction(V2)
p2 = TrialFunction(P2)
q2 = TestFunction(P2)

u3 = TrialFunction(V3)
v3 = TestFunction(V3)
p3 = TrialFunction(P3)
q3 = TestFunction(P3)

# Define functions to find boundaries of the vessel segments
# Function to find the inlet boundary
def inlet(x):
    return np.isclose(x[0],0)
# Function to find the outlet boundary (Uses knowledge about the geometry)
def outlet(x):
    return np.isclose(x[0], length)

# Locate the mesh facets associated with the inlet and outlet boundaries
fdim = mesh1.topology.dim - 1
inlet_facets1 = locate_entities_boundary(mesh1, fdim, inlet)
outlet_facets1 = locate_entities_boundary(mesh1, fdim, outlet)

fdim = mesh2.topology.dim - 1
inlet_facets2 = locate_entities_boundary(mesh2, fdim, inlet)
outlet_facets2 = locate_entities_boundary(mesh2, fdim, outlet)

fdim = mesh3.topology.dim - 1
inlet_facets3 = locate_entities_boundary(mesh3, fdim, inlet)
outlet_facets3 = locate_entities_boundary(mesh3, fdim, outlet)

# Mark and tag the inlet and outlet facets
marked_facets = np.hstack([inlet_facets1, outlet_facets1])
marked_values = np.hstack([np.full_like(inlet_facets1, 1), np.full_like(outlet_facets1, 2)])
sorted_facets = np.argsort(marked_facets)
facet_tag1 = meshtags(mesh1, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
facet_tag1.name = "Facet tag"

# Create an integration measure associated with specific boundaries
ds1 = Measure("ds", domain = mesh1, subdomain_data = facet_tag1)

# Mark and tag the inlet and outlet facets
marked_facets = np.hstack([inlet_facets2, outlet_facets2])
marked_values = np.hstack([np.full_like(inlet_facets2, 1), np.full_like(outlet_facets2, 2)])
sorted_facets = np.argsort(marked_facets)
facet_tag2 = meshtags(mesh2, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
facet_tag2.name = "Facet tag"

# Create an integration measure associated with specific boundaries
ds2 = Measure("ds", domain = mesh2, subdomain_data = facet_tag2)

# Mark and tag the inlet and outlet facets
marked_facets = np.hstack([inlet_facets3, outlet_facets3])
marked_values = np.hstack([np.full_like(inlet_facets3, 1), np.full_like(outlet_facets3, 2)])
sorted_facets = np.argsort(marked_facets)
facet_tag3 = meshtags(mesh3, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])
facet_tag3.name = "Facet tag"

# Create an integration measure associated with specific boundaries
ds3 = Measure("ds", domain = mesh1, subdomain_data = facet_tag3)

# Construct the block components of the Matrix in the linear system
a_uv1 = form(inner(float(-2 * (mu_v/(R*R)) * -4) * vessel_area(R) * u1, v1) * dx)
a_pv1 = form(- inner(p1 * (vessel_area(R)), div(v1)) * dx)
a_uq1 = form(inner(vessel_area(R)* div(u1), q1) * dx)
a_pq1 = form(inner(Constant(mesh1, PETSc.ScalarType(0)) * p1, q1) * dx)

# Construct the block components of the Vector in the linear system
flux_in = -Constant(mesh1, [inlet_pressure * vessel_area(R)])
flux_out = -Constant(mesh1, [outlet_pressure * vessel_area(R)])

b_u = -(inner(flux_in, v1) * ds(1) - inner(flux_out, v1) * ds(2))
b_p = inner(Constant(mesh, PETSc.ScalarType(0)), q) * dx

# Build the matrix and vector
a_mat = [[a_uv,a_pv],[a_uq,a_pq]]
b_vec = form([b_u,b_p])

# Assemble the matrix in memory
A = fem.petsc.assemble_matrix_block(a_mat, bcs=bcp)
A.assemble()

# Assemble the vector in memory 
b = fem.petsc.assemble_vector_block(b_vec, a_mat, bcs=bcp)

# # Set near nullspace for pressure
# null_vec = A.createVecLeft()
# offset = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
# null_vec.array[offset:] = 1.0
# null_vec.normalize()
# nsp = PETSc.NullSpace().create(vectors=[null_vec])
# #assert nsp.test(A)
# A.setNullSpace(nsp)

# Build IndexSets for each field (global dof indices for each field)
V_map = V.dofmap.index_map
Q_map = P.dofmap.index_map
offset_u = V_map.local_range[0] * V.dofmap.index_map_bs + Q_map.local_range[0]
offset_p = offset_u + V_map.size_local * V.dofmap.index_map_bs
is_u = PETSc.IS().createStride(V_map.size_local * V.dofmap.index_map_bs, offset_u, 1, comm=PETSc.COMM_SELF)
is_p = PETSc.IS().createStride(Q_map.size_local, offset_p, 1, comm=PETSc.COMM_SELF)

# Create LU solver
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("superlu_dist")

# Compute solution
x = A.createVecLeft()
ksp.solve(b, x)

# Create Functions and scatter x solution
u_results, p_results = Function(V), Function(P)
offset = V_map.size_local * V.dofmap.index_map_bs
u_results.x.array[:offset] = x.array_r[:offset]
p_results.x.array[:(len(x.array_r) - offset)] = x.array_r[offset:]

norm_u_2 = u_results.x.norm()
norm_p_2 = p_results.x.norm()
if MPI.COMM_WORLD.rank == 0:
    print("(C) Norm of velocity coefficient vector (blocked, direct): {}".format(norm_u_2))
    print("(C) Norm of pressure coefficient vector (blocked, direct): {}".format(norm_p_2))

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

'''
################################################################################################################################################
######################################################     Haematocrit Distribution     ########################################################
################################################################################################################################################

# Esablish the elements, function spaces, and functions for Haematocrit
h_element = FiniteElement("CG", mesh.ufl_cell(), 2)
H = FunctionSpace(mesh, h_element)
h = TrialFunction(H)
h_prime = TestFunction(H)
h_output = Function(H)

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
#B = A_h.convert("dense")
#C = A_h.getDenseArray()
#print(C)

#print(b_h)
#D = b_h.getArray()
#print(D)
# Create Krylov Solver for the problem
# solver = PETSc.KSP().create(mesh.comm)
# solver.setOperators(A_h)
# solver.setType(PETSc.KSP.Type.PREONLY)
# solver.getPC().setType(PETSc.PC.Type.ILU)
solver = PETSc.KSP().create(mesh.comm)
solver.setOperators(A_h)
solver.setType(PETSc.KSP.Type.CG)
solver.getPC().setType(PETSc.PC.Type.ILU)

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
    hfile_xdmf.write_meshtags(facet_tag)

with XDMFFile(MPI.COMM_WORLD, "out_stokes/facets.xdmf", "w") as hfile_xdmf:
    hfile_xdmf.write_mesh(mesh)
    hfile_xdmf.write_meshtags(facet_tag)


################################################################################################################################################
#########################################################     Oxygen Distribution     ##########################################################
################################################################################################################################################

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
solubility_O2 = 3.1*10**-5
half_saturation = 38
hill_exponent = 3
kappa2 = PETSc.ScalarType((solubility_O2 * half_saturation)**hill_exponent)
P_O2_in = 50
C_O2_in = solubility_O2 * P_O2_in

bc_O2_inlet = dirichletbc(C_O2_in, inlet_dofs, O)
bcsO2 = [bc_O2_inlet]


#modified_velocity = u_results[0] * (1 + kappa1 * ((o_output**(hill_exponent-1))/(o**hill_exponent + kappa2)))
betav = PETSc.ScalarType(0)
o_outlet = PETSc.ScalarType(30 * 3.1 * 10**-5)

def o_initial(x):
    return 0 * x[0]
# Establish the initial value of the previous iteration variable
o_k.interpolate(o_initial)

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

A_o = fem.petsc.assemble_matrix(a_o, bcs = bcsO2)
A_o.assemble()

b_o = fem.petsc.assemble_vector(form(L_o))

fem.petsc.apply_lifting(b_o, [a_o], bcs=[bcsO2])
b_o.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
fem.petsc.set_bc(b_o, bcsO2)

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

solver = PETSc.KSP().create(mesh.comm)
solver.setOperators(A_o)
solver.setType(PETSc.KSP.Type.PREONLY)
solver.getPC().setType(PETSc.PC.Type.LU)

# Picard iterations
eps = 1.0           # error measure ||u-u_k||
tol = 1.0E-5        # tolerance
iter = 0            # iteration counter
maxiter = 25        # max no of iterations allowed
while eps > tol and iter < maxiter:
    iter += 1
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
'''
'''
# define equation 3 - pressure in the vessel
eq3 = inner(grad(vessel_area(R)* u), grad(q)) * dx #+ (vessel_circumference(radius) * fluid_exchange(p_t,p_v) * p_v_test_function) * dx

# equation 3 has a series of boundary conditions and continuity requirements
# at vessel dead ends in the tissue the flow must be subtracted to create a zero flow condition
#eq3 += - (vessel_area(radius) * u * q) * dx

# at junctions in the tissue inflow must be equal to outflow
#eq3 += ((vessel_area(radius) * vessel_velocity)-(vessel_area(radius) * vessel_velocity))

# obtain bilinear and linear forms of equation 1
bilinear_3 = form(lhs(eq3))
linear_3 = form(rhs(eq3))

# define equation 4 - velocity in the vessel
eq4 = inner(8*(mu_v/(R*R)) * vessel_area(R) * u, v) * dx
eq4 += - inner(p * grad(vessel_area(R)), v) * dx
eq4 += inner(p * vessel_area(R) , v) * ds(1)
eq4 += - inner(p * vessel_area(R) , v) * ds(2)


# obtain bilinear and linear forms of equation 1
bilinear_4 = form(lhs(eq4))
linear_4 = form(rhs(eq4))

A3 = assemble_matrix(bilinear_3)
A3.assemble()
b3 = create_vector(linear_3)

A4 = assemble_matrix(bilinear_4, bcs = bcp)
A4.assemble()
b4 = create_vector(linear_4)
'''