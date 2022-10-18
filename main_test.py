import numpy as np
from petsc4py import PETSc
from geometry import geometry
from haemodynamics import BloodflowHelper
from dolfinx.fem import Constant,Function, FunctionSpace, assemble_scalar, dirichletbc, form, locate_dofs_geometrical, Function
from ufl import (FacetNormal, FiniteElement, Identity,TestFunction, TrialFunction, VectorElement, Measure,
                 div, dot, ds, dx, inner, lhs, nabla_grad, rhs, sym, grad)

node1 = np.array([0,0,0])
node2 = np.array([1,1,1])
inlet_pressure = 32
outlet_pressure = 28

# calculate the circumference of a vessel slice given its radius
def vessel_circumference(radius):
    return 2*np.pi*radius

# calculate the surface area of a vessel segment given its radius and its length
def vessel_surface(radius,length):
    circumference = vessel_circumference(radius)
    return circumference*length

# calculate the area of a vessel slice given its radius
def vessel_area(radius):
    return np.pi*radius*radius

# calculate the volume of a vessel segment given its radius and its length
def vessel_volume(radius,length):
    area = vessel_area(radius)
    return area*length

def pries_viscosity(haematocrit_discharge, radius, temperature=37):
    #basic establishing coefficients
    H = haematocrit_discharge
    diameter = 2 * radius
    #chain of viscosity calculations
    viscosity_water_0 = 1.808 #centipoise viscosity at 0 degrees celcius
    viscosity_ref = 1.8*viscosity_water_0/(1+0.0337*temperature+0.00022*temperature*temperature) #reference viscosity adjusting from water to blood
    viscosity_nominal = viscosity_ref*(6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645))) #value of a nominal viscosity with H=0.45
    C = (0.8+np.exp(-0.075*diameter))*(-1+1/(1+np.power(diameter, 12)*10^-11))+1/(1+np.power(diameter, 12)*10^-11) #C is a diameter dependent parameter
    viscosity_vessel = viscosity_ref*((1+((viscosity_nominal/viscosity_ref)-1)*(np.power(1-H,C)-1)/(np.power(1-0.45,C)-1)*np.power((D/(D-1.1)),2))*np.power((D/(D-1.1)),2))

    return viscosity_vessel
################################################################################################################################################
######################################################     PHYSIOLOGICAL PARAMETERS     ########################################################
################################################################################################################################################
# set default physiological parameters (as used in all numerical tests unless otherwise specified)

# characteristic length | unit = m | value = 1x10^-4
d = 0.0001 
# characteristic length of the domain | unit = m | value = 1x10^-4
D = 0.0001 
# average radius | unit = m | value = 4x10^-6
R = 0.000004 
# tissue hydraulic conductivity | unit = m^2 | value = 1x10^-18
K = 1*10^-18
# interstitial fluid viscosity | unit = cP | value = 1.2
mu_t = 1.2
# wall hydraulic conductivity | unit = m^2 s kg^-1 | value = 10^-12
L_p = 10^-12
# characteristic pressure | unit = Pa | value = 133.32
P = 133.32
# characteristic velocity | unit = m s^-1 | value = 1x10^-3
U = 0.001 
# oncotic pressure gradient | unit = mmHg | value = 25
oncotic_pressure = 25
# reflection coefficient | unit = --- | value = 0.95
reflection = 0.95
# inlet haematocrit | unit = --- | value = 0.45
H_in = 0.45
# boundary conductivity | unit = m^2 s kg^-1 | value = 5x10^-11
B_t = 5*10^-11
# far field pressure | unit = mmHg | value = -1
p_far = -1
# hydrostatic pressure drop | unit = mmHg | value = 3.5
p_drop = 3.5
# blood viscosity | unit = cP | value = defined by Pries formula
mu_v = pries_viscosity(H_in, R)



length = geometry.segment_length(node1,node2)
mesh, p_element, v_element = BloodflowHelper.gen_segment_elements(node1, node2)
P = FunctionSpace(mesh, p_element)
V = FunctionSpace(mesh, v_element)
r_element = FiniteElement("Real", mesh.ufl_cell(), 0)
R = FunctionSpace(mesh, r_element)

u = TrialFunction(V)
v = TestFunction(V)
p = TrialFunction(P)
q = TestFunction(P)
r = TrialFunction(R)
s = TestFunction(R)

def inlet(x):
    return np.isclose(x[0],0)

def outlet(x):
    return np.isclose(x[-1], length)

fdim = mesh.topology.dim - 1
inlet_facets = mesh.locate_entities_boundary(mesh, fdim, inlet)
outlet_facets = mesh.locate_entities_boundary(mesh, fdim, outlet)

inlet_dofs = locate_dofs_geometrical(P, inlet)
bc_inlet = dirichletbc(PETSc.ScalarType(inlet_pressure), inlet_dofs, P)

outlet_dofs = locate_dofs_geometrical(P, outlet)
bc_outlet = dirichletbc(PETSc.ScalarType(outlet_pressure), outlet_dofs, P)

marked_facets = np.hstack([inlet_facets, outlet_facets])
marked_values = np.hstack([np.full_like(inlet_facets, 1), np.full_like(outlet_facets, 2)])
sorted_facets = np.argsort(marked_facets)
facet_tag = mesh.meshtags(mesh, fdim, marked_facets[sorted_facets], marked_values[sorted_facets])

ds = Measure("ds", domain = mesh, subdomain_data = facet_tag)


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




