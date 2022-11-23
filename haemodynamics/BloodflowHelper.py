from mpi4py import MPI
from geometry_helper import geometry
import numpy as np
from dolfinx.mesh import create_interval

from ufl import (FiniteElement, VectorElement)





# a function to create a mesh of a 1D vessel segment and the pressure and velocity elements on that mesh 
# given the two nodes that constitute that segment
# node 1 is the first point on the line
# node 2 is the second point on the line

def gen_segment_elements(node1,node2,num_cells = 10):
    length = geometry.segment_length(node1,node2)
    mesh = create_interval(MPI.COMM_WORLD,num_cells,[0, length])

    p_element = FiniteElement("CG", mesh.ufl_cell(), 1)
    v_element = VectorElement("CG", mesh.ufl_cell(), 2)

    return mesh, p_element, v_element

def pries_viscosity(haematocrit_discharge, radius, temperature=37):
    #basic establishing coefficients
    H = haematocrit_discharge
    diameter = 2 * radius
    #chain of viscosity calculations
    viscosity_water_0 = 1.808 #centipoise viscosity at 0 degrees celcius
    viscosity_ref = 1.8*viscosity_water_0/(1+0.0337*temperature+0.00022*temperature*temperature) #reference viscosity adjusting from water to blood
    #viscosity_nominal = viscosity_ref*(6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645))) #value of a nominal viscosity with H=0.45
    viscosity_nominal_ref = (6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645)))
    C11 = (0.8+np.exp(-0.075*diameter)) #C is a diameter dependent parameter
    C12 = (-1+1/(1+np.power(diameter, 12)*10**-11))
    C1 = C11*C12
    C2 = 1/(1+np.power(diameter, 12)*10**-11)
    C = C1 + C2
    
    #V1 = (viscosity_nominal/viscosity_ref)-1
    V1 = (viscosity_nominal_ref)-1
    V2 = (np.power(1-H,C)-1)/(np.power(1-0.45,C)-1)
    V3 = np.power((diameter/(diameter-1.1)),2)
    
    relative_viscosity = ((1+V1*V2*V3)*V3)
    viscosity_vessel = viscosity_ref*relative_viscosity

    return viscosity_vessel


