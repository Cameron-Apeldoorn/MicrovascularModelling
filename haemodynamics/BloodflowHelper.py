from mpi4py import MPI
import numpy as np
from dolfinx.mesh import create_interval
from scipy.special import logit, expit
from ufl import (FiniteElement, VectorElement)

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
    C12 = (-1+1/(1+np.power(diameter, 12)*1e-11))
    C1 = C11*C12
    C2 = 1/(1+np.power(diameter, 12)*1e-11)
    C = C1 + C2
    
    #V1 = (viscosity_nominal/viscosity_ref)-1
    V1 = (viscosity_nominal_ref)-1
    V2 = (np.power(1-H,C)-1)/(np.power(1-0.45,C)-1)
    V3 = np.power((diameter/(diameter-1.1)),2)
    
    relative_viscosity = ((1+V1*V2*V3)*V3)
    viscosity_vessel = viscosity_ref*relative_viscosity

    return viscosity_vessel

def haematocrit_distribution_function(u_parent, u_alpha, u_beta, r_parent, r_alpha, r_beta, H_parent):
    r_parent *= 10**6
    r_alpha *= 10**6
    r_beta *= 10**6

    scale_parent = (1-H_parent) / (2*r_parent)
    A = -13.29*((((2*r_alpha)**2 / (2*r_beta)**2) - 1) / (((2*r_alpha)**2 / (2*r_beta)**2) + 1) ) * scale_parent
    B = 1 + 6.98 * scale_parent
    X0 = 0.964 * scale_parent

    q_alpha = np.pi*r_alpha*r_alpha * u_alpha
    q_beta = np.pi*r_beta*r_beta * u_beta
    q_parent = np.pi*r_parent*r_parent * u_parent

    # if q_alpha/q_parent <= X0:
    #     return 1 * q_parent/q_alpha, 0 * q_parent/q_beta
    # elif q_alpha/q_parent >= 1-X0:
    #     return 0 * q_parent/q_alpha, 1 * q_parent/q_beta
    # else:
    step_1 = (q_alpha/q_parent - X0) / (1 - 2*X0)
    step_2 = A + B * logit(step_1)
    step_3 = expit(step_2)

    frac_alpha = step_3 *q_parent/q_alpha
    frac_beta = (1-step_3) * q_parent/q_beta
    return frac_alpha, frac_beta
 