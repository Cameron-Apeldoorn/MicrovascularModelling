import numpy as np
from haemodynamics.Bloodflow1D import pressure_velocity_1D_partial, pressure_velocity_1D_segment, haematocrit_1d_segment, pressure_velocity_1D_partial
from oxygen.Oxygen1D import oxygen_1d_segment
from haemodynamics.BloodflowHelper import pries_viscosity
from dolfinx import cpp as _cpp
from petsc4py import PETSc
from mpi4py import MPI
from dolfinx import fem
from dolfinx.fem import form
from dolfinx.io import XDMFFile

# Estalish the Geometry (m)
node1 = np.array([0,0,0])
node2 = np.array([100,0,0])
node3 = np.array([1*10**-4,0,0])
node4 = np.array([1*10**-4,1*10**-4,0])
node5 = np.array([1*10**-4,0,0])
node6 = np.array([1*10**-4,0,1*10**-4])

node_list = [[node1, node2],[node3, node4],[node5, node6]]

# Establish the Pressure Differential (Pascals)
inlet_pressure = 10
outlet_pressure = 0

# Establish the Radius (m)
radius = 1
# Establish the Haematocrit an the inlet (H%)
H_in = 0.45
# Estimate the viscosity of the system (H%, um)
viscosity = pries_viscosity(H_in, radius*10**6)
print("Viscosity in Centipoise is: ", viscosity)
viscosity = viscosity * 10**-3 #convert to Pa
viscosity = 1

A_mat, b_vec, mesh, u, p = pressure_velocity_1D_partial(node1, node2, inlet_pressure, outlet_pressure, radius, viscosity, 1, "junction", "junction")

A_mat.view()
b_vec.view()
