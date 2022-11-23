import numpy as np
from haemodynamics.Bloodflow1D import pressure_velocity_1D_segment, haematocrit_1d_segment
from oxygen.Oxygen1D import oxygen_1d_segment
from haemodynamics.BloodflowHelper import pries_viscosity

# Estalish the Geometry (m)
node1 = np.array([0,0,0])
node2 = np.array([1*10**-4,0,0])

# Establish the Pressure Differential (Pascals)
inlet_pressure = 4266
outlet_pressure = 3733

# Establish the Radius (m)
radius = 4*10**-6
# Establish the Haematocrit an the inlet (H%)
H_in = 0.45
# Estimate the viscosity of the system (H%, um)
viscosity = pries_viscosity(H_in, radius*10**6)
print("Viscosity in Centipoise is: ", viscosity)
viscosity = viscosity * 10**-3 #convert to Pa

# Solve for the Pressure and Velocity in the segment
pressure, velocity, mesh = pressure_velocity_1D_segment(node1, node2, inlet_pressure, outlet_pressure, radius, viscosity, num_cells=3)
# Solve for the Haematocrit in the segment
haematocrit = haematocrit_1d_segment(mesh, velocity, H_in)
# Solve for the Oxygen in the segment
oxygen = oxygen_1d_segment(mesh, velocity, haematocrit, radius)
