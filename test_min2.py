import numpy as np
from haemodynamics.Bloodflow1D import pressure_velocity_1D_segment, haematocrit_1d_segment
from oxygen.Oxygen1D import oxygen_1d_segment

node1 = np.array([0,0,0])
node2 = np.array([50,0,0])

inlet_pressure = 32
outlet_pressure = 28

radius = 4
H_in = 0.45

pressure, velocity, mesh = pressure_velocity_1D_segment(node1, node2, inlet_pressure, outlet_pressure, radius)
haematocrit = haematocrit_1d_segment(mesh, velocity, H_in)
oxygen = oxygen_1d_segment(mesh, velocity, haematocrit, radius)