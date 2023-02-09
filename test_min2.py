import numpy as np
from haemodynamics.Bloodflow1D import pressure_velocity_1D_segment, haematocrit_1d_segment, pressure_velocity_1D_partial
from oxygen.Oxygen1D import oxygen_1d_segment
from haemodynamics.BloodflowHelper import pries_viscosity
from petsc4py import PETSc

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
'''
# Solve for the Pressure and Velocity in the segment
A, b, mesh, u, p, x = pressure_velocity_1D_partial(node1, node2, inlet_pressure, outlet_pressure, radius, viscosity, 1, 'inlet', 'outlet')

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
ksp.solve(b, x)

b.view()
x.view()
'''

pressure, velocity, mesh = pressure_velocity_1D_segment(node1, node2, inlet_pressure, outlet_pressure, radius, viscosity, num_cells=1)
# Solve for the Haematocrit in the segment
haematocrit = haematocrit_1d_segment(mesh, velocity, H_in)
# Solve for the Oxygen in the segment
oxygen = oxygen_1d_segment(mesh, velocity, haematocrit, radius)

oxygen.vector.view()
