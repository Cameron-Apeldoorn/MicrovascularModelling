import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

def pries_viscosity(haematocrit_discharge, diameter, temperature=37):
    #basic establishing coefficients
    H = haematocrit_discharge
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


radius = np.arange(5,15,0.2)
H = np.arange(0.2,0.8,0.02)
X,Y = np.meshgrid(radius,H)
R = np.sqrt(X**2 + Y**2)
Z = np.zeros_like(R)

for i in range(len(radius)):
    for j in range(len(H)):
        Z[j,i] = pries_viscosity(H[j], radius[i]) / 1000

# Plot the surface
fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
ax.plot_surface(X, Y, Z, vmin=Z.min() * 2, cmap=cm.viridis)

ax.set_xlim(5,15)
ax.set_ylim(0.2,0.8)
ax.set_zlim(0,0.035)

plt.xlabel("Diameter (um)")
plt.ylabel("Haematocrit (%)")
ax.set_zlabel("Viscosity (Pa s)")

plt.show()
