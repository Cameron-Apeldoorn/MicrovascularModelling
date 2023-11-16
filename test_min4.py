from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config, Logger
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import numpy as np
import getfem as gf
import sys
import os
import math
import pyvista

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# H_MAT_A = np.loadtxt("H_MAT_A.txt")
# H_VEC_A = np.loadtxt("H_VEC_A.txt")
# H_MAT_B = np.loadtxt("H_MAT_B.txt")
# H_VEC_B = np.loadtxt("H_VEC_B.txt")


# # Create a heatmap
# plt.imshow(H_MAT_A, cmap='viridis')  # Use 'viridis' colormap for color mapping
# plt.colorbar()  # Add a colorbar for reference
# plt.title("H ANASTOMOSIS HEATMAP")

# # Display the plot
# plt.show()

# # Create a heatmap
# plt.imshow(H_MAT_B, cmap='viridis')  # Use 'viridis' colormap for color mapping
# plt.colorbar()  # Add a colorbar for reference
# plt.title("H BIFURCATION HEATMAP")
# # Display the plot
# plt.show()

O_MAT_A = np.loadtxt("O_MAT_1D.txt")

# Create a heatmap
plt.imshow(O_MAT_A, cmap='viridis')  # Use 'viridis' colormap for color mapping
plt.colorbar()  # Add a colorbar for reference
plt.title("OXYGEN 1D HEATMAP")

# Display the plot
plt.show()

O_MAT_A[0][0] = 0
O_MAT_A[5][5] = 0

# Create a heatmap
plt.imshow(O_MAT_A, cmap='viridis')  # Use 'viridis' colormap for color mapping
plt.colorbar()  # Add a colorbar for reference
plt.title("OXYGEN 1D HEATMAP DIRICHLET REMOVED")

# Display the plot
plt.show()