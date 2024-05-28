from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config, Logger
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import numpy as np
import getfem as gf
import sys
import os
import math
import pyvista as pv

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


# Sample data: Replace these with your actual data
x = np.linspace(0, 10, 100)
y = np.linspace(0, 10, 100)
x, y = np.meshgrid(x, y)
z = np.sin(x) * np.cos(y)

# Flatten the data for PolyData
points = np.c_[x.ravel(), y.ravel(), z.ravel()]
print(len(x.ravel()))
print(y.ravel())
print(z.ravel())

# Create PolyData
grid = pv.PolyData(points)

# Define the grid dimensions: number of points along each direction
grid["values"] = z.ravel()

# Plot the grid
plotter = pv.Plotter()
plotter.add_mesh(grid.delaunay_2d(), scalars="values", cmap="viridis", show_edges=True)

# Add title and labels
plotter.add_text("Surface Plot", position="upper_edge", font_size=24, color="black")
plotter.view_xy()  # Set the view to look from above
plotter.set_background("white")
plotter.show_grid()
plotter.show()