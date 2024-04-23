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


def _sigmoid_weight(score, x, y, k=1):
    """
    Calculate weight using a sigmoid function.

    Parameters:
    - score (float): The score value for which to calculate the weight.
    - x (float): Lower bound of the transition range.
    - y (float): Upper bound of the transition range.
    - k (float): Steepness of the sigmoid curve. Higher values make the transition more abrupt.

    Returns:
    - weight (float): The calculated weight between 0 and 1.
    """
    return 1 / (1 + np.exp(-k * (score - (x + y) / 2) / (y - x)))

scores = np.linspace(0,5,1000)
output = []
x = 2
y = 4
k = 5

# Calculate weights using sigmoid function
weights = _sigmoid_weight(scores, x, y, k)

# Plot results
plt.figure(figsize=(8, 5))
plt.plot(scores, weights, label=f'Sigmoid Weight (x={x}, y={y})', color='blue')
plt.title('Sigmoid Weight Function')
plt.xlabel('Score')
plt.ylabel('Weight')
plt.legend()
plt.grid(True)
plt.show()

