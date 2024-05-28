from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import numpy as np
import getfem as gf
import sys
import os
import math

import pyvista as pv
import matplotlib.pyplot as plt

    
def sigmoid_weight(score, x, k=5):
    """
    Calculate weight using a sigmoid function.

    Parameters:
    - score (float): The score value for which to calculate the weight.
    - x (float): The score value at the centre of the transition range.
    - k (float): Steepness of the sigmoid curve. Higher values make the transition more abrupt.

    Returns:
    - weight (float): The calculated weight between 0 and 1.
    """
    return 1 / (1 + np.exp(-k * (score - x)))


x = np.linspace(0, 10, 1000)
y = sigmoid_weight(x, 6, 1)

plt.plot(x,y)

# Set the title of the graph
plt.title("Sigmoid")

# Label the x-axis
plt.xlabel("X")

# Label the y-axis
plt.ylabel("Y")

# Display the plot
plt.show()