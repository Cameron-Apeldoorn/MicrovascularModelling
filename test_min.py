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

A1 = np.load("single_mat.npy")
b1 = np.load("single_vec.npy")
A2 = np.load("single_mat_error.npy")
b2 = np.load("single_vec_error.npy")
A3 = np.load("single_mat_small.npy")
b3 = np.load("single_vec_small.npy")

A_diff = A1 - A2
b_diff = b1 - b2

# Define x and y values for quadrant delimiters
x_delimiter = 9260
y_delimiter = 9260

# Find the non-zero entries and their positions
non_zero_indices = np.nonzero(A1)

# Get the non-zero values
non_zero_values = A1[non_zero_indices]

# Function to determine the quadrant
def get_quadrant(x, y, x_delimiter=9260,y_delimiter=9260):
    if x <= x_delimiter:
        if y <= y_delimiter:
            return "Quadrant 1"
        else:
            return "Quadrant 3"
    else:
        if y <= y_delimiter:
            return "Quadrant 2"
        else:
            return "Quadrant 4"

print("Quadrant 1 = Ot only")
print("Quadrant 2 = Ot -> Ov")
print("Quadrant 3 = Ov -> Ot")
print("Quadrant 4 = Ov only")

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for value, (x, y) in zip(non_zero_values, zip(*non_zero_indices)):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1
    # print(f"Value: {value}, Position: ({x}, {y}), Quadrant: {quadrant}")

# Display summary statistics
print("\nSummary Statistics in Translated:")
for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")

#####################################################################################################
# Find the non-zero entries and their positions
non_zero_indices = np.nonzero(A3)

# Get the non-zero values
non_zero_values = A3[non_zero_indices]

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for value, (x, y) in zip(non_zero_values, zip(*non_zero_indices)):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1
    # print(f"Value: {value}, Position: ({x}, {y}), Quadrant: {quadrant}")

# Display summary statistics
print("\nSummary Statistics in Small Translated:")
for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")

#####################################################################################################
# Find the non-zero entries and their positions
non_zero_indices = np.nonzero(A2)

# Get the non-zero values
non_zero_values = A2[non_zero_indices]

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for value, (x, y) in zip(non_zero_values, zip(*non_zero_indices)):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1
    # print(f"Value: {value}, Position: ({x}, {y}), Quadrant: {quadrant}")

# Display summary statistics
print("\nSummary Statistics in Error:")
for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")

#####################################################################################################
# Find the non-zero entries and their positions

non_zero_indices = np.nonzero(A_diff)

# Get the non-zero values
non_zero_values = A_diff[non_zero_indices]

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for value, (x, y) in zip(non_zero_values, zip(*non_zero_indices)):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1
    # print(f"Value: {value}, Position: ({x}, {y}), Quadrant: {quadrant}")

# Display summary statistics
print(f"\nSummary Statistics in Translate-Error:")
for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")
#####################################################################################################
# Set a tolerance for considering values as equal (adjust as needed)
tolerance = 1e-25

# Use numpy.isclose to create a boolean mask of values that are not equal
difference_mask = ~np.isclose(A1, A2, atol=tolerance)

# Find the indices of the differences using numpy.where
indices = np.where(difference_mask)

# The 'indices' variable now contains the row and column indices where differences exist
print(f"\nSummary Statistics in Translate-Error with tol {tolerance}:")
print(indices)
print(f"Shape = {indices[0].shape}, {indices[1].shape}")

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for x,y in zip(*indices):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1

for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")
#####################################################################################################
nz_A2_ind = np.where((A2 != 0) & (A1 == 0))
print("\nSummary Statistics for entries in error but not in translated:")
print(np.transpose(nz_A2_ind))
print(f"Shape = {nz_A2_ind[0].shape}, {nz_A2_ind[1].shape}")

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for x,y in zip(*nz_A2_ind):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1

for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")

#####################################################################################################

nz_A1_ind = np.where((A1 != 0) & (A2 == 0))
print("\nSummary Statistics for entries in translated but not in error:")
print(np.transpose(nz_A1_ind))
print(f"Shape = {nz_A1_ind[0].shape}, {nz_A1_ind[1].shape}")

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for x,y in zip(*nz_A1_ind):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1

for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")

#####################################################################################################
nz_A3_ind = np.where((A3 != 0) & (A1 == 0))
print("\nSummary Statistics for entries in small translate but not in translated:")
print(np.transpose(nz_A3_ind))
print(f"Shape = {nz_A3_ind[0].shape}, {nz_A3_ind[1].shape}")

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for x,y in zip(*nz_A3_ind):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1

for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")

#####################################################################################################
nz_A2_ind = np.where((A2 != 0) & (A3 == 0))
print("\nSummary Statistics for entries in error but not in small translated:")
print(np.transpose(nz_A2_ind))
print(f"Shape = {nz_A2_ind[0].shape}, {nz_A2_ind[1].shape}")

# Initialize counters for each quadrant
quadrant_counts = {"Quadrant 1": 0, "Quadrant 2": 0, "Quadrant 3": 0, "Quadrant 4": 0}

# Count and categorize the results
for x,y in zip(*nz_A2_ind):
    quadrant = get_quadrant(x, y)
    quadrant_counts[quadrant] += 1

for quadrant, count in quadrant_counts.items():
    print(f"{quadrant}: {count} results")

sliced_translate = A1[9260:,:9260]
sliced_error = A2[9260:,:9260]

np.savetxt("sliced_translate.txt",sliced_translate,"%.0e")
np.savetxt("sliced_error.txt",sliced_error,"%.0e")

print(f"Sum of translated = {np.sum(A1)}")
print(f"Sum of small translated = {np.sum(A3)}")
print(f"Sum of error = {np.sum(A2)}")
print(f"Sum of quad2 translated = {np.sum(sliced_translate)}")
print(f"Sum of quad2 error = {np.sum(sliced_error)}")

