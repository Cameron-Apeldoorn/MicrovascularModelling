from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config, MemoryHandler
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
from classes.GrowthClasses import GrowthHandler
from pathlib import Path
import os
import glob
import re
import json
import numpy as np
import getfem as gf
import sys
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.interpolate import griddata


def load_case_info(Info_Dictionary,case_number):
    path = Path(f"./config/Weights/config_{case_number}.json")
    with open(path, "r") as f:
        growth_params = json.load(f)
    Info_Dictionary.update({case_number:{"x":growth_params["x_position"],"y":growth_params["steepness_value"]}})
    return Info_Dictionary


# Function to extract the numerical part from the filename
def extract_number(filename):
    match = re.search(r'(\d+)$', os.path.splitext(os.path.basename(filename))[0])
    return int(match.group(1)) if match else -1


def load_sprout_metrics(Info_Dictionary,case_number):
    path = Path(f"./outputs/vegf_bifurcation/test_metrics/case_{case_number}")
    pattern = "metrics_for_age_*"
    # Iterate through each file in the folder
    # filenames = sorted(os.listdir(path))
    filenames = sorted(glob.glob(os.path.join(path, pattern)), key=extract_number)
    generation = 1
    for filename in filenames:
        # Check if the path is a file
        print(filename)
        if os.path.isfile(filename):
            print("here")
            # Process the file here
            with open(filename, "r") as f:
                results = json.load(f)
                Info_Dictionary[case_number][f"gen_{generation}"] = results
        generation += 1

    return Info_Dictionary

def load_all_test_results(number_of_cases):
    Info_Dictionary = {}
    for i in range(number_of_cases):
        Info_Dictionary = load_case_info(Info_Dictionary,i)
        Info_Dictionary = load_sprout_metrics(Info_Dictionary,i)

    return Info_Dictionary

def get_x_y(Info_Dictionary,number_of_cases,current_gen):
    x = []
    y = []
    for i in range(number_of_cases):
        if f"gen_{current_gen}" in Info_Dictionary[i].keys():
            x.append(Info_Dictionary[i]["x"])
            y.append(Info_Dictionary[i]["y"])

    X = np.array(x)
    Y = np.array(y)

    return X, Y

def make_and_plot_grid(X,Y,Z,z_string,generation):
    # Create a PyVista structured grid
    # print(f"Attemption to plot {z_string} for generation {generation}")
    # print(f"X = {X}")
    # print(f"Y = {Y}")
    # print(f"Z = {Z}")
    # points = np.c_[X,Y,Z]

    # grid = pv.StructuredGrid(X,Y,Z)
    # grid["values"] = Z

    # # Plot the grid
    # plotter = pv.Plotter()
    # plotter.add_mesh(grid, scalars=grid.points[:, -1], cmap="viridis", show_edges=False, scalar_bar_args={'vertical': True})  # You can choose your desired colormap

    # plotter.add_text(f"{z_string} Surface for Gen {generation}", position="upper_edge", font_size=16, color="black")
    # Create a PyVista PolyData object
    points = np.column_stack((X, Y, Z))
    # point_cloud = pv.PolyData(points)

    # # Add the Z values as a scalar field
    # point_cloud['Z'] = Z

    # # Create a plotter object
    # plotter = pv.Plotter()

    # # Add the point cloud to the plotter
    # plotter.add_mesh(point_cloud, point_size=15, render_points_as_spheres=True, scalar_bar_args={'vertical': 'Z value'})
    # # plotter.show_grid()
    # # Customize the axes labels
    # labels = dict(ztitle=z_string, xtitle="Sigmoid Centre", ytitle="Sigmoid Steepness")
    # plotter.show_grid(**labels)

    # # Set the scale of the axis such that they all match
    # plotter.set_scale(xscale=1, yscale=X.ptp()/Y.ptp(), zscale=X.ptp()/Z.ptp())


    # path = Path(f"./outputs/vegf_bifurcation")
    # file_path = os.path.join(path, f"{z_string} Surface for Gen {generation}.png")
    # plotter.view_isometric()
    # plotter.show(screenshot=file_path)
    # Create a grid of points where you want to interpolate
    xi = np.linspace(X.min(), X.max(), 100)
    yi = np.linspace(Y.min(), Y.max(), 100)
    xi, yi = np.meshgrid(xi, yi)

    # Interpolate
    zi = griddata((X, Y), Z, (xi, yi), method='linear')

    plt.figure()
    plt.contourf(xi, yi, zi, levels=15, cmap='RdBu_r')
    plt.scatter(X, Y, c=Z, edgecolor='k', cmap='RdBu_r' )
    plt.colorbar(label='Z value')
    plt.xlabel('Sigmoid Centre')
    plt.ylabel('Sigmoid Steepness')
    plt.title(f"{z_string} for Gen {generation}")
    plt.savefig(f"{z_string} for Gen {generation}.png")
    plt.show()
    plt.close()
    return

def get_Z_value(output_string, generation, Info_Dictionary, number_of_cases, result_type="mean"):
    Z = []
    for i in range(number_of_cases):
        if f"gen_{generation}" in Info_Dictionary[i].keys():
            z = Info_Dictionary[i][f"gen_{generation}"][output_string]
            if output_string in ["Bending of Sprouts","Length of Sprouts"]:
                if result_type == "mean":
                    if not z:
                        z = 0
                    else:
                        z = np.mean(z)
                elif result_type == "max":
                    if not z:
                        z = 0
                    else:
                        z = np.max(z)
                Z.append(z)
            elif output_string == "Oxygen Tension of Sprouts":
                z_flat = [item[0][0] for item in z]
                if result_type == "mean":
                    if not z:
                        z = 0
                    else:
                        z = np.mean(z_flat)
                elif result_type == "max":
                    if not z:
                        z = 0
                    else:
                        z = np.max(z_flat)
                Z.append(z)
            else:
                Z.append(z)
    
    Z = np.array(Z)
    
    return Z

def get_mixed_Z_value(list_of_outputs, output_1_pos, output_2_pos, Info_Dictionary, number_of_cases, generation):
    # returns output_1 / output_2
    Z = []
    for i in range(number_of_cases):
        if f"gen_{generation}" in Info_Dictionary[i].keys():
            z1 = Info_Dictionary[i][f"gen_{generation}"][list_of_outputs[output_1_pos]]
            z2 = Info_Dictionary[i][f"gen_{generation}"][list_of_outputs[output_2_pos]]
            z = z1/z2
            Z.append(z)

    Z = np.array(Z)
    return Z

def output_keys():
    list_of_output_keys = ["Number of Sprouts Generated","Number of Sprouts Failed","Number of Sprouts Passed",\
        "Bending of Sprouts", "Length of Sprouts", "Oxygen Tension of Sprouts","Starting Surface","Ending Surface",\
        "Starting Oxygen Level"]
    return list_of_output_keys

def main():
    keys = output_keys()
    number_of_tests = 500
    number_of_generations = 4
    Info = load_all_test_results(number_of_tests)
    for i in range(1,number_of_generations+1):
        X,Y = get_x_y(Info,number_of_tests,i)
        for key in keys:
            if key in ["Bending of Sprouts","Length of Sprouts","Oxygen Tension of Sprouts"]:
                result_type = "mean"
                Z = get_Z_value(key,i,Info,number_of_tests,result_type)
                make_and_plot_grid(X,Y,Z,key+" (Mean)",i)
                result_type = "max"
                Z = get_Z_value(key,i,Info,number_of_tests,result_type)
                make_and_plot_grid(X,Y,Z,key+" (Max)",i)
            else:
                Z = get_Z_value(key,i,Info,number_of_tests)
                make_and_plot_grid(X,Y,Z,key,i)
    for i in range(1,number_of_generations+1):
        X,Y = get_x_y(Info,number_of_tests,i)
        Z = get_mixed_Z_value(keys,2,0,Info,number_of_tests,i)
        make_and_plot_grid(X,Y,Z,"Proportion of Sprouts that Anastomose",i)
        Z = get_mixed_Z_value(keys,7,6,Info,number_of_tests,i)
        make_and_plot_grid(X,Y,Z,"Proportional Change in Surface Area",i)
        Z = get_mixed_Z_value(keys,8,6,Info,number_of_tests,i)
        make_and_plot_grid(X,Y,Z,"Oxygen per Surface Area before Growth",i)
    return

if __name__ == "__main__":
    main()


