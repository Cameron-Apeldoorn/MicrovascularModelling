import json
import os

config_file = {
  "PATH": {
      "NODE_LIST_PATH": "./tree_files",
      "SEGMENT_LIST_PATH": "./tree_files",
      "JUNCTION_LIST_PATH": "./tree_files",
      "MATRIX_A_PATH": "./config/matrix_a_file",
      "VECTOR_B_PATH": "./config/vector_b_path",
      "VECTOR_X_PATH": "./config/vector_x_path",
      "MESH_PATH": "./meshes"
  },
  "AGE": {
      "LAST_AGE": 0
  },
  "1D_CONDITIONS": {
    "num_cells": 20,
    "pressure_inlet": 32, 
    "pressure_outlet": 28.5, 
    "haematocrit_inlet": 0.45, 
    "wall_hydraulic_conductivity": 1e-12, 
    "kappa1": 0.5,
    "solubility_O2": 3.1e-5,
    "diffusivity_O2": 2.18e-9,
    "half_saturation": 38,
    "hill_exponent": 3,
    "P_O2_in": 96,
    "P_O2_out": 35,
    "beta_ov": 0
  },
  "3D_CONDITIONS": {
    "num_cells": 20,
    "distant_pressure": -1, 
    "boundary_conductivity": 5e-11, 
    "tissue_hydraulic_conductivity": 1e-18, 
    "interstitial_viscosity": 1.2e-3, 
    "wall_hydraulic_conductivity": 1e-12, 
    "oncotic_gradient": 25,
    "tissue_diffusion_coefficient_O2": 1.94e-9,
    "consumption_rate_O2": 2.33e-3,
    "michaelis_menten_constant": 1,
    "tissue_solubility_O2": 3.83e-5,
    "beta_ot": 0,
    "far_field_O2": 0,
    "wall_O2_permeability": 4.75e-4, 
    "O2_reflection": 0
  },

  "GROWTH_PARAMETERS": {
    "search_radius": 15e-6,
    "step_size": 5e-6, 
    "sprout_growth_limit": 30e-5, 
    "inhibition_range": 90e-6, 
    "activation_threshold": 0.1, 
    "stochastic": False, 
    "growth_anastomosis_boundary": 2.4,
    "boundary_steepness": 5.0,
    "flow_volume_ratio": 1.2,
    "size_change_alpha": 4e-6,
    "r_min": 0.2e-6,
    "r_max": 30e-6,
    "r_base": 3e-6,
    "k_x": 0.015, 
    "k_up": 0.25,
    "sprouting_strategy": 4,
    "adaptation_strategy": 1,
    "pressure_strategy": 1
  },
  "RUN_PARAMETERS": {
    "cylinder_test": 0,
    "predefined_mesh": 0,
    "growth_type": 1,
    "mesh_path": "./box.msh",
    "output_path": "./outputs",
    "test_name": "vessel_test",
    "initial_geometry": "bifurcation"
  }
}

# Specify the subfolder and file name
subfolder1 = "./config"
subfolder2 = "Cases"
subfolder_path = os.path.join(subfolder1,subfolder2)

# ENTER THE CONFIG NAME HERE
file_name = "single_growth.json"
file_path = os.path.join(subfolder_path, file_name)


# Save the dictionary to the JSON file in the subfolder
with open(file_path, "w") as file:
    json.dump(config_file, file, indent=4)

print(f"Data saved to {file_path}")