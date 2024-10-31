import getfem as gf # type: ignore
import numpy as np # type: ignore
import os
import copy
import json
import time
from classes.ConfigClass import Config
from classes.GeometryClasses import Tree, Tissue, Sprout, GraphRepresentation, Visualizer
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from scipy.spatial.transform import Rotation as R # type: ignore
import pyvista as pv # type: ignore
from typing import List, Dict, Tuple, Union
import math
import matplotlib.pyplot as plt

class GrowthHandler():
    """
    A class used to handle the growth process in response to the existing VEGF field.

    ----------
    Class Attributes
    ----------

    ----------
    Instance Attributes
    ----------
    tree : object
        An object containing a Tree class instance.

    sprout_dict : dictionary
        A dictionary containing Sprout class instances.

    vtx : numpy array
        A numpy array containing the information 

    ----------
    Class Methods
    ----------      

    ----------
    Instance Methods
    ----------  
    save_file(filepath)
        Saves class instance to file

    add_tissue(x_values, y_values, z_values, num_cells, cell_type, tissue_id = None)
        Adds a new Tissue instance to the handler

    grow_older()
        Increment the tissue age

    volume(tissue_id, verbose = False)
        Returns the volume of a tissue instance

    count_tissue()
        Returns the length of the tissue dictionary

    current_tissue()
        Returns the tissue which is currently most recent
    
    """

    def __init__(self, tree:Tree, mat_handler:MatrixHandler, solver:MatrixSolver, tissue:Tissue, config:Config):
        self.tree = tree
        self.tissue = tissue
        self.mim = mat_handler.getfem_handler_3D.mim
        self.getfem_handler_3D = mat_handler.getfem_handler_3D
        self.getfem_handler_1D = mat_handler.getfem_handler_1D
        self.solver = solver
        
        self.filepath = mat_handler.filepath
        self.run_name = mat_handler.run_name

        self.mat_handler = mat_handler

        self.cells_1D = config.config_access["1D_CONDITIONS"]["num_cells"]
        self.logger = config.logger
        _,_,_,_,self.run_name = config.parse_run()
        self.output_path = os.path.join(config.return_filepath("output"),config.test_name)
        self.config = config

        self.l1 = 5e-5
        self.l2 = 0

        self.activate_visualisation()

        self.step_size = 5e-6
        self.sprout_growth_limit = 30e-5
        self.generation = 0
        self.age = 0
        self.sigmoid_center = config.growth_params["x_position"]
        self.sigmoid_steepness = config.growth_params["steepness_value"]
        

        self.reset_phase()
        self.reset_phase2()

        self.set_weighting_eval_metric_max()

    def _get_growth_info(self):
        self.vtx = self.mat_handler.solution_vegf["vtx"]
        self.vtfem = self.mat_handler.vtfem
        self.otx = self.mat_handler.solution_oxygen["otx"]
        self.otfem = self.mat_handler.vtfem

    def _initialize_statistics(self):
        self.total_num_generated_sprouts = 0
        self.total_num_failed_sprouts = 0
        self.sucessful_sprout_length_list = []
        self.sucessful_sprout_bend_list = []
        self.sucessful_sprout_delta_q_list = []
        self.tree_starting_surface = self.tree.get_network_surface()
        self.starting_oxygen_satisfaction = self.calculate_norm_of_o2_field()

    def load_growth_case(self):
        data = self.config.growth_params
        self.test_name = data["test_name"]
        self.x_position = data["x_position"]
        self.steepness_value = data["steepness_value"]

        return 
    
    def set_test_name(self,name:str):
        self.test_name = name
        return

    def activate_visualisation(self):
        self.visualisation_state = True
        return
    
    def deactivate_visualisation(self):
        self.visualisation_state = False
        return

    def set_weighting_eval_metric_max(self):
        self.weighting_evaluation_metric = "max"
        return
    
    def set_weighting_eval_metric_acculmulate(self):
        self.weighting_evaluation_metric = "acculmulate"
        return

    def reset_phase(self):
        self.phase = 0
        self.sprout_growth_amount = 0
        self.plotter = None
        self.first = True
        self.inital_keys = []
        self.initial_geo = []
        self.fused_sprouts_geometry = []

    def reset_phase2(self):
        self.phase2 = 0
        self.growth_vector_dict = {}

    def sample_nodes(self, polling_rate=11, verbose=False) -> np.array:
        if self.phase != 0:
            raise ValueError("sample_nodes should be the first method called in a sequence. If starting a new growth sequence first use .reset_phase()")

        if verbose:
            self.logger.log("################## BEGINNING NODE SAMPLING ##################")

        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("vt", self.vtfem)
        model.set_variable("vt", self.vtx)

        used_ids = []
        master_points = []
        segment_ids = []

        for keys in self.tree.segment_dict.keys():
            # Retrieve the node positions
            node_1_id = self.tree.segment_dict[keys].node_1_id
            node_2_id = self.tree.segment_dict[keys].node_2_id

            node_1_pos = self.tree.node_dict[node_1_id].location()
            node_2_pos = self.tree.node_dict[node_2_id].location()

            # Generate the points to add to the mesh
            local_points = np.linspace(node_1_pos,node_2_pos, polling_rate)

            # Add used ids to the used 1D list
            if node_1_id in used_ids:
                local_points = local_points[1:]
            else:
                used_ids.append(node_1_id)
            if node_2_id in used_ids:
                local_points = local_points[:-2]
            else:
                used_ids.append(node_2_id)

            master_points.extend(local_points)
            # Store the segment ID for each point
            segment_ids.extend([keys] * len(local_points))
        
        location_array = np.array(master_points)
        loc_col = np.hsplit(location_array,3)

        # location_values = model.interpolation("vt", location_array)
        # location_values = gf.compute_interpolate_on(self.vtfem,self.vtx,location_array)
        if verbose:
            self.logger.log("DISPLAYING LOCATION ARRAY")
            self.logger.log(loc_col)

        score = self.calculate_sprouting_score(loc_col)
        segment_ids = np.array(segment_ids)[:,np.newaxis]
        if verbose:
            self.logger.log(f"Maximum Score = {np.max(score)}")
            self.logger.log(f"Minimum Score = {np.min(score)}")
            self.logger.log(f"Mean Score = {np.mean(score)}")
            self.logger.log(f"Median Score = {np.median(score)}")

        self.samples = np.hstack((loc_col[0],loc_col[1],loc_col[2], score, segment_ids))
        self.phase = 1

        if verbose:
            self.logger.log("DISPLAYING SAMPLES")
            self.logger.log(self.samples)
            self.logger.log("################## ENDING NODE SAMPLING ##################")
            
        return self.samples

    def calculate_sprouting_score(self, location:np.ndarray, stochastic:bool=False) -> np.ndarray:
        # This function evalueates the score used to calculate the location of our sprouts.
        # Contibuting components are VEGF Exposure, Oxygen Tension, Stochastic Sensitivity

        # Sample local vegf values in 3D based on points in the 1D
        location_vegf_values = self.sample_vegf_values(location)

        # Sample local oxygen values in the 3D based on points in the 1D
        location_oxygen_values = self.sample_oxygen_values(location)
        self.oxygen_tension_estimate = self.oxygen_to_venousness(location_oxygen_values)
        
        # Calculate a combined score
        score = location_vegf_values * self.oxygen_tension_estimate
        if stochastic:
            # Generate random noise with values between 0.8 and 1.2
            noise = np.random.uniform(0.8, 1.2, size=location_vegf_values.shape)
            score = score * noise

        return score


    def sample_vegf_values(self, location:np.ndarray) -> np.ndarray:
        Mi = gf.asm_interpolation_matrix(self.vtfem,location)
        location_vegf_values = Mi.mult(self.vtx)
        location_vegf_values = np.array(location_vegf_values[:,np.newaxis])
        return location_vegf_values

    def sample_oxygen_values(self, location:np.ndarray) -> np.ndarray:
        Mi = gf.asm_interpolation_matrix(self.otfem,location)
        location_o2_values = Mi.mult(self.otx)
        location_o2_values = np.array(location_o2_values[:,np.newaxis])
        self.o2_values = location_o2_values
        return location_o2_values

    def calculate_norm_of_o2_field(self) -> float:
        l1_norm = gf.asm('generic', self.mim, 0, 'u', -1, 'u', 1, self.otfem, self.otx)
        # self.logger.log(f"l1 norm {l1_norm}")
        # l2_norm = gf.compute_L2_norm(self.otfem,self.otx,self.mim)
        return l1_norm


    def oxygen_to_venousness(self,arr):
        # This function takes an array of evaluated oxygen values and returns an estimate of how venous the the vessel is.
        # Find the maximum values in the array
        self.max_val = np.max(arr)
        
        # Transform and scale the array
        transformed_arr = (arr) / (self.max_val)
        
        # Invert the array so that the highest value becomes 0 and the lowest value becomes 1
        inverted_arr = 1 - transformed_arr
        
        return inverted_arr

    def sample_vegf_gradient(self,location:np.ndarray, verbose=False) -> np.ndarray:
        mesh3D = self.vtfem.mesh()
        mf_du = gf.MeshFem(mesh3D, 1)
        mf_du.set_fem(gf.Fem('FEM_PK_DISCONTINUOUS(3,0)'))

        loc_col = np.hsplit(location,3)

        grad_field = gf.compute_gradient(self.vtfem,self.vtx,mf_du)
        gradient = gf.compute_interpolate_on(mf_du, grad_field, loc_col)

        if verbose:
            self.logger.log("################## SAMPLING VEGF GRADIENT ##################")
            self.logger.log("SAMPLING LOCATION")
            self.logger.log(loc_col)
            self.logger.log("LOCAL GRADIENT")
            self.logger.log(gradient)
            self.logger.log("################## SAMPLING VEGF COMPLETE ##################")

        return gradient

    def calculate_attraction_field(self, solver:MatrixSolver,save=True):
        existing_sprout_keys = list(self.sprout_dict.keys())
        existing_inhibitors = self.processed_samples[existing_sprout_keys]
        self.tree.set_and_propagate_inhibition(existing_inhibitors)
        self.x_tree, self.x_sprouts = solver.solve_attractor_field(self.sprout_dict)
        if save:
            self.getfem_handler_3D.save_attraction_field(self.output_path,self.run_name,self.getfem_handler_3D.attractor_element,self.x_tree,self.x_sprouts,self.age)

        return self.x_tree, self.x_sprouts

    def sample_vessel_attractor_gradient(self,location:np.ndarray, x_tree:np.ndarray, verbose=False) -> np.ndarray:
        mesh3D = self.vtfem.mesh()
        mf_du = gf.MeshFem(mesh3D, 1)
        mf_du.set_fem(gf.Fem('FEM_PK_DISCONTINUOUS(3,0)'))

        loc_col = np.hsplit(location,3)

        grad_field = gf.compute_gradient(self.vtfem,x_tree,mf_du)
        gradient = gf.compute_interpolate_on(mf_du, grad_field, loc_col)

        if verbose:
            self.logger.log("################## SAMPLING VESSEL ATTRACTOR GRADIENT ##################")
            self.logger.log("SAMPLING LOCATION")
            self.logger.log(loc_col)
            self.logger.log("LOCAL GRADIENT")
            self.logger.log(gradient)
            self.logger.log("################## SAMPLING VESSEL ATTRACTOR COMPLETE ##################")

        return gradient

    def sample_tip_attractor_gradient(self,location:np.ndarray, x_sprouts:dict, sprout_id:int, verbose=False) -> np.ndarray:
        mesh3D = self.vtfem.mesh()
        mf_du = gf.MeshFem(mesh3D, 1)
        mf_du.set_fem(gf.Fem('FEM_PK_DISCONTINUOUS(3,0)'))

        loc_col = np.hsplit(location,3)

        sprout_gradient = {}
        other_sprouts = {point_id: gradient for point_id, gradient in x_sprouts.items() if point_id != sprout_id}
        for key in other_sprouts.keys():
            x_sprout = x_sprouts[key]
            grad_field = gf.compute_gradient(self.vtfem,x_sprout,mf_du)
            gradient = gf.compute_interpolate_on(mf_du, grad_field, loc_col)

            if verbose:
                self.logger.log(f"################## SAMPLING TIP {key} ATTRACTOR GRADIENT ##################")
                self.logger.log("SAMPLING LOCATION")
                self.logger.log(loc_col)
                self.logger.log("LOCAL GRADIENT")
                self.logger.log(gradient)
                self.logger.log(f"################## SAMPLING TIP {key} ATTRACTOR COMPLETE ##################")

            sprout_gradient.update({key:gradient})

        return sprout_gradient


    def process_samples(self, samples:Union[List,None]=None, inhibition_range=90e-6, activation_threshold=0.1, verbose=False) -> Tuple[List, int]:
        # Inhibition range is currently set at approximately 2 endothelial cells length
        if self.phase != 1:
            raise ValueError("process_samples requires locations sampled from the 1D space. As such it must be called after sample_nodes().")
        if samples is None:
            samples = self.samples

        # Step 1: Order rows by value (highest to lowest)
        sorted_indices = np.argsort(samples[:, 3])[::-1] # type: ignore
        sorted_array = samples[sorted_indices] # type: ignore

        # Add a 5th column to capture markings
        # Create a column of zeros
        zeros_column = np.zeros((sorted_array.shape[0], 1))

        # Add the zeros_column to the original array along axis=1
        sorted_array = np.hstack((sorted_array, zeros_column))
        # Initialize Inhibition
        passed_array = sorted_array[sorted_array[:, -1] == 1]
        inhibition_dict = self.tree.set_and_propagate_inhibition(passed_array,inhibition_range)
        inhibitor_signal = self.tree.measure_inhibition_signal(sorted_array,passed_array,inhibition_dict,inhibition_range)
        mask = (inhibitor_signal == 1) & (sorted_array[:, -1] != 1)
        sorted_array[mask, -1] = -1


        # Initialize an index to keep track of the top rows
        current_top_row = 0
        num_passed = 0

        if verbose:
            self.logger.log("################## BEGINNING SAMPLE PROCESSING ##################")
            self.logger.log("DISPLAYING SORTED SAMPLES")
            self.logger.log(sorted_array)


        while current_top_row < sorted_array.shape[0] and sorted_array[current_top_row, 3] > activation_threshold: 
            if sorted_array[current_top_row, -1] == 0:
                if self.tree.length(sorted_array[current_top_row,4]) < self.step_size/2:
                    sorted_array[current_top_row, -1] = -1
                else:
                    # Step 2: Add a 5th column with value 1 to the top row
                    sorted_array[current_top_row, -1] = 1

                    # Increment the number of passed points
                    num_passed += 1

                    # Step 3: Propagate the inhibition signal
                    passed_array = sorted_array[sorted_array[:, -1] == 1]
                    # self.logger.log(sorted_array[:, -1] == 1)
                    inhibition_dict = self.tree.set_and_propagate_inhibition(passed_array,inhibition_range)

                    # Step 4: Measure the signal at all points being sampled
                    inhibitor_signal = self.tree.measure_inhibition_signal(sorted_array,passed_array,inhibition_dict,inhibition_range)
                    #self.logger.log(inhibitor_signal)
                    
                    # Step 5: Search in a radius and mark points within the radius with -1 in the 5th row
                    # top_row_position = sorted_array[current_top_row, :3]
                    # distances = np.linalg.norm(sorted_array[:, :3] - top_row_position, axis=1)
                    mask = (inhibitor_signal == 1) & (sorted_array[:, -1] != 1)
                    sorted_array[mask, -1] = -1

            # Move to the next top remaining row
            current_top_row += 1

        # Extract passed rows into a new array
        passed_array = sorted_array[sorted_array[:, -1] == 1]
        self.processed_samples = passed_array
        self.num_passed = num_passed
        self.phase = 2

        if verbose:
            self.logger.log(f"NUM PASSED SAMPLES: {num_passed}")
            self.logger.log("DISPLAYING PASSED SAMPLES")
            self.logger.log(passed_array)
            self.logger.log("################## ENDING SAMPLE PROCESSING ##################")

        if num_passed == 0:
            raise ValueError("There were no locations that passed the process under current conditions.")

        return passed_array, num_passed

    # def _check_inhibition_value(self):

    def make_sprout_bases(self, corrective_step=0.1,location_tol=2.5e-6, verbose=False) -> Dict:
        if self.phase != 2:
            raise ValueError("make_sprout_bases requires a processed array of locations sampled from the 1D space. As such it must be called after process_samples.")

        if verbose:
            self.logger.log("################## MAKING SPROUT BASES ##################")

        self.base_nodes = {}
        a = corrective_step
        
        for sprouts in range(self.num_passed):
            if verbose:
                self.logger.log(f"######## Sprout {sprouts} ########")
            location = self.processed_samples[sprouts,:3]
            segment_id = self.processed_samples[sprouts,4]

            node_1_id = self.tree.segment_dict[segment_id].node_1_id
            node_2_id = self.tree.segment_dict[segment_id].node_2_id
            node_1_loc, node_2_loc = self.tree.get_segment_node_locations(segment_id)

            if verbose:
                self.logger.log(f"Creating Sprout at location: {location}")
                self.logger.log(f"Sprout is on segment {segment_id} with nodes at: {node_1_loc} and {node_2_loc}")

            if np.linalg.norm(np.array(node_1_loc)-np.array(location)) < location_tol:
                if verbose:
                        self.logger.log(f"Sprout on node 1")
                        self.logger.log(f"Bifurcation check: {self.tree.check_node_in_junction(node_1_id)}, Internal Check: {not self.tree.check_node_internal(node_1_id)}")
                if self.tree.check_node_in_junction(node_1_id) or not self.tree.check_node_internal(node_1_id):
                    component1 = [element * (1-a) for element in node_1_loc]
                    component2 = [element * a for element in node_2_loc]
                    corrected_loc = [x + y for x, y in zip(component1, component2)]
                    new_node_id, seg_ids = self.tree.break_segment(segment_id, corrected_loc)
                    self._update_segment_ids_after_breaking(seg_ids)
                    self._update_vessel_dict_info(seg_ids)
                    self.base_nodes.update({sprouts:{"id":new_node_id,"new":True}})
                    self.processed_samples[sprouts,:3] = corrected_loc
                    if verbose:
                        self.logger.log(f"New Node generated at: {corrected_loc}")
                        self.logger.log(f"Length of broken segments: {self.tree.length(seg_ids[0]):.4g} and {self.tree.length(seg_ids[1]):.4g}")
                else:
                    self.base_nodes.update({sprouts:{"id":node_1_id,"new":False}})
                    if verbose:
                        self.logger.log(f"Old Node utilized at: {node_1_loc}")
            elif np.linalg.norm(np.array(node_2_loc)-np.array(location)) < location_tol:
                if verbose:
                        self.logger.log(f"Sprout on node 2")
                        self.logger.log(f"Bifurcation check: {self.tree.check_node_in_junction(node_2_id)}, Internal Check: {not self.tree.check_node_internal(node_2_id)}")
                if self.tree.check_node_in_junction(node_2_id) or not self.tree.check_node_internal(node_2_id):
                    component1 = [element * (1-a) for element in node_2_loc]
                    component2 = [element * a for element in node_1_loc]
                    corrected_loc = [x + y for x, y in zip(component1, component2)]
                    new_node_id, seg_ids = self.tree.break_segment(segment_id, corrected_loc)
                    self._update_segment_ids_after_breaking(seg_ids)
                    self._update_vessel_dict_info(seg_ids)
                    self.base_nodes.update({sprouts:{"id":new_node_id,"new":True}})
                    self.processed_samples[sprouts,:3] = corrected_loc
                    if verbose:
                        self.logger.log(f"New Node generated at: {corrected_loc}")
                        self.logger.log(f"Length of broken segments: {self.tree.length(seg_ids[0]):.4g} and {self.tree.length(seg_ids[1]):.4g}")
                else:
                    self.base_nodes.update({sprouts:{"id":node_2_id,"new":False}})
                    if verbose:
                        self.logger.log(f"Old Node utilized at: {node_2_loc}")
            else:
                new_node_id, seg_ids = self.tree.break_segment(segment_id, location)
                self._update_segment_ids_after_breaking(seg_ids)
                self._update_vessel_dict_info(seg_ids)
                self.base_nodes.update({sprouts:{"id":new_node_id,"new":True}})
                if verbose:
                    self.logger.log(f"Location not near existing nodes.")
                    self.logger.log(f"New Node generated at: {location}")
                    self.logger.log(f"Length of broken segments: {self.tree.length(seg_ids[0]):.4g} and {self.tree.length(seg_ids[1]):.4g}")

        self.phase = 3
        if verbose:
            self.logger.log("################## SPROUT BASES MADE ##################")

        return self.base_nodes

    def _update_segment_ids_after_breaking(self,seg_ids:List):
        original_id, new_id = seg_ids
        indices = [index for index, value in enumerate(self.processed_samples[:,4]) if value == original_id]
        for index in indices:
            point = self.processed_samples[index,:3]
            if self._is_point_on_segment(original_id,point):
                self.processed_samples[index,4] = original_id
            elif self._is_point_on_segment(new_id,point):
                self.processed_samples[index,4] = new_id
                # self.logger.log(f"Point on Segment {original_id}, corrected to Segment {new_id}")
            else:
                raise ValueError("Point not on either segment: Segment break correction error")
        return
        
    def _update_vessel_dict_info(self,seg_ids:list):
        if len(seg_ids)==2:
            id_output = self._find_id_sublist(self.vessel_dict_new,seg_ids[0])
            if not id_output is None:
                key,_ = id_output
                self.vessel_dict_new[key].append(seg_ids[1])
        return
        
            

    def _is_point_on_segment(self,seg_id,point):
        node_1_loc, node_2_loc = self.tree.get_segment_node_locations(seg_id)

        line_vec = node_2_loc - node_1_loc # type: ignore
        line_len = np.linalg.norm(line_vec)

        line_1_vec = node_2_loc - point
        line_1_len = np.linalg.norm(line_1_vec)

        line_2_vec = node_1_loc - point
        line_2_len = np.linalg.norm(line_2_vec)

        # if the sum of the distances between a point and the two ends of the line equals the distance between the two ends of the line then the point is on the line.
        if np.isclose(line_len,line_1_len+line_2_len):
            return True
        else:
            return False
        
        

    def make_sprouts(self, verbose=False) -> Dict:
        if self.phase != 3:
            raise ValueError("make_sprouts requires the establishment of sprout bases. As such it must be called after using make_sprout_bases.")
        self.sprout_dict = {}
        self.sprout_data = {}

        if verbose:
            self.logger.log("################## MAKING SPROUT OBJECTS ##################")

        for sprouts in self.base_nodes.keys():
            loc = self.processed_samples[sprouts,:3]
            oxygen_tension = 1 - (self.sample_oxygen_values(loc) / (self.max_val))
        
            new_sprout = Sprout(None,self.processed_samples[sprouts,:3],self.processed_samples[sprouts,4],\
                self.tree,self.base_nodes[sprouts]["id"],oxygen_tension)
            self.sprout_dict.update({sprouts:new_sprout})
            self.sprout_data.update({sprouts:{"vegf_acculmulation":[],"growth_weighting":[],"min_dist":[],"macrophage_weighting":[]}})
            self.total_num_generated_sprouts += 1

        self.phase = 4

        if verbose:
            self.logger.log("################## SPROUT OBJECTS MADE ##################")

        return self.sprout_dict
    
    @staticmethod
    def _grad_to_vector_normalized(grad):
        vec = grad.flatten()
        norm = np.linalg.norm(vec)
        if norm < 1e-16:
            return vec
        vec /= norm
        return vec

    @staticmethod
    def _adjust_secondary_vector(primary, secondary, max_angle):
        # Normalize primary and secondary
        primary /= np.linalg.norm(primary)
        secondary /= np.linalg.norm(secondary)

        max_angle_radians = np.radians(max_angle)
        # Calculate the axis of rotation using the cross product of primary and secondary
        axis = np.cross(primary, secondary)
        axis /= np.linalg.norm(axis)  # Normalize the axis vector
        
        # Construct the rotation matrix using the Rodrigues' rotation formula
        I = np.identity(3)
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        rotation_matrix = I + np.sin(max_angle_radians) * K + (1 - np.cos(max_angle_radians)) * np.dot(K, K)
        
        # Rotate the primary vector to get the adjusted secondary vector
        adjusted_secondary = np.dot(rotation_matrix, primary)
        
        return adjusted_secondary

    @staticmethod
    def add_stochastic_noise(input_vector, max_angle_degrees):
        # Normalize the input vector
        input_vector = input_vector / np.linalg.norm(input_vector)

        # Convert the maximum angle to radians
        max_angle = np.radians(max_angle_degrees)

        # Generate random spherical coordinates
        theta = np.arccos(2 * np.random.uniform(0, 1) - 1)
        phi = np.random.uniform(0, 2 * np.pi)

        # Calculate the rotation axis from spherical coordinates
        rotation_axis = np.array([np.sin(theta) * np.cos(phi),
                                np.sin(theta) * np.sin(phi),
                                np.cos(theta)])

        # Generate a random rotation angle within the specified maximum angle
        rotation_angle = np.random.uniform(0, max_angle)

        # Create the rotation matrix for the random rotation
        rotation_matrix = R.from_rotvec(rotation_angle * rotation_axis)

        # Apply the rotation to the input vector
        rotated_vector = rotation_matrix.apply(input_vector)

        # Return the rotated vector
        return rotated_vector



    def grow_sprout(self,sprout_id,stochastic=False,verbose=False):
        if self.phase != 4:
            raise ValueError("grow_sprout requires the establishment of the sprouts. As such it must be called after using make_sprouts.")
        if self.phase2 != 0:
            raise ValueError("grow_sprout is the first step in the secondary loop. Call the sprout growth methods in sequence.")

        if verbose:
            self.logger.log("################## GROWING SPROUT ##################")
            self.logger.log(f"Growing Sprout: {sprout_id}")
        beta_used = False
        gamma_used = False
        anastomotic_force_vector = 0
        normalized_macrophage_vector = 0

        loc = self.sprout_dict[sprout_id].get_tip_loc()
        step_size = self.step_size

        vec = np.array([0.0,0.0,0.0])
        alpha_weight, beta_weight, gamma_weight = self._evaluate_weighting(sprout_id)

        # VEGF contribution to growth step
        vegf_gradient = self.sample_vegf_gradient(loc)
        vec_vegf = self._grad_to_vector_normalized(vegf_gradient)
        
        # self.logger.log(f"vec_vegf = {vec_vegf}")
        alpha_vec = alpha_weight * vec_vegf
        vec += alpha_vec
        

        """ # Attractor Signal Component -> Now replaced with generalized anastomotic force.
        # Vessel attractant contribution to growth step
        # UTILIZE VESSEL ATTRACTOR GRADIENT ALONGSIDE GENERALIZED ANASTOMOTIC
        if beta_weight >= 0.2:
            vessel_gradient = self.sample_vessel_attractor_gradient(loc,self.x_tree)
            vec_vessel = self._grad_to_vector_normalized(vessel_gradient)
            vec += beta_weight * vec_vessel
        

        # # Other tip cells attractant contribution to growth step
        # tip_gradients = self.sample_tip_attractor_gradient(loc,self.x_sprouts,sprout_id)
        # if len(tip_gradients.keys()) > 0:
        #     gamma_weight = 1/len(tip_gradients.keys())
        #     for key in tip_gradients.keys():
        #         vec_tip = self._grad_to_vector_normalized(tip_gradients[key])
        #         # self.logger.log(f"vec_tip = {vec_tip}")
        #         vec += gamma_weight * vec_tip """

        min_dist = np.inf
        if len(self.sprout_dict) > 1:
            anastomotic_force_vector, dist = self.generalized_anastomotic_force(sprout_id)
            beta_vec = beta_weight * anastomotic_force_vector
            vec += beta_vec
            beta_used = True
            if dist < min_dist:
                min_dist = dist
        elif verbose:
            self.logger.log("Generalized anastomotic force excluded due to no other tips")

        # Macrophage Component Contribution.
        if self.sprout_dict[sprout_id].check_has_macrophage():
            self.macrophage_reevaluation(sprout_id)
        if not self.sprout_dict[sprout_id].check_has_macrophage():
            self.macrophage_connection_finder(sprout_id)
        if self.sprout_dict[sprout_id].check_has_macrophage():
            normalized_macrophage_vector, dist_to_target = self.macrophage_action_contribution(sprout_id)
            gamma_vec = gamma_weight * normalized_macrophage_vector
            vec += gamma_vec
            gamma_used = True

            if dist_to_target < min_dist:
                min_dist = dist_to_target
        

        # normalize vector
        vec /= np.linalg.norm(vec)


        if verbose:
            self.logger.log("TOTAL GRADIENT VECTOR")
            self.logger.log(vec)
            self.logger.log("VEGF COMPONENT")
            self.logger.log(alpha_weight * vec_vegf)
            if beta_used:
                self.logger.log("GENERALIZED ANASTOMOTIC COMPONENT")
                self.logger.log(beta_weight * anastomotic_force_vector)
            if gamma_used:
                self.logger.log("MACROPHAGE OVERRIDE COMPONENT")
                self.logger.log(gamma_weight * normalized_macrophage_vector)

        # PROBLEM HERE?
        # if self.sprout_dict[sprout_id].get_sprout_age() > 1:
        #     angle, primary_vector, base_case = self.sprout_dict[sprout_id].calculate_angle(vec)
        #     if verbose:
        #         self.logger.log(f"Angle of segments to gradient: {angle}")

        #     max_angle = 80
        #     stochastic_angle = 5
        #     if angle < max_angle:
        #         if verbose:
        #             self.logger.log(f"Angle adjusted to: {max_angle}")
        #         vec = self._adjust_secondary_vector(primary_vector,vec,max_angle)

            # if stochastic:
            #     random_factor = np.random.random()
            #     random_angle = 2*stochastic_angle*random_factor - stochastic_angle
            #     if verbose:
            #         self.logger.log(f"Applying stochastic adjustment of: {random_angle}")
            #     vec = self.add_stochastic_noise(primary_vector,stochastic_angle)

        

        step_loc = loc + step_size*vec
        self.sprout_dict[sprout_id].add_step(step_loc)
        # Update Sprout-Sprout macrophage location reference
        # This is technically in the wrong location as it should be updated for other sprouts after a growth instance.
        if self.sprout_dict[sprout_id].check_has_macrophage():
            if self.sprout_dict[sprout_id].macrophage_connection["type"] == "Sprout":
                target_id = self.sprout_dict[sprout_id].macrophage_connection["id"]
                self.sprout_dict[target_id].macrophage_connection["position"] += 1

        current_sprout_growth_dict = {}
        current_sprout_growth_dict.update({"alpha":alpha_vec})

        if beta_used is True:
            current_sprout_growth_dict.update({"beta":beta_vec}) # type: ignore
        if gamma_used is True:
            current_sprout_growth_dict.update({"gamma":gamma_vec}) # type: ignore
        
        self.growth_vector_dict.update({sprout_id:current_sprout_growth_dict})
        self.sprout_data[sprout_id]["min_dist"].append(min_dist)


        if verbose:
            self.logger.log("################## SPROUT GROWN ##################")

        return step_loc

    def _evaluate_weighting(self, sprout_id, expected_length:float=150e-6, verbose:bool=False):
        locs = []
        for loc in self.sprout_dict[sprout_id].snail_trail_dict.values():
            locs.append(loc)
        locs = np.array(locs)
        # self.logger.log(locs)
        locs = np.hsplit(locs,3)
        vegf_values = self.sample_vegf_values(locs)
        if self.weighting_evaluation_metric == "max":
            sigmoid_pos = max(vegf_values)
            self.sprout_data[sprout_id]["vegf_acculmulation"].append(sigmoid_pos)
        elif self.weighting_evaluation_metric == "acculmulate":
            expected_steps = expected_length/self.step_size
            sigmoid_pos = sum(vegf_values) / expected_steps
            self.sprout_data[sprout_id]["vegf_acculmulation"].append(sigmoid_pos)
        else:
            raise ValueError(f"Supported Evaluation metrics are 'max' and 'accumulate' provide metric was: {self.weighting_evaluation_metric}")
        beta = self._sigmoid_weight(sigmoid_pos,self.sigmoid_center,self.sigmoid_steepness/4)
        alpha = 1-beta
        gamma = beta

        self.sprout_data[sprout_id]["growth_weighting"].append(alpha)
        # beta = self._sigmoid_weight(max_val,x=2,y=3.5,k=3)
        # gamma = self._sigmoid_weight(max_val,x=3,y=5,k=6)
        if verbose:
            self.logger.log(f"Sprout {sprout_id} has alpha={alpha}, beta={beta}, gamma={gamma}")
        # # self.logger.log(vegf_values)
        # if all(value <= 2.0 for value in vegf_values):
        #     alpha = 1.0
        #     beta = 0.0
        #     gamma = 0.0
        #     self.logger.log("Weighting on VEGF")
        # elif all(value <= 3.0 for value in vegf_values):
        #     alpha = 1.0
        #     beta = 0.5
        #     gamma = 0.0
        #     self.logger.log("Weighting on Middle")
        # else:
        #     alpha = 0.8
        #     beta = 1.0
        #     gamma = 0.5
        #     self.logger.log("Weighting on Anastomosis")

        return alpha, beta, gamma

    @staticmethod
    def _sigmoid_weight(score, x, k=5):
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


    def generalized_anastomotic_force(self, sprout_id:int):
        """TIPS ONLY AT THE MOMENT"""
        # This is our generalized anastomotic force that exists between a tip and other tips and the segments
        # This is intended to give rise to the behaviour that sprouts tend to grow towards the arterial side of the system.
        # Get information about current sprout
        current_tip_loc = self.sprout_dict[sprout_id].get_tip_loc()
        current_tension = self.sprout_dict[sprout_id].oxygen_tension_score.reshape(-1)

        # Create dummy vector
        anastomotic_force_vector = np.zeros([3])
        
        min_dist = np.inf
        # Iterate through all sprouts
        for keys in self.sprout_dict.keys():
            # Ignore current sprout
            if (keys != sprout_id):
                # Get information about other sprout
                other_tip_loc = self.sprout_dict[keys].get_tip_loc()
                other_tension = self.sprout_dict[keys].oxygen_tension_score.reshape(-1)
                # Calculate direction vector from current tip to other tips
                vec = other_tip_loc - current_tip_loc
                # self.logger.log(f"vec = {vec}")
                # Calculate distance between tips
                dist = np.linalg.norm(vec)
                if dist < min_dist:
                    min_dist = dist
                # Calculate oxygen tension difference
                o2_tension_diff = np.abs(other_tension-current_tension)
                # Calculate contribution: dq*(pi-px)/(|pi-px|^2)
                contribution = o2_tension_diff * vec / (dist*dist)
                anastomotic_force_vector += contribution
                if math.isnan(contribution[0]):
                    self.logger.log(f"Current Sprout Info: {self.sprout_dict[sprout_id]}")
                    self.logger.log(f"Other Sprout Info: {self.sprout_dict[keys]}")
                    raise ValueError(f"Error by NaN Anastomosis: loc1: {current_tip_loc}, loc2: {other_tip_loc}, tension1: {current_tension}, tension2:{other_tension}, dist: {dist}")


        # normalize the anastomotic force vector
        anastomotic_force_vector /= np.linalg.norm(anastomotic_force_vector)

        return anastomotic_force_vector, min_dist

    def macrophage_connection_finder(self, sprout_id:int, verbose=False):
        # This function checks if there are any possible macrophage connections for the specified sprout
        # If there is already a connection return immediately
        if self.sprout_dict[sprout_id].check_has_macrophage():
            return
        # Get the location of the tip of the current sprout
        if verbose:
            self.logger.log(f"Attempting to generate a Macrophage Connection for sprout {sprout_id}")
        tip_location = self.sprout_dict[sprout_id].get_tip_loc()
        # Specify some relevant parameters
        filopodia_length = 40e-6 #  Longest >100 μm doi: 10.1083/jcb.200302047
        macrophage_size = 20e-6
        # Initialize variables
        min_dist = np.inf
        candidate_sprout = None
        candidate_point = None
        # Iterate through all sprouts
        for keys in self.sprout_dict.keys():
            # Ignore current sprout and sprouts that already have macrophage connections
            if (keys != sprout_id) and (not self.sprout_dict[keys].check_has_macrophage()):
                # self.logger.log(f"Current Sprout = {sprout_id}")
                # self.logger.log(f"Checking Sprout = {keys}")
                # Find the closest point on the sprout
                closest_point, closest_distance = self.sprout_dict[keys].in_search_radius(filopodia_length,macrophage_size,tip_location)
                # Check if any points in search radius
                if not closest_point is None:
                    # Compare to current minimum distance
                    if closest_distance < min_dist:
                        # Overwrite the current candidate for best connection
                        closest_distance = min_dist
                        candidate_sprout = keys
                        candidate_point = closest_point
        
        # Check if any candidates passed the test
        if not candidate_sprout is None:
            # Add a sprout type macrophage connection to the current sprout based on the candidate
            self.sprout_dict[sprout_id].add_macrophage_connection("Sprout",candidate_sprout,candidate_point)
            if verbose:
                self.logger.log(f"Connection created between Sprout {sprout_id} and Sprout {candidate_sprout}")
                self.logger.log(f"Candidate Sprout tip id {self.sprout_dict[candidate_sprout].tip_node} and Target point {candidate_point}")
            # mirror this connection to the other sprout.
            self.macrophage_mirror_sprout_connection(sprout_id)
            return

        candidate_segment = None
        # If no sprout candidates passed we check for segment candidates
        for keys in self.tree.segment_dict.keys():
            # check for connections by distance
            closest_point, closest_distance = self.tree.in_search_radius(filopodia_length,macrophage_size,tip_location,keys)
            # Check if any points in search radius
            if not closest_point is None:
                # Check if point is subject to inhibition
                inhibited_by_base = self.check_for_inhibited_range(self.sprout_dict[sprout_id].get_base_loc(),closest_point,8e-5)
                if not inhibited_by_base:
                    # Compare to current minimum distance
                    if closest_distance < min_dist:
                        # Overwrite the current candidate for best connection
                        closest_distance = min_dist
                        candidate_segment = keys
                        candidate_point = closest_point

        # Check if any candidates passed the test
        if not candidate_segment is None:
            # Add a segment type macrophage connection to the current sprout based on the candidate
            self.sprout_dict[sprout_id].add_macrophage_connection("Segment",candidate_segment,candidate_point)
            if verbose:
                self.logger.log(f"Connection created between sprout {sprout_id} and segment {candidate_segment}")
            return

        return

    def macrophage_reevaluation(self, sprout_id:int, verbose=False):
        if not self.sprout_dict[sprout_id].check_has_macrophage():
            if verbose:
                self.logger.log(f"Sprout {sprout_id} attempted to reevaluate nonexistent macrophage")
            return

        tip_location = self.sprout_dict[sprout_id].get_tip_loc()
        marcophage_target = self.sprout_dict[sprout_id].macrophage_connection
        if marcophage_target["type"] == "Sprout":
            target_sprout = self.sprout_dict[marcophage_target["id"]]
            target_loc = target_sprout.snail_trail_dict[marcophage_target["position"]]
        elif marcophage_target["type"] == "Segment":
            # self.logger.log(f"fractional pos: {marcophage_target['position']}")
            target_loc = marcophage_target["position"]
            # target_loc = self.tree.get_fractional_segment_position(marcophage_target["id"],marcophage_target["position"])
        else:
            raise ValueError(f"Unsupported Macrophage target type ({marcophage_target["type"]})")

        macrophage_vector = target_loc - tip_location
        dist_to_target = np.linalg.norm(macrophage_vector)

        maximum_macrophage_length = 120e-6
        if dist_to_target >= maximum_macrophage_length:
            if verbose:
                self.logger.log(f"Macrophage attached to Sprout {sprout_id} removed due to excess length")
            if marcophage_target["type"] == "Sprout":
                target_sprout.remove_macrophage_connection() # type: ignore
            self.sprout_dict[sprout_id].remove_macrophage_connection()

        return

    def macrophage_action_contribution(self, sprout_id:int, verbose=False) -> Tuple[List,float]:
        if not self.sprout_dict[sprout_id].check_has_macrophage():
            raise ValueError(f"Sprout {sprout_id} attempted to calculate macrophage action without a macrophage connection")
        tip_location = self.sprout_dict[sprout_id].get_tip_loc()
        marcophage_target = self.sprout_dict[sprout_id].macrophage_connection
        if marcophage_target["type"] == "Sprout":
            target_sprout = self.sprout_dict[marcophage_target["id"]]
            target_loc = target_sprout.snail_trail_dict[marcophage_target["position"]]
        elif marcophage_target["type"] == "Segment":
            # self.logger.log(f"fractional pos: {marcophage_target['position']}")
            target_loc = marcophage_target["position"]
            # target_loc = self.tree.get_fractional_segment_position(marcophage_target["id"],marcophage_target["position"])
        else:
            raise ValueError(f"Unsupported Macrophage target type ({marcophage_target["type"]})")

        macrophage_vector = target_loc - tip_location
        dist_to_target = np.linalg.norm(macrophage_vector)
        normalized_macrophage_vector = macrophage_vector / dist_to_target
        
        if verbose:
            self.logger.log(f"Normalized macrophage direction vector for sprout {sprout_id} is: {normalized_macrophage_vector}")
            self.logger.log(f"Current Bridged length of Macrophage is: {dist_to_target}")

        if math.isnan(normalized_macrophage_vector[0]):
            raise ValueError(f"Error by NaN Macrophage: loc1: {target_loc}, loc2: {tip_location}, dist: {dist_to_target}")


        return normalized_macrophage_vector, dist_to_target

    def macrophage_mirror_sprout_connection(self,sprout_id:int, verbose=False):
        # This function is used when a macrophage connection is made from one sprout to another
        # This enforces the macrophage connection on the second sprout
        # Retrieve pertinent information
        macrophage_connection = self.sprout_dict[sprout_id].macrophage_connection
        sprout_pos = self.sprout_dict[sprout_id].tip_node
        target_sprout_id = macrophage_connection["id"]
        target_sprout_pos = macrophage_connection["position"]

        ###### THIS IS A LIKELY NON BIOLOGICAL ACTION
        # Cut target sprout to ensure tip-tip pulling connection
        
        if target_sprout_pos < self.sprout_dict[target_sprout_id].tip_node:
            if verbose:
                self.logger.log(f"Target sprout of length: {self.sprout_dict[target_sprout_id].tip_node} cut to {target_sprout_pos} for tip-tip reasons")
            self.sprout_dict[target_sprout_id].sever_sprout(target_sprout_pos)
        self.sprout_dict[target_sprout_id].add_macrophage_connection("Sprout",sprout_id,sprout_pos)

        if verbose:
            self.logger.log(f"Mirroring Connection")
            self.logger.log(f"Connection created between Sprout {target_sprout_id} and Sprout {sprout_id}")
            self.logger.log(f"Candidate Sprout tip id {self.sprout_dict[sprout_id].tip_node} and Target point {sprout_pos}")
        
        return

    def check_for_tip_to_sprout(self, verbose=False):
        tips = []
        sprout_ids = []
        for key, sprout in self.sprout_dict.items():
            tips.append(sprout.get_tip_loc())
            sprout_ids.append(key)

        distances = np.zeros([len(self.sprout_dict), len(self.sprout_dict)])
        pairs = []

        for i, tip in enumerate(tips):
            current_sprout_id = sprout_ids[i]
            for j, (other_sprout_id, sprout) in enumerate(self.sprout_dict.items()):
                if other_sprout_id != current_sprout_id:
                    if verbose:
                        self.logger.log("SHADOW DICT")
                        self.logger.log(sprout.snail_trail_dict)
                    matching_point, distance = sprout.in_search_radius(self.l1, self.l2, tip)
                    if matching_point is not None and distance != 0:
                        pairs.append([current_sprout_id, matching_point, other_sprout_id])
                        if verbose:
                            self.logger.log("DISTANCES")
                            self.logger.log(f"[{i}{j}]")
                            self.logger.log(distances)
                        distances[i, j] = distance

        return pairs, distances

    def check_for_tip_to_segment(self,inhibition_radius=8e-5,corrective_step=0.4):
        tips = []
        bases = []
        sprout_ids = []
        for keys in self.sprout_dict.keys():
            tips.append(self.sprout_dict[keys].get_tip_loc())
            bases.append(self.sprout_dict[keys].get_base_loc())
            sprout_ids.append(keys)

        key_list = list(self.sprout_dict.keys())
        segment_keys = list(self.tree.segment_dict.keys())
        key_to_index = {key: i for i, key in enumerate(segment_keys)}
        
        a = corrective_step
        distances = np.zeros([len(self.sprout_dict.keys()),len(self.tree.segment_dict.keys())])
        pairs = []
        for i, tip in enumerate(tips):
            for keys in self.tree.segment_dict.keys():
                matching_point, distance = self.tree.in_search_radius(self.l1,self.l2,tip,keys)
                if not matching_point is None:
                    inhibited_by_base = self.check_for_inhibited_range(bases[i],matching_point,inhibition_radius)
                else:
                    inhibited_by_base = False
                if (not matching_point is None) and (not inhibited_by_base):
                    # here we make a correction step to make sure that the candidate is not already saturated
                    node_1_id = self.tree.segment_dict[keys].node_1_id
                    node_2_id = self.tree.segment_dict[keys].node_2_id
                    node_1_loc, node_2_loc = self.tree.get_segment_node_locations(keys)

                    if np.allclose(matching_point, node_1_loc,1e-8):
                        if self.tree.check_node_in_junction(node_1_id) or not self.tree.check_node_internal(node_1_id):
                            component1 = [element * (1-a) for element in node_1_loc]
                            component2 = [element * a for element in node_2_loc]
                            matching_point = [x + y for x, y in zip(component1, component2)]
                    elif np.allclose(matching_point, node_2_loc,1e-8):
                        if self.tree.check_node_in_junction(node_2_id) or not self.tree.check_node_internal(node_2_id):
                            component1 = [element * (1-a) for element in node_2_loc]
                            component2 = [element * a for element in node_1_loc]
                            matching_point = [x + y for x, y in zip(component1, component2)]

                    pairs.append([sprout_ids[i],matching_point,key_to_index[keys]])
                    distances[key_list.index(sprout_ids[i]), key_to_index[keys]] = distance

            

        return pairs, distances

    def check_for_inhibited_range(self,base,point,inhbition_radius,verbose=False):
        if verbose:
            self.logger.log(f"POINT = {point}")
            self.logger.log(f"POINT = {base}")

        dist = np.linalg.norm(point - base)
        if dist < inhbition_radius:
            return True

        return False


    def run_anastomosis_candidate_checks(self, verbose=False):
        if self.phase2 != 1:
            raise ValueError("run_anastomosis_candidate_checks is the second step in the secondary loop. Call the sprout growth methods in sequence.")

        pairs_sprout, distances_sprout = self.check_for_tip_to_sprout()
        pairs_segment, distances_segment = self.check_for_tip_to_segment()

        if verbose:
            self.logger.log("DISTANCES SPROUT")
            self.logger.log(distances_sprout)
            self.logger.log("DISTANCES SEGMENT")
            self.logger.log(distances_segment)

        # Check if both lists are empty
        if not pairs_sprout and not pairs_segment:
            return False

        # Create a dictionary to group pairs by their first number
        grouped_pairs = {}

        # Group pairs from sprouts
        for pair in pairs_sprout:
            tip, _, _ = pair
            if tip not in grouped_pairs:
                grouped_pairs[tip] = []
            grouped_pairs[tip].append((pair, "sprouts"))  # Indicate source of pair
        
        # Group pairs from segments
        for pair in pairs_segment:
            tip, _, _ = pair
            if tip not in grouped_pairs:
                grouped_pairs[tip] = []
            grouped_pairs[tip].append((pair, "segments"))  # Indicate source of pair
        
        # Initialize variables to track pairs with shortest distance
        shortest_distances = {}
        key_list = list(self.sprout_dict.keys())

        # Iterate through grouped pairs
        for first_num, pairs in grouped_pairs.items():
            shortest_distance = float('inf')
            shortest_pair = None
            
            # Find the pair with the shortest distance for the current group
            for pair in pairs:
                if verbose:
                    self.logger.log(f"Key_list: {key_list}")
                    self.logger.log(f"Pair:: {pair}")
                    self.logger.log(f"Sprout-Sprout: {pair in pairs_sprout}")
                    self.logger.log(f"distances_sprout: {distances_sprout.shape}")
                    self.logger.log(f"distances_segment: {distances_segment.shape}")
                    self.logger.log(f"first_idx: {key_list.index(pair[0][0])}")
                    if pair in pairs_sprout:
                        self.logger.log(f"second_idx: {key_list.index(pair[0][2])}")
                    else:
                        self.logger.log(f"second_idx: {pair[0][2]}")
                distance = distances_sprout[key_list.index(pair[0][0]), key_list.index(pair[0][2])] if pair in pairs_sprout else distances_segment[key_list.index(pair[0][0]), pair[0][2]]
                if distance < shortest_distance:
                    if verbose:
                        self.logger.log(f"DISTANCES")
                        self.logger.log(distance)
                    shortest_distance = distance
                    shortest_pair = pair
            
            # Store the shortest pair for the current group
            if not shortest_pair is None:
                shortest_distances[first_num] = shortest_pair

        # Now shortest_distances dictionary contains the shortest pairs for each group
        if verbose:
            self.logger.log(f"SHORTEST PAIR IN ANASTOMOSIS PROCESS")
            self.logger.log(shortest_distances)
        self.anastomosis_pairs = shortest_distances
        

        if not self.anastomosis_pairs is None:
            self.phase2 = 2
            return True
        else: 
            self.phase2 = 1
            return False

    def resolve_anastomosis_process(self,tip_info,use_existing_radii=False,verbose=False):
        if self.phase2 != 2:
            raise ValueError("resolve_anastomosis_process is the third step in the secondary loop. Call the sprout growth methods in sequence.")

        if verbose:
            self.logger.log(f"ENTERING ANASTOMOSIS PROCESS FOR: {tip_info}")
            self.logger.log(f"TIP INFO TYPE: {tip_info[-1]}")

        if tip_info[-1] == "sprouts":
            ######################################################################################
            # THIS IMPLEMENTATION KEEPS THE SECONDARY SPROUT. THIS MAY NOT BE IDEAL OR PHYSICAL
            ######################################################################################
            primary_sprout_id = tip_info[0][0] 
            matching_point = tip_info[0][1] 
            target_sprout_id = tip_info[0][2]

            if verbose: 
                self.logger.log(f"ATTACHING TIP TO SPROUT")
                self.logger.log(f"TIP INFO: {tip_info[0]}")

            # Check to make sure that the sprout hasnt already been used.
            if primary_sprout_id in self.sprout_dict.keys():
                # Check to make sure that the sprouts don't have identical characteristics.
                if math.isclose(self.sprout_dict[primary_sprout_id].oxygen_tension_score,self.sprout_dict[target_sprout_id].oxygen_tension_score,rel_tol=0.01):
                    self.sprout_dict.pop(primary_sprout_id)
                    self.sprout_dict.pop(target_sprout_id)
                    self.sprouts_to_remove.append(primary_sprout_id)
                    self.sprouts_to_remove.append(target_sprout_id)
                    self.total_num_failed_sprouts += 2
                    self.logger.log(f"Killed Sprouts {primary_sprout_id} and {target_sprout_id} for bad flow characteristic.")
                else:
                    # self.logger.log(f"ATTACHING SPROUT THROUGH SPROUT")
                    # self.logger.log(self.sprout_dict[primary_sprout_id])
                    # Cut the target sprout to facilitate the anastomosis
                    dangling_points = self.sprout_dict[target_sprout_id].sever_sprout(matching_point)

                    # Attach the primary and target sprouts
                    tip_primary_id, primary_seg_ids = self.tree.attach_sprout(self.sprout_dict[primary_sprout_id],use_existing_radii)
                    tip_target_id, target_seg_ids = self.tree.attach_sprout(self.sprout_dict[target_sprout_id],use_existing_radii,reverse=True)

                    primary_seg = primary_seg_ids[-1]
                    self.sprout_to_segment_id_list.extend(primary_seg_ids)
                    # self._add_new_segments_to_geometry_for_plotting(primary_seg_ids)
                    # self._add_new_segments_to_geometry_for_vtk(primary_seg_ids)

                    if len(target_seg_ids) != 0:
                        target_seg = target_seg_ids[-1]
                        self.sprout_to_segment_id_list.extend(target_seg_ids)
                        # self._add_new_segments_to_geometry_for_plotting(target_seg_ids)
                        # self._add_new_segments_to_geometry_for_vtk(target_seg_ids)
                    else:
                        target_seg = primary_seg

                    if verbose:
                        self.logger.log(f"TIP PRIMARY ID: {tip_primary_id}")
                        self.logger.log(f"TIP TARGET ID: {tip_target_id}")

                    # Add the final connecting segment
                    if use_existing_radii:
                        R1 = self.tree.segment_dict[primary_seg].radius
                        R2 = self.tree.segment_dict[target_seg].radius
                        anastomosis_id = self.tree.add_segment_with_max_length(tip_primary_id,tip_target_id,self.step_size,radius=(R1+R2)/2)
                    else:
                        anastomosis_id = self.tree.add_segment_with_max_length(tip_primary_id,tip_target_id,self.step_size)

                    self.sprout_to_segment_id_list.extend(anastomosis_id)
                    # self._add_new_segments_to_geometry_for_plotting([anastomosis_id])
                    # self._add_new_segments_to_geometry_for_vtk([anastomosis_id])

                    if verbose:
                        self.logger.log(f"NEWLY ADDED SEG_IDS SPROUT-SPROUT")
                        self.logger.log(primary_seg_ids)
                        self.logger.log(target_seg_ids)
                        self.logger.log(anastomosis_id)
                        # Remove the sprouts from the iteration process.
                        self.logger.log(f"Primary sprout id: {primary_sprout_id}, Target sprout id: {target_sprout_id}")

                    primary_tension = self.sprout_dict[primary_sprout_id].oxygen_tension_score
                    target_tension = self.sprout_dict[target_sprout_id].oxygen_tension_score
                    tension_diff = np.abs(target_tension-primary_tension)

                    bending = self.sprout_dict[primary_sprout_id].calculate_bending()
                    self.sucessful_sprout_bend_list.append(bending)
                    self.sucessful_sprout_length_list.append(self.sprout_dict[primary_sprout_id].get_sprout_age()*self.step_size)
                    self.sucessful_sprout_delta_q_list.append(tension_diff)
                    self.sprout_dict.pop(primary_sprout_id)
                    self.sprouts_to_remove.append(primary_sprout_id)

                    bending = self.sprout_dict[target_sprout_id].calculate_bending()
                    self.sucessful_sprout_bend_list.append(bending)
                    self.sucessful_sprout_length_list.append(self.sprout_dict[target_sprout_id].get_sprout_age()*self.step_size)
                    self.sucessful_sprout_delta_q_list.append(tension_diff)
                    self.sprout_dict.pop(target_sprout_id)
                    self.sprouts_to_remove.append(target_sprout_id)

                for keys in self.sprout_dict.keys():
                    if self.sprout_dict[keys].check_has_macrophage():
                        if self.sprout_dict[keys].macrophage_connection["type"] == "Sprout":
                            if self.sprout_dict[keys].macrophage_connection["id"] in [primary_sprout_id, target_sprout_id]:
                                self.sprout_dict[keys].remove_macrophage_connection()

                if verbose:
                    self.logger.log(f"Remaining sprouts: {self.sprout_dict.keys()}")

                self.anastomosis_pairs = {key: value for key, value in self.anastomosis_pairs.items() if (value[0][2] != primary_sprout_id) and value[-1] == "sprouts"}
                self.anastomosis_pairs = {key: value for key, value in self.anastomosis_pairs.items() if (value[0][2] != target_sprout_id) and value[-1] == "sprouts"}

                if verbose:
                    self.logger.log(f"REMAINING LEN OF SPROUT DICT: {len(self.sprout_dict)}")

                # Reintroduce any dangling sprouts to the system: IF YOU WANT TO CUT INSTEAD REMOVE BENEATH THIS
                # if len(dangling_points) > 0:
                #     dangling_sprout = Sprout(None,self.tree.node_dict[tip_target_id].location(),anastomosis_id,self.tree,tip_target_id)
                #     for point in dangling_points:
                #         dangling_sprout.add_step(point)
                        
                # self.sprout_dict.update({target_sprout_id:dangling_sprout})

                
            return 

        elif tip_info[-1] == "segments":
            primary_sprout_id = tip_info[0][0] 
            matching_point = tip_info[0][1] 
            segment_id = tip_info[0][2]

            # self.logger.log(f"ATTACHING SPROUT THROUGH SEGMENT")
            # self.logger.log(self.sprout_dict[primary_sprout_id])

            # Attach the primary sprout
            tip_primary_id, primary_seg_ids = self.tree.attach_sprout(self.sprout_dict[primary_sprout_id],use_existing_radii)

            primary_seg = primary_seg_ids[-1]
            self.sprout_to_segment_id_list.extend(primary_seg_ids)
            # self._add_new_segments_to_geometry_for_plotting(primary_seg_ids)
            # self._add_new_segments_to_geometry_for_vtk(primary_seg_ids)

            # Add the final connecting segment
            if verbose:
                self.logger.log(f"ATTACHING TIP TO SEGMENT")
                self.logger.log(f"TIP PRIMARY ID: {tip_primary_id}")
                self.logger.log(f"MATCHING POINT ID: {tuple(matching_point)}")

            node_1_id = self.tree.segment_dict[segment_id].node_1_id
            node_2_id = self.tree.segment_dict[segment_id].node_2_id
            node_1_loc, node_2_loc = self.tree.get_segment_node_locations(segment_id)
            length = self.tree.length(segment_id)
            if np.linalg.norm(np.array(node_1_loc)-np.array(tuple(matching_point))) < length/3:
                connecting_id = node_1_id
            elif np.linalg.norm(np.array(node_2_loc)-np.array(tuple(matching_point))) < length/3:
                connecting_id = node_2_id
            else:
                connecting_id, new_seg_ids = self.tree.break_segment(segment_id,matching_point)
                self._update_vessel_dict_info(new_seg_ids)

            if use_existing_radii:
                R1 = self.tree.segment_dict[primary_seg].radius
                R2 = self.tree.segment_dict[segment_id].radius
                anastomosis_id = self.tree.add_segment_with_max_length(tip_primary_id,connecting_id,self.step_size,radius=(R1+R2)/2)
            else:
                anastomosis_id = self.tree.add_segment_with_max_length(tip_primary_id,connecting_id,self.step_size)

            # Note the new junction information
            new_junction_id = self.tree.get_junction_on_node(connecting_id)
            if verbose:
                self.logger.log(f"NODE BEING CONNECTED TO: {connecting_id}")
                self.logger.log(f"ASSOCIATED JUNCTION ID: {new_junction_id}")

            if new_junction_id != False:
                self.tree.junction_dict[new_junction_id].segment_3_id = anastomosis_id[-1]
            else:
                if True:
                    self.logger.log(f"No existing Junction on Node ({connecting_id}) creating new Junction")
                seg_ids,_ = self.tree.get_segment_ids_on_node(connecting_id)
                if len(seg_ids) != 3:
                    raise ValueError(f"Failure to create new Junction on on Node {connecting_id} due to unexpected number of segments {len(seg_ids)} for a Sprout-Segment Anastomosis")
                new_junction_id = self.tree.add_junction(connecting_id,seg_ids[0],seg_ids[1],seg_ids[2])

            self.sprout_to_segment_id_list.extend(anastomosis_id)
            # self._add_new_segments_to_geometry_for_plotting([anastomosis_id])
            # self._add_new_segments_to_geometry_for_vtk([anastomosis_id])

            if verbose:
                self.logger.log(f"NEWLY ADDED SEG_IDS SPROUT-SEGMENT")
                self.logger.log(primary_seg_ids)
                self.logger.log(anastomosis_id)

            # Remove the sprouts from the iteration process.
            bending = self.sprout_dict[primary_sprout_id].calculate_bending()
            primary_tension = self.sprout_dict[primary_sprout_id].oxygen_tension_score
            target_o2 = self.sample_oxygen_values(matching_point)
            target_tension = target_o2/self.max_val
            tension_diff = np.abs(target_tension-primary_tension)

            self.sucessful_sprout_bend_list.append(bending)
            self.sucessful_sprout_length_list.append(self.sprout_dict[primary_sprout_id].get_sprout_age()*self.step_size)
            self.sucessful_sprout_delta_q_list.append(tension_diff)
            self.sprout_dict.pop(primary_sprout_id)
            self.sprouts_to_remove.append(primary_sprout_id)
            
            for keys in self.sprout_dict.keys():
                    if self.sprout_dict[keys].check_has_macrophage():
                        if self.sprout_dict[keys].macrophage_connection["type"] == "Sprout":
                            if self.sprout_dict[keys].macrophage_connection["id"] in [primary_sprout_id]:
                                self.sprout_dict[keys].remove_macrophage_connection()

            self.anastomosis_pairs = {key: value for key, value in self.anastomosis_pairs.items() if (value[0][2] != primary_sprout_id) and value[-1] == "sprouts"}

            if verbose:
                self.logger.log(f"REMAINING LEN OF SPROUT DICT: {len(self.sprout_dict)}")

        return

    def kill_out_of_bounds(self, verbose=False):
        # Create a list of keys to remove
        keys_to_remove = []

        # Iterate over the dictionary and identify keys to remove
        for keys in self.sprout_dict.keys():
            tip_loc = self.sprout_dict[keys].get_tip_loc()
            if not self.tissue.check_point_in_bounds(tip_loc):
                keys_to_remove.append(keys)

        for sprout_id in keys_to_remove:
            base_loc = self.sprout_dict[sprout_id].get_base_loc()
            self.sprout_dict.pop(sprout_id)
            self.sprouts_to_remove.append(sprout_id)
            self.total_num_failed_sprouts += 1
            for keys in self.sprout_dict.keys():
                    if self.sprout_dict[keys].check_has_macrophage():
                        if self.sprout_dict[keys].macrophage_connection["type"] == "Sprout":
                            if self.sprout_dict[keys].macrophage_connection["id"] in [sprout_id]:
                                self.sprout_dict[keys].remove_macrophage_connection()
            
            # Find the index of the entry with matching values
            index_to_remove = None
            for i, entry in enumerate(self.processed_samples):
                if verbose:
                    self.logger.log(entry[:3])
                    self.logger.log(base_loc)
                if np.isclose(entry[:3], base_loc).all():
                    index_to_remove = i
                    break

            # Check if a matching entry was found
            if index_to_remove is not None:
                # Remove the entry at the identified index
                np.delete(self.processed_samples,index_to_remove, axis=0)
            else:
                raise ValueError(f"No base inhibition point matching removed sprout {i}") # type: ignore

            if verbose:
                self.logger.log(f"Sprout {sprout_id} killed for being out of bounds")
                self.logger.log(f"Tip location was {tip_loc}") # type: ignore
                self.logger.log(f"Box is {self.tissue.bottom_corner()}, {self.tissue.top_corner()}")
                self.logger.log(f"Number of Sprouts remaining: {len(self.sprout_dict.keys())}")

        return
    
    def find_new_inlet_pressure(self,initial_volume:float,initial_flow:float,verbose:bool=True):
        """
        Function to find the appropriate inlet pressure for the system so as to match the current luminal volume

        :param initial_volume: A float indicating the luminal volume of the system before the last adjustment
        :param initial_volume: A float indicating the total inlet flow of the system before the last adjustment
        :return: A boolean indicating if any adjustments were made on this iteration.
        """
        # Get the Original length weighted wss mean
        original_pressure = copy.copy(self.getfem_handler_1D.pressure_inlet)
        outlet_pressure = self.getfem_handler_1D.pressure_outlet
        pressure_drop = original_pressure - outlet_pressure

        total_incoming_flow = initial_flow

        if verbose:
            self.logger.log(f"################## Finding New Inlet Pressure Through Flow/Volume Constraint ##################")
            self.logger.log(f"Initial Volume: {initial_volume:.4g}")
            self.logger.log(f"Initial Flow: {total_incoming_flow:.4g}")
            self.logger.log(f"Initial Pressure Drop: {pressure_drop:.4g}")

        new_volume = self.tree.get_network_volume()
        # new haemodynamic solution
        self.getfem_handler_1D.recalculate_vector = True
        self.solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=200)
        inlet_id_list = self.tree.get_node_ids_inlet()
        new_incoming_flow = 0
        for inlet_id in inlet_id_list:
            segment_ids,_ = self.tree.get_segment_ids_on_node(inlet_id)
            segment_id = segment_ids[0]
            area = self.tree.area(segment_id)
            start_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][0]
            end_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][-1]

            start_flow = area*start_velocity
            end_flow = area*end_velocity
            mean_flow = np.mean([start_flow,end_flow])
            new_incoming_flow += mean_flow

        original_flow_volume_ratio = total_incoming_flow / initial_volume
        new_flow_volume_ratio = new_incoming_flow / new_volume

        new_original_ratio_ratio = original_flow_volume_ratio/new_flow_volume_ratio
        new_pressure = pressure_drop * new_original_ratio_ratio + outlet_pressure

        if verbose:
            self.logger.log(f"")
            self.logger.log(f"New Volume: {new_volume:.4g}")
            self.logger.log(f"New Flow: {new_incoming_flow:.4g}")
            self.logger.log(f"Original Ratio = {original_flow_volume_ratio:.4g}, New Ratio = {new_flow_volume_ratio:.4g}")
            self.logger.log(f"")
            self.logger.log(f"Corrected Pressure Drop: {new_pressure-outlet_pressure:.4g}")

        self.getfem_handler_1D.set_inlet_pressure(new_pressure)
        self.getfem_handler_1D.recalculate_vector = True
        self.solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=200)
        inlet_id_list = self.tree.get_node_ids_inlet()
        corrected_incoming_flow = 0
        for inlet_id in inlet_id_list:
            segment_ids,_ = self.tree.get_segment_ids_on_node(inlet_id)
            segment_id = segment_ids[0]
            area = self.tree.area(segment_id)
            start_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][0]
            end_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][-1]

            start_flow = area*start_velocity
            end_flow = area*end_velocity
            mean_flow = np.mean([start_flow,end_flow])
            corrected_incoming_flow += mean_flow

        corrected_flow_volume_ratio = corrected_incoming_flow / new_volume
        if verbose:
            self.logger.log(f"Corrected Flow: {corrected_incoming_flow:.4g}")
            self.logger.log(f"Original Ratio = {original_flow_volume_ratio:.4g}, Corrected Ratio = {corrected_flow_volume_ratio:.4g}")

        if new_pressure != original_pressure:
            result = True
        else:
            result = False

        return result
    
    def set_inlet_pressure_for_flow_volume_ratio(self,target_ratio:float,verbose:bool=False):
        """
        Function to set the appropriate inlet pressure for the system so as achieve the target flow / luminal volume ratio.

        :param target_ratio: A float indicating the target ratio between inlet flow and the luminal volume of the system
        :param verbose: A boolean indicating if information in this method should be logged.
        :return: A float value for the new inlet pressure.
        """
        # Get the current Ratio
        self.solver.iterative_solve_fluid_1D(tolerance=1e-7, tolerance_h=1e-7, alpha=0.9, beta=0.7, max_iterations=100,verbose=verbose,very_verbose=False)
        volume = self.tree.get_network_volume()
        inlet_id_list = self.tree.get_node_ids_inlet()
        net_incoming_flow = 0
        for inlet_id in inlet_id_list:
            segment_ids,_ = self.tree.get_segment_ids_on_node(inlet_id)
            segment_id = segment_ids[0]
            area = self.tree.area(segment_id)
            start_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][0]
            end_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][-1]

            start_flow = area*start_velocity
            end_flow = area*end_velocity
            mean_flow = np.mean([start_flow,end_flow])
            net_incoming_flow += mean_flow

        flow_volume_ratio = net_incoming_flow / volume
        
        ratio_ratio_to_update_pressure = target_ratio/flow_volume_ratio
        pressure_drop = self.getfem_handler_1D.pressure_inlet - self.getfem_handler_1D.pressure_outlet
        new_pressure = pressure_drop * ratio_ratio_to_update_pressure + self.getfem_handler_1D.pressure_outlet

        if verbose:
            self.logger.log(f"")
            self.logger.log(f"Volume: {volume:.4g}")
            self.logger.log(f"Flow: {net_incoming_flow:.4g}")
            self.logger.log(f"Target Ratio = {target_ratio:.4g}, New Ratio = {flow_volume_ratio:.4g}")
            self.logger.log(f"")
            self.logger.log(f"Initial Pressure Drop: {pressure_drop:.4g}")
            self.logger.log(f"Corrected Pressure Drop: {new_pressure-self.getfem_handler_1D.pressure_outlet:.4g}")

        self.getfem_handler_1D.set_inlet_pressure(new_pressure)
        self.getfem_handler_1D.recalculate_vector = True

        ## EVERYTHING BELOW THIS IS VERIFICATION NOT ACTUALLY NEEDED FOR FUNCTIONALITY.
        # self.solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=200)
        # inlet_id_list = self.tree.get_node_ids_inlet()
        # corrected_incoming_flow = 0
        # for inlet_id in inlet_id_list:
        #     segment_ids,_ = self.tree.get_segment_ids_on_node(inlet_id)
        #     segment_id = segment_ids[0]
        #     area = self.tree.area(segment_id)
        #     start_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][0]
        #     end_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][-1]

        #     start_flow = area*start_velocity
        #     end_flow = area*end_velocity
        #     mean_flow = np.mean([start_flow,end_flow])
        #     corrected_incoming_flow += mean_flow

        # corrected_flow_volume_ratio = corrected_incoming_flow / volume
        # self.logger.log(f"Corrected Flow: {corrected_incoming_flow:.4g}")
        # self.logger.log(f"Target Ratio = {target_ratio:.4g}, Corrected Ratio = {corrected_flow_volume_ratio:.4g}")

        return new_pressure
    
    # def adjust_inlet_for_new_case(self):
    #     """
    #     Function to make adjustments to the inlet vessel in order to account for the change in topology/geometry

    #     :param do_pruning: A boolean that controls the activation of the pruning process.
    #     :param do_adjust: A boolean that controls the activation of the node position adjustment.
    #     :return: A boolean indicating if any adjustments were made on this iteration.
    #     """

    # def find_new_inlet_pressure(self,initial_wss_solution:dict,inital_lengths:dict,verbose:bool=True):
    #     """
    #     Function to iteratively find the appropriate inlet pressure for the system so as to match the current wss state

    #     :param do_pruning: A boolean that controls the activation of the pruning process.
    #     :param do_adjust: A boolean that controls the activation of the node position adjustment.
    #     :return: A boolean indicating if any adjustments were made on this iteration.
    #     """
    #     # Get the Original length weighted wss mean
    #     original_pressure = copy.copy(self.getfem_handler_1D.pressure_inlet)
    #     # oiginal_wss_measure = sum(initial_wss_solution[key] * inital_lengths[key] for key in initial_wss_solution)
    #     self.logger.log(f"################## Old Geometry # Pressure: {original_pressure:.4g} ##################")
    #     oiginal_wss_measure = self.calculate_wss_measure_for_specific_vessels(initial_wss_solution,self.vessel_dict_base)
    #     newly_added_segment_ids = self.sprout_to_segment_id_list
    #     all_segment_ids = [segment.segment_id for segment in self.tree.segment_dict.values()]

    #     # Remove all entries in newly_added_segment_ids from all_segment_ids
        
    #     self.new_ids_on_original_geo = [item for item in all_segment_ids if item not in newly_added_segment_ids]
    #     # Run 1D Haemodynamics for new geo on old pressure
    #     self.mat_handler.reset_system()
    #     self.logger.log(f"################## New Geometry # Pressure: {original_pressure:.4g} ##################")
    #     new_wss_measure = self.inlet_pressure_to_wss_routine(original_pressure)
        
    #     if verbose:
    #         self.logger.log(f"Original Inlet Pressure = {original_pressure}")
    #         self.logger.log(f"Original Weighted Mean WSS = {oiginal_wss_measure:.4g}")
    #         self.logger.log(f"New WSS Statistical Measure on Orginal Geo = {new_wss_measure:.4g}")

    #     input_min = self.getfem_handler_1D.pressure_outlet + 1
    #     input_max = self.getfem_handler_1D.pressure_inlet_max

    #     # Perform optimization for new pressure value
    #     # result = minimize(self.wss_objective_function, self.getfem_handler_1D.pressure_inlet,\
    #     #                    args=(oiginal_wss_measure,), bounds=[(input_min, input_max)], tol=1e-8)
        
    #     result = self.minimize_wss_difference(original_pressure,oiginal_wss_measure,input_max,input_min)
    #     self.logger.log(f"################## New Geometry # Final Pressure: {self.getfem_handler_1D.pressure_inlet:.4g} ##################")
    #     new_wss_measure = self.inlet_pressure_to_wss_routine(self.getfem_handler_1D.pressure_inlet)

    #     if verbose:
    #         # self.logger.log(f"Result is :{result}")
    #         self.logger.log(f"Original Inlet Pressure = {original_pressure}")
    #         self.logger.log(f"Final Determined Inlet Pressure is {result}")
    #         self.logger.log(f"Original WSS Statistical Measure = {oiginal_wss_measure:.4g}")
    #         self.logger.log(f"Optimized WSS Statistical Measure on Orginal Geo = {new_wss_measure:.4g}")


    #     return result

    # def inlet_pressure_to_wss_routine(self, inlet_pressure:float) -> float:
    #     """
    #     Function to find the current wss statistical measure for a specified inlet pressure

    #     :param inlet_pressure: A float containing the specified inlet pressure
    #     :return: A float containing the current wss statistical measure on the relevant segments
    #     """
    #     self.getfem_handler_1D.set_inlet_pressure(inlet_pressure)
    #     self.solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=200,very_verbose=False)
    #     new_wss_solution = self.get_wss()
    #     new_lengths = self.get_lengths()
    #     # new_wss_measure = sum(new_wss_solution[key] * new_lengths[key] for key in self.new_ids_on_original_geo)
    #     new_wss_measure = self.calculate_wss_measure_for_specific_vessels(new_wss_solution,self.vessel_dict_new)

    #     return new_wss_measure

    # # Define the objective function
    # def wss_objective_function(self, input_pressure, target_wss_measure):
    #     current_output = self.inlet_pressure_to_wss_routine(input_pressure)
    #     distance = np.abs(current_output - target_wss_measure)
    #     self.logger.log(f"Distance from current_wss_measure to target_wss_measure is {distance:.6g}")
    #     return distance
    
    # def calculate_wss_measure_for_specific_vessels(self,wss_solution:dict,vessel_dict:dict) -> float:
    #     """
    #     Function to calculate the wss dependent statistical measure for the specified vessels

    #     :param wss_solution: A dictionary containing a wss solution of the form {segment_id:wss}
    #     :param vessel_dict: A dictionary containing a vessel/segment id combination of the form {vessel_number:[list of segment ids in vessel]}
    #     :return: A float containing the output statistical measure
    #     """
    #     info_dict_by_vessel_1 = {}
    #     info_dict_by_vessel_2 = {}
    #     for vessel_num in vessel_dict.keys():
    #         val_sum = 0
    #         total_length = 0
    #         segment_id_list = vessel_dict[vessel_num]
    #         for segment_id in segment_id_list:
    #             length = self.tree.length(segment_id)
    #             val_sum += wss_solution[segment_id] * length
    #             total_length += length
    #         mean = val_sum / total_length
    #         info_dict_by_vessel_1.update({vessel_num:mean})
    #         info_dict_by_vessel_2.update({vessel_num:total_length})

    #     # We now have a dictionary that contains a set of wss and length values.
    #     # On this we apply a statistical measure: 
    #     data = list(info_dict_by_vessel_1.values())
    #     # Measures:
    #     # Mean
    #     mean = np.mean(data)
    #     # Median
    #     median = np.median(data)
    #     # Minimum
    #     minimum = np.min(data)
    #     # Lower Quartile
    #     lower_quartile = np.percentile(data, 25)
    #     # Upper Quartile
    #     upper_quartile = np.percentile(data, 75)
    #     # Maximum
    #     maximum = np.max(data)
    #     # Inter Quartile Range
    #     iqr = upper_quartile - lower_quartile
    #     # Range
    #     data_range = np.ptp(data)
    #     # Sum
    #     sum_wss = np.sum(data)
        
    #     self.logger.log(f"  Mean: {mean}")
    #     self.logger.log(f"  Median: {median}")
    #     self.logger.log(f"  Minimum: {minimum}")
    #     self.logger.log(f"  Lower Quartile (25th percentile): {lower_quartile}")
    #     self.logger.log(f"  Upper Quartile (75th percentile): {upper_quartile}")
    #     self.logger.log(f"  Maximum: {maximum}")
    #     self.logger.log(f"  Interquartile Range (IQR): {iqr}")
    #     self.logger.log(f"  Range: {data_range}")
    #     self.logger.log(f"  Sum: {sum_wss}")
        


    #     output = lower_quartile

    #     return output

    # def minimize_wss_difference(self,current_value:float,target_wss:float,upper_bound:float,lower_bound:float,iterations:int=8) -> float:
    #     """
    #     Function to find the optimal inlet pressure for the new wss state relative the old wss through bisection optimisation

    #     :param current_value: A float containing the current inlet pressure.
    #     :param target_wss: A float containing the target wss value from the old configuration.
    #     :param upper_bound: A float containing the upper bound of inlet pressure.
    #     :param lower_bound: A float containing the lower bound of pressure.
    #     :param iterations: An int containing the number of steps to take.
    #     :return: A float containing the new optimal inlet pressure.
    #     """
    #     tol = 1e-8 

    #     upper_guess = upper_bound
    #     lower_guess = current_value
    #     middle_guess = current_value

    #     self.logger.log(f"################## New Geometry # Pressure: {upper_guess:.4g} ##################")
    #     upper_wss = self.inlet_pressure_to_wss_routine(upper_guess)
    #     self.logger.log(f"################## New Geometry # Pressure: {lower_guess:.4g} ##################")
    #     lower_wss = self.inlet_pressure_to_wss_routine(lower_guess)

    #     for i in range(iterations):

    #         middle_guess = (upper_guess+lower_guess) / 2
    #         self.logger.log(f"################## New Geometry # Pressure: {middle_guess:.4g} ##################")
    #         middle_wss = self.inlet_pressure_to_wss_routine(middle_guess)
            
    #         upper_dist = np.abs(upper_wss - target_wss)
    #         middle_dist = np.abs(middle_wss - target_wss)
    #         lower_dist = np.abs(lower_wss - target_wss)

    #         self.logger.log(f"Iteration {i + 1}: lower = {lower_guess}, mid = {middle_guess}, upper = {upper_guess}")
    #         self.logger.log(f"Objective function values: lower = {lower_wss}, mid = {middle_wss}, upper = {upper_wss}")

    #         if lower_dist < middle_dist:
    #             upper_guess = middle_guess
    #             upper_wss = copy.copy(middle_wss)
    #         else:
    #             lower_guess = middle_guess
    #             lower_wss = copy.copy(middle_wss)

    #         # Check for convergence
    #         if upper_dist < tol:
    #             self.logger.log("Converged upper")
    #             return upper_guess
            
    #         # Check for convergence
    #         if middle_dist < tol:
    #             self.logger.log("Converged middle")
    #             return middle_guess
            
    #         # Check for convergence
    #         if lower_dist < tol:
    #             self.logger.log("Converged lower")
    #             return lower_guess

    #     return middle_guess


        

    # def visualize_geometry(self,display=False,off_screen=True,first=False,wss=False):
    #     plotter = pv.Plotter(off_screen)
    #     colormap = plt.get_cmap("viridis")
    #     if wss:
    #         max_val = max(self.wss_dict.values())
    #         min_val = min(self.wss_dict.values())
    #     for i,geometry in enumerate(self.initial_geo):
    #         if wss:
    #             normalized_wss_val = (self.wss_dict[i] - min_val) / (max_val - min_val) 
    #             color = colormap(normalized_wss_val)[:3]
    #             plotter.add_mesh(geometry, color=color)
    #         else:
    #             plotter.add_mesh(geometry, color='blue')

    #     for geometry in self.fused_sprouts_geometry:
    #         plotter.add_mesh(geometry, color='lightblue')
        
    #     self._generate_sprout_geometry_for_plotting()
    #     for geometry in self.sprout_geo:
    #         plotter.add_mesh(geometry, color='lightgreen')

    #     self._generate_macrophage_geometry_for_plotting()
    #     for geometry in self.macrophage_geo:
    #         plotter.add_mesh(geometry, color='red')

    #     if display:
    #         if first == True:
    #             string = f'growth_original.png'
    #         else:
    #             string = f'growth_{self.age}.png'

    #         plotter.view_vector([4,-2,-1.5])
    #         plotter.camera.roll = -180
    #         # plotter.show_axes()
    #         plotter.show(screenshot=string)

    #     return

    # def _initialize_geometry_constructs_for_plotting(self):
    #     # Iterate through line segments and add them to the plotter with different line widths
    #     self.initial_geo = []
    #     for keys in self.tree.segment_dict.keys():
    #         xyz1,xyz2 =self.tree.get_segment_node_locations(keys)
    #         center = [(x+y)/2 for x,y in zip(xyz2,xyz1)]
    #         direction = [x-y for x,y in zip(xyz2,xyz1)]
    #         radius = self.tree.segment_dict[keys].radius
    #         height = np.linalg.norm(direction)
    #         self.initial_geo.append(pv.Cylinder(tuple(center),tuple(direction),radius,height))

    #     return

    # def _add_new_segments_to_geometry_for_plotting(self,segment_ids:List):
    #     # Iterate through line segments and add them to the plotter with different line widths
    #     for keys in segment_ids:
    #         xyz1,xyz2 =self.tree.get_segment_node_locations(keys)
    #         center = [(x+y)/2 for x,y in zip(xyz2,xyz1)]
    #         direction = [x-y for x,y in zip(xyz2,xyz1)]
    #         radius = self.tree.segment_dict[keys].radius
    #         height = np.linalg.norm(direction)
    #         self.fused_sprouts_geometry.append(pv.Cylinder(tuple(center),tuple(direction),radius,height))

    #     return

    # def _generate_sprout_geometry_for_plotting(self):
    #     # Iterate through line segments and add them to the plotter with different line widths
    #     self.sprout_geo = []
    #     if hasattr(self, 'sprout_dict'):
    #         for keys in self.sprout_dict.keys():
    #             sprout = self.sprout_dict[keys]
    #             for i in range(sprout.tip_node):
    #                 xyz1 = sprout.snail_trail_dict[i]
    #                 xyz2 = sprout.snail_trail_dict[i+1]
    #                 center = [(x+y)/2 for x,y in zip(xyz2,xyz1)]
    #                 direction = [x-y for x,y in zip(xyz2,xyz1)]
    #                 radius = 4e-6
    #                 height = np.linalg.norm(direction)
    #                 self.sprout_geo.append(pv.Cylinder(tuple(center),tuple(direction),radius,height))
        
    #     return

    # def _generate_macrophage_geometry_for_plotting(self):
    #     # Iterate through line segments and add them to the plotter with different line widths
    #     self.macrophage_geo = []
    #     if hasattr(self, 'sprout_dict'):
    #         for keys in self.sprout_dict.keys():
    #             if not self.sprout_dict[keys].macrophage_connection is None:
    #                 macrophage_connection = self.sprout_dict[keys].macrophage_connection
    #                 xyz1 = self.sprout_dict[keys].get_tip_loc()
    #                 if macrophage_connection["type"] == "Sprout":
    #                     self.logger.log(f"macrophage_connection_id: {macrophage_connection['id']}")
    #                     self.logger.log(f"macrophage_connection_position: {macrophage_connection['position']}")
    #                     xyz2 = self.sprout_dict[macrophage_connection["id"]].snail_trail_dict[macrophage_connection["position"]]
    #                 elif macrophage_connection["type"] == "Segment":
    #                     xyz2 = macrophage_connection["position"]
    #                 center = [(x+y)/2 for x,y in zip(xyz2,xyz1)]
    #                 direction = [x-y for x,y in zip(xyz2,xyz1)]
    #                 radius = 2e-6
    #                 height = np.linalg.norm(direction)
    #                 self.macrophage_geo.append(pv.Cylinder(tuple(center),tuple(direction),radius,height))
    #     return

    # def save_geo_to_vtk(self):
    #     # set the save string
    #     case = self.config.growth_case
    #     filepath = self.filepath+"/test_metrics/"+f"case_{case}/"
    #     string = f'growth_{self.age}.vtk'
    #     # combine the tree geo with the fused sprouts geo
    #     final_vtk_mesh = copy.copy(self.vtk_mesh)
    #     for mesh in self.vtk_augment_mesh:
    #         final_vtk_mesh += mesh

    #     if self.process == 'growth':
    #         # get the unfused sprouts geo and add them to the mesh
    #         self._generate_sprout_geometry_for_vtk()
    #         for mesh in self.vtk_sprout_meshes:
    #             final_vtk_mesh += mesh

    #         # get the macrophage geometry and add them to the mesh
    #         self._generate_macrophage_geometry_for_vtk()
    #         for mesh in self.vtk_macrophage_meshes:
    #             final_vtk_mesh += mesh

    #         self._generate_growth_vector_geometry_for_vtk()
    #         for mesh in self.vtk_growth_vector_meshes:
    #             final_vtk_mesh += mesh


    #     final_vtk_mesh.save(filepath+string)

    #     return
        


    # def _initialize_geometry_for_vtk(self):
    #     # Iterate through existing line segments and add them to a mesh
    #     vtk_meshes = []
    #     for keys in self.tree.segment_dict.keys():
    #         point_list = []
    #         line_connectivity = []
    #         radii = []
    #         segment_type = []
    #         node_list = []  # List to store node IDs
    #         line_connectivity.extend([2, 0, 1])
    #         segment_type.append(0)

    #         node_1_id = self.tree.segment_dict[keys].node_1_id
    #         node_2_id = self.tree.segment_dict[keys].node_2_id
    #         node_iterator = [node_1_id,node_2_id]
    #         for node_id in node_iterator:
    #             node_list.append(node_id)
    #             # Update positions dictionary
    #             point = self.tree.node_dict[node_id].spatial_location
    #             point_list.append(point)
    #             radii.append(self.tree.segment_dict[keys].radius)

    #         line_connectivity.extend([2, 0, 1])
    #         segment_type.append(1)
    #         number_of_lines = 1
    #         mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
    #         mesh.point_data["Radius"] = radii
    #         mesh.cell_data["Type"] = segment_type

    #         vtk_meshes.append(mesh)

    #     for i, mesh in enumerate(vtk_meshes):
    #         if i == 0:
    #             self.vtk_mesh = mesh
    #         else:
    #             self.vtk_mesh += mesh

    #     self.vtk_augment_mesh = []

    #     return

    # def _add_new_segments_to_geometry_for_vtk(self,segment_ids:List):
    #     # Iterate through newly added line segments and add them to an auxiallary mesh
    #     for keys in segment_ids:
    #         point_list = []
    #         node_list = []
    #         line_connectivity = []
    #         radii = []
    #         segment_type = []
        
    #         node_1_id = self.tree.segment_dict[keys].node_1_id
    #         node_2_id = self.tree.segment_dict[keys].node_2_id
    #         node_iterator = [node_1_id,node_2_id]
    #         for node_id in node_iterator:
    #             node_list.append(node_id)
    #             # Update positions dictionary
    #             point = self.tree.node_dict[node_id].spatial_location
    #             point_list.append(point)
    #             radii.append(self.tree.segment_dict[keys].radius)

    #         line_connectivity.extend([2, 0, 1])
    #         segment_type.append(1)
    #         number_of_lines = 1
    #         mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
    #         mesh.point_data["Radius"] = radii
    #         mesh.cell_data["Type"] = segment_type

    #         self.vtk_augment_mesh.append(mesh)

    #     return

    # def _generate_sprout_geometry_for_vtk(self):
    #     # Iterate through sprouts and build mesh objects for vtk saving
    #     self.vtk_sprout_meshes = []
    #     for keys in self.sprout_dict.keys():
    #         point_list = []
    #         line_connectivity = []
    #         radii = []
    #         segment_type = []
    #         number_of_lines = 0
    #         sprout = self.sprout_dict[keys]
    #         if sprout.tip_node > 0:
    #             for i in range(sprout.tip_node):
    #                 if i == 0:
    #                     xyz = sprout.snail_trail_dict[i]
    #                     point_list.append(xyz)
    #                     radii.append(6e-6)
    #                 xyz = sprout.snail_trail_dict[i+1]
    #                 point_list.append(xyz)
    #                 line_connectivity.extend([2, i, i+1])
    #                 radii.append(6e-6)
    #                 segment_type.append(2)
    #                 number_of_lines += 1
    #             mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
    #             mesh.point_data["Radius"] = radii
    #             mesh.cell_data["Type"] = segment_type
    #             mesh.cell_data["VEGF_acculmulation"] = self.sprout_data[keys]["vegf_acculmulation"]
    #             mesh.cell_data["growth_weighting"] = self.sprout_data[keys]["growth_weighting"]
    #             mesh.cell_data["min_dist"] = self.sprout_data[keys]["min_dist"]
    #             self.vtk_sprout_meshes.append(mesh)

    #     return

    # def _generate_growth_vector_geometry_for_vtk(self):
    #     # Iterate through macrophage connections and build mesh objects for vtk saving
    #     self.vtk_growth_vector_meshes = []
    #     for keys in self.growth_vector_dict.keys():
    #         if "alpha" in  self.growth_vector_dict[keys].keys():
    #             point_list = []
    #             line_connectivity = []
    #             radii = []
    #             segment_type = []
    #             tip = self.sprout_dict[keys].tip_node
    #             xyz = self.sprout_dict[keys].snail_trail_dict[tip-1]
    #             point_list.append(xyz)
    #             radii.append(2e-6)
    #             alpha_vector = self.growth_vector_dict[keys]["alpha"]
    #             alpha_vector = alpha_vector * self.step_size * 5
    #             point_list.append(xyz+alpha_vector)
    #             radii.append(2e-6)
    #             line_connectivity.extend([2, 0, 1])
    #             segment_type.append(3)
    #             number_of_lines = 1
    #             mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
    #             mesh.point_data["Radius"] = radii
    #             mesh.cell_data["Type"] = segment_type
    #             self.vtk_growth_vector_meshes.append(mesh)
    #         if "beta" in  self.growth_vector_dict[keys].keys():
    #             point_list = []
    #             line_connectivity = []
    #             radii = []
    #             segment_type = []
    #             tip = self.sprout_dict[keys].tip_node
    #             xyz = self.sprout_dict[keys].snail_trail_dict[tip-1]
    #             point_list.append(xyz)
    #             radii.append(2e-6)
    #             beta_vector = self.growth_vector_dict[keys]["beta"]
    #             beta_vector = beta_vector * self.step_size * 5
    #             point_list.append(xyz+beta_vector)
    #             radii.append(2e-6)
    #             line_connectivity.extend([2, 0, 1])
    #             segment_type.append(4)
    #             number_of_lines = 1
    #             mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
    #             mesh.point_data["Radius"] = radii
    #             mesh.cell_data["Type"] = segment_type
    #             self.vtk_growth_vector_meshes.append(mesh)
    #         if "gamma" in  self.growth_vector_dict[keys].keys():
    #             point_list = []
    #             line_connectivity = []
    #             radii = []
    #             segment_type = []
    #             tip = self.sprout_dict[keys].tip_node
    #             xyz = self.sprout_dict[keys].snail_trail_dict[tip-1]
    #             point_list.append(xyz)
    #             radii.append(2e-6)
    #             gamma_vector = self.growth_vector_dict[keys]["gamma"]
    #             gamma_vector = gamma_vector * self.step_size * 5
    #             point_list.append(xyz+gamma_vector)
    #             radii.append(2e-6)
    #             line_connectivity.extend([2, 0, 1])
    #             segment_type.append(5)
    #             number_of_lines = 1
    #             mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
    #             mesh.point_data["Radius"] = radii
    #             mesh.cell_data["Type"] = segment_type
    #             self.vtk_growth_vector_meshes.append(mesh)
    #     return

    # def _generate_macrophage_geometry_for_vtk(self):
    #     # Iterate through macrophage connections and build mesh objects for vtk saving
    #     self.vtk_macrophage_meshes = []
    #     for keys in self.sprout_dict.keys():
    #         if not self.sprout_dict[keys].macrophage_connection is None:
    #             point_list = []
    #             line_connectivity = []
    #             radii = []
    #             segment_type = []
    #             macrophage_connection = self.sprout_dict[keys].macrophage_connection
    #             xyz = self.sprout_dict[keys].get_tip_loc()
    #             point_list.append(xyz)
    #             radii.append(4e-6)
    #             if macrophage_connection["type"] == "Sprout":
    #                 target_loc = self.sprout_dict[macrophage_connection["id"]].snail_trail_dict[macrophage_connection["position"]]
    #             elif macrophage_connection["type"] == "Segment":
    #                 target_loc = macrophage_connection["position"]
    #                 # target_loc = self.tree.get_fractional_segment_position(macrophage_connection["id"],macrophage_connection["position"])
    #             point_list.append(target_loc)
    #             radii.append(4e-6)
    #             line_connectivity.extend([2, 0, 1])
    #             segment_type.append(6)
    #             number_of_lines = 1
    #             mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
    #             mesh.point_data["Radius"] = radii
    #             mesh.cell_data["Type"] = segment_type
    #             self.vtk_macrophage_meshes.append(mesh)
    #     return

    def save_sprout_metrics_to_json(self):
        """ This function takes information collected about the characteristics of our sprouts and saves them to a json file """
        information_dict = {}
        information_dict.update({"Number of Sprouts Generated":self.total_num_generated_sprouts})
        information_dict.update({"Number of Sprouts Failed":self.total_num_failed_sprouts})
        information_dict.update({"Number of Sprouts Passed":self.total_num_generated_sprouts-self.total_num_failed_sprouts})
        information_dict.update({"Bending of Sprouts":self.sucessful_sprout_bend_list})
        information_dict.update({"Length of Sprouts":self.sucessful_sprout_length_list})
        information_dict.update({"Oxygen Tension of Sprouts":self.sucessful_sprout_delta_q_list})
        information_dict.update({"Starting Surface":self.tree_starting_surface})
        information_dict.update({"Ending Surface":self.tree.get_network_surface()})
        information_dict.update({"Starting Oxygen Level":self.starting_oxygen_satisfaction})

        # Convert NumPy arrays within lists to lists
        for key, value in information_dict.items():
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, np.ndarray):
                        information_dict[key][i] = item.tolist()

        # Define the file path where you want to save the JSON file
        case = self.config.growth_case
        file_path = self.filepath+"/test_metrics/"+f"case_{case}/metrics_for_age_{self.age}"+".json"

        # Write the dictionary to a JSON file
        with open(file_path, 'w') as json_file:
            json.dump(information_dict, json_file)
        return

    def initialize_growth(self) -> Visualizer:
        self.process = 'growth'
        self.reset_phase()
        self._get_growth_info()
        self._initialize_statistics()
        self.vessel_dict_base = self.get_vessels_from_segments()
        self.vessel_dict_new = copy.deepcopy(self.vessel_dict_base)
        # self._initialize_geometry_constructs_for_plotting()
        # self._initialize_geometry_for_vtk()
        self.sprout_to_segment_id_list = []
        self.sprouts_to_remove = []
        visualizer = self.initialize_visualizer()
        self.establish_visualizer_base_line(visualizer)
        
        self.sample_nodes()
        self.process_samples()
        self.make_sprout_bases()
        self.make_sprouts()
        self.past_first_growth = False
        self.l1 = self.step_size * 3

        self.visualize_sprout_growth(visualizer,f"growth_{self.age}.vtk")
        self.age += 1
        # self.visualize_geometry(True)
        return visualizer
    
    def initialize_visualizer(self) -> Visualizer:
        visualizer = Visualizer(config=self.config)
        case = self.config.growth_case
        filepath = self.filepath+"/test_metrics/"+f"case_{case}"
        visualizer.set_save_path(filepath)
        file_string = f"growth_{self.age}.vtk"
        visualizer.set_file_name(file_string)
        return visualizer

    def run_growth_process(self):
        visualizer = self.initialize_growth()
        growth_time = []
        visualizer_time = []
        total_start = time.time()
        while len(self.sprout_dict) > 0:
            start_time = time.time()
            growth_visual_time = self.take_growth_step(visualizer,self.visualisation_state)
            end_time = time.time()
            growth_time.append(end_time-start_time)
            visualizer_time.append(growth_visual_time)
            #self.l1 += self.step_size/3
            self.age += 1
        if self.visualisation_state is True:
            start_time = time.time()
            self.growth_vector_dict = {}
            self.visualize_sprout_growth(visualizer,f"growth_{self.age}.vtk")
            end_time = time.time()
            visualizer_time.append(end_time-start_time)
        # inlet_p = self.find_new_inlet_pressure(inital_wss_solution, inital_lengths)
        self.generation += 1
        self.reset_phase2()
        self.tree.apply_maximum_segment_length(self.step_size)
        self.mat_handler.reset_system()
        
        total_end = time.time()

        self.logger.log(f"Time for Growth = {sum(growth_time)-sum(visualizer_time)}")
        # self.logger.log(f"Time per Growth = {growth_time}")
        self.logger.log(f"Time for Visualization = {sum(visualizer_time)}")
        # self.logger.log(f"Time per Visualization = {visualizer_time}")
        self.logger.log(f"Total Time = {total_end-total_start}")

    def take_growth_step(self,visualizer:Visualizer,visualize:bool=False):
        self.reset_phase2()
        # self.calculate_attraction_field(self.solver)
        for i in self.sprout_dict.keys():
            self.grow_sprout(i)
        self.phase2 += 1

        visualization_time = 0.0

        if visualize == True:
            # self.visualize_geometry(True)
            start_time = time.time()
            self.visualize_sprout_growth(visualizer,f"growth_{self.age}.vtk")
            end_time = time.time()
            visualization_time = end_time-start_time
            
        if self.past_first_growth == True:
            self.kill_out_of_bounds()
            resolve_anastomosis = self.run_anastomosis_candidate_checks()
            if resolve_anastomosis:
                while len(self.anastomosis_pairs) > 0:
                    pair = self.anastomosis_pairs.popitem()[-1]
                    self.resolve_anastomosis_process(pair)
        
        self.past_first_growth = True
        self.sprout_growth_amount += self.step_size
        if self.sprout_growth_amount >= self.sprout_growth_limit:
            self.logger.log(F"MAXIMUM SPROUT GROWTH LIMIT REACHED")
            self.total_num_failed_sprouts += len(self.sprout_dict.keys())
            self.sprout_dict = {}

        return visualization_time

    def initialize_adaptation(self):
        self.process = 'adaptation'
        setup_time = []
        pressure_time = []
        velocity_time = []
        haematocrit_time = []
        

        start_time = time.time()
        visualizer = self.initialize_visualizer()
        # visualizer.add_tree_to_visualizer(self.tree)
        end_time = time.time()
        setup_time.append(end_time-start_time)
        # self.logger.log(f"Time for Initial Setup = {sum(setup_time)}")
        # else:
        #     visualizer = inherited_visualizer
        #     for segment in self.tree.segment_dict.keys():
        #         start_time = time.time()
        #         visualizer.apply_numbering_to_tree_mesh(segment,self.tree)
        #         end_time = time.time()
        #         setup_time.append(end_time-start_time)
        #     # self.logger.log(f"Time for Inherited Setup = {sum(setup_time)}")
        #     # self.logger.log(f"Mean time per segment = {np.mean(setup_time)}")
        
        # for segment in self.tree.segment_dict.keys():
        #     start_time = time.time()
        #     visualizer.apply_pressure_info_to_tree_mesh(self.mat_handler.solution_haemodynamic,segment,self.tree,self.getfem_handler_1D.node_point_ref)
        #     end_time = time.time()
        #     pressure_time.append(end_time-start_time)
            
        #     start_time = time.time()
        #     visualizer.apply_velocity_info_to_tree_mesh(self.mat_handler.solution_haemodynamic,segment,self.tree)
        #     end_time = time.time()
        #     velocity_time.append(end_time-start_time)
            
        #     start_time = time.time()
        #     visualizer.apply_haematocrit_info_to_tree_mesh(self.mat_handler.solution_haematocrit,segment,self.tree)
        #     end_time = time.time()
        #     haematocrit_time.append(end_time-start_time)
            
        # self.logger.log(f"Time for Pressure Setup = {sum(pressure_time)}")
        # self.logger.log(f"Mean time per segment = {np.mean(pressure_time)}")
        # self.logger.log(f"Time for Velocity Setup = {sum(velocity_time)}")
        # self.logger.log(f"Mean time per segment = {np.mean(velocity_time)}")
        # self.logger.log(f"Time for Haematocrit Setup = {sum(haematocrit_time)}")
        # self.logger.log(f"Mean time per segment = {np.mean(haematocrit_time)}")

        
        sum_of_times = sum(pressure_time)+sum(velocity_time)+sum(haematocrit_time)+sum(setup_time)
        self.logger.log(f"Total Visualisation Time = {sum_of_times}")
        self.logger.log(f"Mean time per Segment = {sum_of_times / self.tree.count_segments()}")
        # self._initialize_geometry_constructs_for_plotting()
        # self._initialize_geometry_for_vtk()
        return visualizer
    
    def run_maintenance_process(self,do_radial:bool=True,do_pruning:bool=True,do_adjust:bool=False,visualize:bool=True,verbose:bool=False):
        """
        Function to run through the vessel network maintainence processes
        This function will calculate wall shear stress, make adjustments to vessel radius, prune vessels, and adjust node positions

        :param do_pruning: A boolean that controls the activation of the pruning process.
        :param do_adjust: A boolean that controls the activation of the node position adjustment.
        :return: A boolean indicating if any adjustments were made on this iteration.
        """

        visualizer = self.initialize_adaptation()
        radius_done = False
        adjust_done = False
        pruning_done = False
        times = np.zeros(4)
        # retrieve information about the system
        start_time = time.time()
        self.wss_dict = self.get_wss()
        end_time = time.time()
        times[0] = end_time-start_time
        if verbose:
            self.logger.log(f"Time to get wss: {times[0]}")
        
        if visualize == True:
            start_time = time.time()
            # visualizer.update_tree_radii(self.tree)
            # visualizer.remove_pruned_segments(pruned_segment_ids)
            mesh = visualizer.create_full_mesh_for_adaptation(self.tree,self.mat_handler.solution_haemodynamic,\
                                                              self.mat_handler.solution_haematocrit,self.getfem_handler_1D.node_point_ref)
            visualizer.save_specific_mesh_to_file(mesh)
            # visualizer.save_to_file([0])
            end_time = time.time()
            times[3] = end_time-start_time
            if verbose:
                self.logger.log(f"Time to update Visualizer: {times[3]}")

        # arteriogenesis or regression based on wss
        if do_radial:
            start_time = time.time()
            radius_done = self.perform_radial_adjustments(self.wss_dict)
            end_time = time.time()
            times[1] = end_time-start_time
            if verbose:
                self.logger.log(f"Time to do radial adjustments: {times[1]}")

        if do_adjust:
            # make microadjustments in junction angle and curvature
            tension_vectors = self.calculate_tensions()
            adjust_done = self.adjust_positions(tension_vectors)

        # Pruning should be the last mechanism done since it alters tree connectivity
        if do_pruning:
            start_time = time.time()
            # prune the pathways
            pruning_done, pruned_segment_ids = self.perform_pruning_routine_recursive(2.5e-6)
            end_time = time.time()
            times[2] = end_time-start_time
            if verbose:
                self.logger.log(f"Time to check for pruning: {times[2]}")

        

            # self._initialize_geometry_constructs_for_plotting()
            # self._initialize_geometry_for_vtk()
            # self.visualize_geometry(False, True, wss=True)
            # self.save_geo_to_vtk()
            self.logger.log(f"Saving Adapted Growth at age {self.age}")

        # If a segment was pruned then the mat_handler needs to be reset due to changed connectivity
        if pruning_done:
            self.mat_handler.reset_system()

        self.age += 1
        
        if verbose:
            self.logger.log(f"Total Adaptation Time = {sum(times)}")


        return radius_done or adjust_done or pruning_done

    def get_lengths(self):
        """
        This function retrieves the segment length in every Segment ID

        :return: A dictionary with the segment length by Segemnt ID {segment_id:segment_length}.
        """
        length_dict = {}
        for segment_id in self.tree.segment_dict.keys():
            length = self.tree.length(segment_id)
            length_dict.update({segment_id:length})

        return length_dict

    def get_wss(self,verbose=False):
        """
        This function calculates the wall shear stress in every Segment ID

        :return: A dictionary with wall shear stress scores by Segment ID {segment_id:wss_score}.
        """
        wss_dict = {}
        for segment_id in self.tree.segment_dict.keys():
            wss_in_segment = self.calculate_wss_in_segment_u(segment_id,verbose)
            wss_dict.update({segment_id:wss_in_segment})

        return wss_dict

    def calculate_wss_in_segment_p(self, segment_id:int,verbose=False) -> float:
        """
        This function calculates the wall shear stress in a particular Segment ID
        The forumla used for WSS in a segment is: wss = (R*ΔP)/(2*l) 
        Where R is the vessel radius, ΔP is the pressure differential, l is the length of the vessel

        :param segment_id: An integer representing the ID of the segment in the tree
        :param verbose: A boolean indicating if information in this method should be logged.
        :return: Calculated wall shear stress value.
        """
        # Formula for wss: tw = D dP / (4L)
        radii = self.tree.segment_dict[segment_id].radius
        length = self.tree.length(segment_id)

        # Get node ids associated with the segment in the tree representation
        node_1_id = self.tree.segment_dict[segment_id].node_1_id
        node_2_id = self.tree.segment_dict[segment_id].node_2_id

        # Get the PID associated with the node IDs
        pid1 = self.getfem_handler_1D.node_point_ref[node_1_id]
        pid2 = self.getfem_handler_1D.node_point_ref[node_2_id]

        # self.logger.log(f"pid1 = {pid1}, pid2 = {pid2}")

        # # Get the coordinates associated with those node ids
        # node_1_pos = self.tree.node_dict[node_1_id].location()
        # node_2_pos = self.tree.node_dict[node_2_id].location()

        # self.logger.log(self.mat_handler.pvfem)

        # # Get the mesh point ids associated with the coordinates
        # pid1 = self.mat_handler.pvfem.mesh.pid_from_coords(node_1_pos)
        # pid2 = self.mat_handler.pvfem.mesh.pid_from_coords(node_2_pos)

        # Access the value of the solution at the points on the mesh
        # INTERPOLATION MAY BE NECESSARY HERE
        pressure1 = self.mat_handler.solution_haemodynamic["pvx"][pid1]
        pressure2 = self.mat_handler.solution_haemodynamic["pvx"][pid2]

        # Stress does not care about pressure direction
        wss = abs(radii * (pressure1-pressure2) / (2*length))
        if verbose:
            self.logger.log(f"Segment {segment_id} has wss: {wss} due to radii: {radii}, pressure: {abs(pressure1-pressure2)}, and length {length}")

        return wss
    
    def calculate_wss_in_segment_u(self, segment_id:int,verbose=False) -> float:
        """
        This function calculates the wall shear stress in a particular Segment ID
        The forumla used for WSS in a segment is: wss = 2*mu*u_bar/R
        Where R is the vessel radius, mu is the visosity, u_bar is the mean fluid velocity

        :param segment_id: An integer representing the ID of the segment in the tree
        :param verbose: A boolean indicating if information in this method should be logged.
        :return: Calculated wall shear stress value.
        """
        # Formula for wss: tw = 2*mu*u_bar/R
        radii = self.tree.segment_dict[segment_id].radius
        
        start_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][0]
        end_velocity = self.mat_handler.solution_haemodynamic["uvx"][segment_id+1][-1]

        mean_velocity = (start_velocity+end_velocity)/2

        H_start = self.mat_handler.solution_haematocrit["hx"][segment_id+1][0]
        H_end = self.mat_handler.solution_haematocrit["hx"][segment_id+1][-1]
        temperature = 37

        # VISCOSITY FORMULA
        #basic establishing coefficients
        H = np.mean([H_start,H_end])
        diameter = 2 * radii * 1e6
        #chain of viscosity calculations
        viscosity_water_0 = 1.808 #centipoise viscosity at 0 degrees celcius
        viscosity_ref = 1.8*viscosity_water_0/(1+0.0337*temperature+0.00022*temperature*temperature) #reference viscosity adjusting from water to blood
        #viscosity_nominal = viscosity_ref*(6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645))) #value of a nominal viscosity with H=0.45
        viscosity_nominal_ref = (6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645)))
        C11 = (0.8+np.exp(-0.075*diameter)) #C is a diameter dependent parameter
        C12 = (-1+1/(1+np.power(diameter, 12)*1e-11))
        C1 = C11*C12
        C2 = 1/(1+np.power(diameter, 12)*1e-11)
        C = C1 + C2
        
        #V1 = (viscosity_nominal/viscosity_ref)-1
        V1 = (viscosity_nominal_ref)-1
        # self.logger.log(f"H: {H}, C: {C}")
        V2_top = np.power(1-H,C)-1
        if H > 1 or H < 0:
            self.logger.log(f"Haematocrit outside valid range in viscosity calc H = {H}")
        V2_bot = np.power(1-0.45,C)-1
        V2 = (V2_top)/(V2_bot)
        V3 = np.power((diameter/(diameter-1.1)),2)
        
        relative_viscosity = ((1+V1*V2*V3)*V3)
        viscosity_vessel = viscosity_ref*relative_viscosity
        viscosity_vessel *= 1e-3

        # Stress does not care about pressure direction
        wss = abs((4 * viscosity_vessel * mean_velocity) / (radii))
        if verbose:
            self.logger.log(f"Segment {segment_id} has wss: {wss} due to radii: {radii}, viscosity: {viscosity_vessel}, and mean velocity {abs(mean_velocity)}")

        return wss


    def plot_wss_values(self, wss_solution, verbose=False):
        """
        This function creates statistical plots of the the wall shear stress solution

        :param wss_solution: A wss solution calculated using GrowthHandler.get_wss()
        :param verbose: A boolean indicating if information in this method should be logged.
        """
        scores = list(wss_solution.values())

        # Step 2: Calculate statistics
        mean_score = np.mean(scores)
        median_score = np.median(scores)
        quartiles = np.percentile(scores, [25, 50, 75])
        lower_quartile = quartiles[0]
        upper_quartile = quartiles[2]

        # Step 3: Print statistics
        if verbose:
            self.logger.log(f"Mean: {mean_score}")
            self.logger.log(f"Median: {median_score}")
            self.logger.log(f"Lower Quartile: {lower_quartile}")
            self.logger.log(f"Upper Quartile: {upper_quartile}")

        # Step 4: Plot the scores and save to file
        # Histogram
        fig, ax = plt.subplots(1,2)
        ax[0].hist(scores, bins=8, linewidth=0.5, edgecolor="white")
        ax[0].set_title('Histogram of Scores')
        ax[0].set_xlabel('Scores')
        ax[0].set_ylabel('Frequency')

        # Boxplot
        ax[1].boxplot(scores, vert=False)
        ax[1].set_title('Boxplot of Scores')
        ax[1].set_xlabel('Scores')

        # Save the plots to files
        plt.savefig(f'scores_plots_{self.age}.png')  # Save both plots together
        # plt.savefig('histogram.png')   # Alternatively, save histogram separately
        # plt.savefig('boxplot.png')     # Alternatively, save boxplot separately

        # Clear the figure to avoid overlap if running the script multiple times
        plt.clf()
        return

    def perform_radial_adjustments(self, wss_solution:dict, lower_bound:float=0.6, upper_bound:float=4, wss_base:float=3, delta_t:float=5e-7, verbose:bool=False):
        """
        This function serves to adjust the radius of segments in the tree based on a wall shear stress solution
        If the shear stress is below a lower bound radius will be stepped down, if it is above an upper bound it will be stepped up

        :param wss_solution: A dictionary with node IDs as keys and 3D vectors as values.
        :param lower_bound: Emperical threshold value to reduce radius.
        :param upper_bound: Emperical threshold value to increase radius.
        :param standard_radial_step_size: Fixed step size value for changing the radius of the vessels.
        :return: A boolean indicating if any 
        """
        alpha = 4e-6
        r_min = 2.5e-6
        r_max = 30e-6
        associated_vessels = self.get_vessels_from_segments()
        radius_changed_flag = False
        
        # Dictionary to hold the mean WSS for each vessel
        vessel_wss = {}
        
        # Calculate the length weighted mean WSS for each vessel
        for vessel_id, segment_ids in associated_vessels.items():
            total_wss = 0
            total_length = 0
            for segment_id in segment_ids:
                length = self.tree.length(segment_id)
                total_wss += wss_solution[segment_id] * length
                total_length += length
            
            mean_wss = total_wss / total_length
            vessel_wss[vessel_id] = mean_wss
        
        # Adjust the radius of segments based on the mean WSS of their vessel
        for vessel_id, segment_ids in associated_vessels.items():
            mean_wss = vessel_wss[vessel_id]
            first_for_vessel = True
            
            for segment_id in segment_ids:
                segment = self.tree.segment_dict[segment_id]
                if mean_wss <= lower_bound:
                    if first_for_vessel:
                        radius = segment.radius
                        k_down = np.exp(-alpha * (1 / (radius - r_min/2)))
                        r_n_plus_1 = k_down * delta_t * (mean_wss - wss_base) + radius
                    segment.radius = r_n_plus_1 # type: ignore
                    radius_changed_flag = True
                    if verbose and first_for_vessel:
                        self.logger.log(f"Decreased radius of Vessel {vessel_id} from: {radius} to {r_n_plus_1} due to mean WSS: {mean_wss}") # type: ignore
                elif mean_wss >= upper_bound:
                    if first_for_vessel:
                        radius = segment.radius
                        k_up = 0.2
                        r_n_plus_1 = k_up * delta_t * (mean_wss - wss_base) + radius
                        if r_n_plus_1 > r_max:
                            if verbose and first_for_vessel:
                                self.logger.log(f"Attempt to adjust vessel size beyond maximum ({r_max}) to ({r_n_plus_1}) blocked")
                            r_n_plus_1 = r_max
                    segment.radius = r_n_plus_1 # type: ignore
                    radius_changed_flag = True
                    if verbose and first_for_vessel:
                        self.logger.log(f"Increased radius of Vessel {vessel_id} from: {radius} to {r_n_plus_1} due to mean WSS: {mean_wss}") # type: ignore
                else:
                    if verbose and first_for_vessel:
                        self.logger.log(f"Did not change radius of Vessel {vessel_id} due to mean WSS: {mean_wss}")
                first_for_vessel = False

        return radius_changed_flag
    
    def adjust_raidus_up(self,vessel_id:int,vessel_dict,k_up:float=0.2,delta_t:float=1e-6,mean_wss:float=10,wss_base:float=5):
        """
        Helper function to perform the increasing radius adjustment based on the wss value

        :param vessel_id: A unique id number representing the vessel.
        :param vessel_dict: A dictionary containing the segment ID's associated with the vessel ID {vessel_id:list_of_seg_ids}.
        :param k_up: A static rate controlling parameter.
        :param delta_t: A step size controlling parameter.
        :param mean_wss: The current wss value in the system.
        :param wss_base: The base wss that we are trying to correct towards.
        """
        if mean_wss < wss_base:
            raise ValueError(f"Adjusting radius up only works with a wss value ({mean_wss}) greater than wss base ({wss_base})")
        seg_ids = vessel_dict[vessel_id]
        for segment_id in seg_ids:
            segment = self.tree.segment_dict[segment_id]
            radius = segment.radius
            r_n_plus_1 = k_up * delta_t * (mean_wss - wss_base) + radius
            segment.radius = r_n_plus_1

        self.mat_handler.set_force_geometry(True)

        return
    
    def adjust_raidus_down(self,vessel_id:int,vessel_dict,alpha:float,r_min:float,delta_t:float,mean_wss:float,wss_base:float):
        """
        Helper function to perform the decreasing radius adjustment based on the wss value

        :param vessel_id: A unique id number representing the vessel.
        :param vessel_dict: A dictionary containing the segment ID's associated with the vessel ID {vessel_id:list_of_seg_ids}.
        :param alpha: A rate controlling parameter for the exponential decay approaching r_min,
        :param r_min: A minimum raidus intended to limit the rate of vessel size reduction as it approaches a minimum.
        :param delta_t: A step size controlling parameter.
        :param mean_wss: The current wss value in the system.
        :param wss_base: The base wss that we are trying to correct towards.
        """
        if mean_wss > wss_base:
            raise ValueError(f"Adjusting radius down only works with a wss value ({mean_wss}) less than wss base ({wss_base})")
        seg_ids = vessel_dict[vessel_id]
        for segment_id in seg_ids:
            segment = self.tree.segment_dict[segment_id]
            radius = segment.radius
            k_down = np.exp(-alpha * (1 / (radius - r_min)))
            r_n_plus_1 = k_down * delta_t * (mean_wss - wss_base) + radius
            segment.radius = r_n_plus_1

        self.mat_handler.set_force_geometry(True)

        return

    def check_and_mark_vital_pathways(self):
        """
        Function to make a graph representation of the tree and then evaluate where the critical connections that if broken would disconnect the graph are.

        :return: A dictionary with keys being segment ids and values being a boolean stating if the segment is critical to the structure.
        """
        graph = self._make_connectivity_graph()
        critical_connections = graph.get_critical_connections()
        
        return critical_connections


    def _make_connectivity_graph(self) -> GraphRepresentation:
        """
        Function to build a connectivity graph of the tree

        :return: A graph representation of the tree.
        """
        graph = GraphRepresentation()
        graph.build_undirected(self.tree)
        return graph

    def check_for_pruning(self, pruning_threshold:float) -> dict:
        """
        This function creates a boolean mapping for every Segment ID based on the radius of the segment
        This boolean mapping is intended to be used to identify which segments should be pruned

        :param pruning_threshold: A float value indicating the threshold for the boolean map
        :return: A dictionary with Segment IDs as keys and Booleans as values.
        """
        pruning_dict = {}
        for segment_id in self.tree.segment_dict.keys():
            radius = self.tree.segment_dict[segment_id].radius
            if radius <= pruning_threshold:
                pruning_dict.update({segment_id:True})
            else:
                pruning_dict.update({segment_id:False})
            
        return pruning_dict

    def perform_pruning_routine(self, pruning_dict:dict, vital_pathway_dict:dict):
        """
        This function takes information about pruning candidates and vital pathways in the tree
        It then modifies the tree by removing segments from the tree in they are not vital and marked for pruning.
        if a segment ID is marked for pruning then all other segment ID's in its vessel segment will also be pruned 

        :param pruning_dict: A dictionary with Segment IDs as keys and Booleans as values.
        :param vital_pathway_dict: A dictionary with Segment IDs as keys and Booleans as values.
        :return: A boolean that indicates if any segments were pruned.
        """
        associated_vessels = self.get_vessels_from_segments()
        pruned_segment_ids = []
        segment_pruned = False
        for segment_id in pruning_dict.keys():
            segment_is_prunable = pruning_dict[segment_id]
            segment_is_vital = vital_pathway_dict[segment_id]
            if (segment_is_prunable and not segment_is_vital) and (not segment_id in pruned_segment_ids):
                sublist_info = self._find_id_sublist(associated_vessels,segment_id)
                if sublist_info is None:
                    raise ValueError(f"Segment ID: {segment_id} selected for pruning not found in vessel groupings")
                else:
                    vessel_id, segment_ids_in_vessel = sublist_info
                    pruned_vessel_seg_ids = self.prune_vessel(vessel_id,associated_vessels)
                    self.logger.log(f"Vessel {vessel_id} containing segments {segment_ids_in_vessel} pruned.")
                    pruned_segment_ids.extend(pruned_vessel_seg_ids)
                    segment_pruned = True


        return segment_pruned, pruned_segment_ids
    
    def prune_vessel(self, vessel_id:int, vessel_dict:dict):
        """
        This function takes a vessel ID and a dictionary specifying which segments are in which vessel and then removes those segments
        This function has no vital pathway information and render the tree unusuable if utilised incorrectly.
        Additionally this function instructs the tree to recalculate all junction information.

        :param vessel_id: A unique id number representing the vessel.
        :param vessel_dict: A dictionary containing the segment ID's associated with the vessel ID {vessel_id:list_of_seg_ids}.
        :return: A list of the segment IDs which were pruned
        """
        seg_id_list = vessel_dict[vessel_id]
        for seg_id in seg_id_list:
            self.tree.remove_segment(seg_id)

        self.tree.reset_junctions()
        self.tree.populate_junctions()
        return seg_id_list
    
    def perform_pruning_routine_recursive(self, pruning_threshold:float,verbose=False) -> Tuple[bool,List[int]]:
        """
        This function takes a pruning treshold and recursively removes the smalled vessl under the threshold.
        It does this by claculating connectivity and effective radii of the connected segments and then pruning them.
        if a segment ID is marked for pruning then all other segment ID's in its vessel segment will also be pruned 

        :param pruning_threshold: A float value specifiying the maximum pruning threshold.
        :param verbose: A boolean indicating if extra information should be printed.
        :return: A boolean that indicates if any segments were pruned and a list of Pruned segments.
        """
        if verbose:
            self.logger.log(f"Entering Pruning Routine")
        
        pruned_segment_ids = []
        segments_pruned_in_recursion = None
        segment_pruned = False
        associated_vessels = self.get_vessels_from_segments()
        vital_pathway_dict = self.check_and_mark_vital_pathways()
        vessel_radii_dict = {}
        for vessel_id in associated_vessels.keys():
            segment_ids_in_vessel = associated_vessels[vessel_id]
            total_length = 0
            weighted_radii_contribution = 0
            for segment_id in segment_ids_in_vessel:
                length = self.tree.length(segment_id)
                radius = self.tree.segment_dict[segment_id].radius

                total_length += length
                weighted_radii_contribution += radius*length

            mean_vessel_radii = weighted_radii_contribution / total_length
            if verbose:
                self.logger.log(f"Vessel {vessel_id} has radii: {mean_vessel_radii}")
            for segment_id in segment_ids_in_vessel:
                self.tree.segment_dict[segment_id].radius = mean_vessel_radii

            vessel_radii_dict.update({vessel_id:mean_vessel_radii})
        
        min_id = min(vessel_radii_dict, key=vessel_radii_dict.get) # type: ignore
        self.logger.log(f"Smallest Vessel ({min_id}) has radii: {vessel_radii_dict[min_id]}, Pruning Threshold is: {pruning_threshold}")
        self.logger.log(f"Vessel Pruned is: {vessel_radii_dict[min_id] < pruning_threshold}")
        if vessel_radii_dict[min_id] < pruning_threshold:
            pruned_vessel_seg_ids = self.prune_vessel(min_id,associated_vessels)
            pruned_segment_ids.extend(pruned_vessel_seg_ids)
            segment_pruned = True
            self.logger.log(f"Vessel {min_id} containing segments {pruned_vessel_seg_ids} pruned.")
            # self.tree._set_node_and_segement_numbers_by_bfs()
            if verbose:
                self.logger.log(f"Entering Recursion")
            _,segments_pruned_in_recursion = self.perform_pruning_routine_recursive(pruning_threshold)
        if not segments_pruned_in_recursion is None:
            pruned_segment_ids.extend(segments_pruned_in_recursion)

        # Final Fusing of Radii for vessels.
        associated_vessels = self.get_vessels_from_segments()
        vessel_radii_dict = {}
        for vessel_id in associated_vessels.keys():
            segment_ids_in_vessel = associated_vessels[vessel_id]
            total_length = 0
            weighted_radii_contribution = 0
            for segment_id in segment_ids_in_vessel:
                length = self.tree.length(segment_id)
                radius = self.tree.segment_dict[segment_id].radius

                total_length += length
                weighted_radii_contribution += radius*length

            mean_vessel_radii = weighted_radii_contribution / total_length
            if verbose:
                self.logger.log(f"Vessel {vessel_id} has radii: {mean_vessel_radii}")
            for segment_id in segment_ids_in_vessel:
                self.tree.segment_dict[segment_id].radius = mean_vessel_radii

        return segment_pruned, pruned_segment_ids
    
    def _find_id_sublist(self, dictionary:dict, target_id:int) -> Union[list,None]:
        """
        This function serves to find if a particular segment ID is in a dictionary containing lists of IDs.

        :return: A list containing the dictionary key and value containing the target [key,value] or None
        """
        for key in dictionary.keys():
            if target_id in dictionary[key]:
                return [key, dictionary[key]] 
            
        return None  # Return None if the target ID is not found in any sublist
    
    def calculate_tensions(self) -> dict:
        """
        This function serves to calculate the vectors at each node that pull the node to position that best facilitates flow.
        The principle is that the system is most efficient when y junctions are 120 degrees and simple junctions are straight.
        Each segment connected to a node has a characteristic direction vector away from that node and is weighted by diameter.

        :return: A dictionary with node IDs as keys and 3D vectors as values.
        """

        internal_node_ids = self.tree.get_node_ids_internal()
        local_tension_vector_dictionary = {}

        for node_id in internal_node_ids:
            associated_segment_ids, side_of_segment = self.tree.get_segment_ids_on_node(node_id)
            diameters = []
            tangent_versors = []
            for i, segment_id in enumerate(associated_segment_ids):
                diameters.append(2*self.tree.segment_dict[segment_id].radius)
                # tangent versors are calculated as side 2 - side 1 and we want the vector away from the node. 
                if side_of_segment[i] == 1:
                    tangent_versors.append(np.array(self.tree.get_tangent_versor(segment_id)))
                else:
                    tangent_versors.append(-np.array(self.tree.get_tangent_versor(segment_id)))

            result_vector = np.array([0, 0, 0])
            for diameter, vector in zip(diameters,tangent_versors):
                result_vector += diameter*vector
            
            result_vector = result_vector/sum(diameters) 

            local_tension_vector_dictionary.update({node_id,result_vector})
        
        return local_tension_vector_dictionary
    
    def adjust_positions(self, local_tension_vectors:dict, threshold:float=0.05, max_speed:float=1e-6):
        """
        This function serves to adjust the position of each internal node based on the calculated direction of tension
        Movement will not occur unless the magnitude of the vector exceeds a threshold
        Movement size will be limited by maximum migration speed and will be proportional to |vector| - threshold

        :param local_tension_vectors: A dictionary with node IDs as keys and 3D vectors as values.
        :param threshold: Emperical threshold value to prevent excessive migration.
        :param max_speed: Emperical migration speed value to prevent excessive migration.
        :return: A boolean indicaing if any positions were adjusted.
        """
        position_adjust_flag = False

        num_nodes = 0
        num_moved = 0
        for node_id in local_tension_vectors.keys():
            vector = local_tension_vectors[node_id]
            vector_size = np.linalg.norm(vector)
            if vector_size > threshold:
                unit_vector = vector / np.linalg.norm(vector)
                movement_vector = max_speed*(vector-threshold*unit_vector)
                self.tree.node_dict[node_id].move_node(movement_vector)
                self.logger.log(f"Moved node {node_id} by {movement_vector}")
                num_moved += 1
            num_nodes += 1
        
        percent = 100*num_moved/num_nodes
        self.logger.log(f"Percentage of Nodes moved is {percent}")

        if num_moved > 0:
            position_adjust_flag = True

        return position_adjust_flag

    def get_vessels_from_segments(self) -> dict:
        """
        This function converts the tree into a graph structure and then retrieves the segment IDs associated with each individual vessel segment
        
        :return: A Dictionary that contains lists of segment IDs associated with each vessel segment {vessel_id:list of segment ids}.
        """
        graph = GraphRepresentation()
        graph.build_undirected(self.tree)
        vessel_list = graph.get_segments()
        # Convert list of lists to a dictionary
        associated_vessels_dict = {i: vessel for i, vessel in enumerate(vessel_list)}
    

        # self.logger.log(f"List of connected segments")
        # self.logger.log(vessel_list)

        return associated_vessels_dict
    
    def _initialize_vessel_dict(self):
        """
        This function uses get_vessel_from_segments t the tree into a graph structure and then retrieves the segment IDs associated with each individual vessel segment
        
        :return: A Dictionary that contains lists of segment IDs associated with each vessel segment {vessel_id:list of segment ids}.
        """

    def establish_visualizer_base_line(self, visualizer:Visualizer):
        """
        This function serves to populate the visualizer with inital tree information.
        It is essentially a wrapper of the mat_handler.add_properties_to_visualizer method.

        :param visualizer: A Visualizer object that stores and handles visualization.
        :return: The updated Visualizer object.
        """
        uv_sol = self.mat_handler.solution_haemodynamic
        h_sol = self.mat_handler.solution_haematocrit
        o_sol = self.mat_handler.solution_oxygen
        n_p_ref = self.getfem_handler_1D.node_point_ref
        visualizer.create_full_mesh_for_growth(self.tree,uv_sol,h_sol,o_sol,n_p_ref)
        # self.mat_handler.add_properties_to_visualizer(visualizer,True,True,True)
        return

    def visualize_sprout_growth(self, visualizer:Visualizer, file_name:str, save:bool=True, display:bool=False):
        """
        This function serves to populate the visualizer with sprout growth information and save or display the results.
        This function only populates the sprouts and growth vectors.

        :param visualizer: A Visualizer object that stores and handles visualization.
        :param file_name: A string indicating the file name of resulting visualization.
        :param save: A boolean indication if the visualization should be saved.
        :param display: A boolean indication if the visualization should be displayed.
        :return: The updated Visualizer object.
        """
        # visualizer.clear_mesh_layer(3)
        # visualizer.clear_mesh_layer(4)
        # visualizer.clear_mesh_layer(5)
        # visualizer.add_specific_segments_to_visualizer(self.tree,self.sprout_to_segment_id_list) 
        # visualizer.update_sprout_dict_to_visualizer(self.sprout_dict)
        # visualizer.add_growth_directions_to_visualizer(self.sprout_dict,self.growth_vector_dict)
        visualizer.update_mesh_for_growth(self.tree,self.sprout_dict,self.sprout_to_segment_id_list,self.growth_vector_dict)

        visualizer.set_file_name(file_name)

        if save:
            visualizer.save_to_file([0,1,2,3,4,5,6])

        if display:
            visualizer.display_mesh([0,1,2,3,4,5,6],"Radius")
            
        # for sprout_to_remove in self.sprouts_to_remove:
        #     visualizer.clear_mesh_object(2,sprout_to_remove)
        
        # self.sprouts_to_remove = []
        # self.sprout_to_segment_id_list = []
        
        return
        








        






        
        






        