import getfem as gf
import numpy as np
import os
from classes.ConfigClass import Config, Logger
from classes.GeometryClasses import TissueHandler, Tree, Segment, Node, Junction, Tissue, Sprout
from classes.MatrixHandlerClasses import MatrixHandler
from scipy.spatial.transform import Rotation as R
import pyvista as pv
from typing import List, Dict, Tuple, Union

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

    def __init__(self, tree:Tree, mat_handler:MatrixHandler, config:Config):
        self.tree = tree
        self.vtx = mat_handler.solution_vegf["vtx"]
        self.vtfem = mat_handler.vtfem
        self.mim = mat_handler.getfem_handler_3D.mim

        self.cells_1D = config.config_access["1D_CONDITIONS"]["num_cells"]
        self.logger = config.logger
        self.output_path = os.path.join(config.return_filepath("output"),config.test_name)

        self.l1 = 5e-5
        self.l2 = 2e-5

        self.step_size = 10e-6
        self.sprout_growth_limit = 15e-5
        self.generation = 0

        self.reset_phase()
        self.reset_phase2()


    def reset_phase(self):
        self.phase = 0
        self.sprout_growth_amount = 0
        self.age = 0
        self.plotter = None
        self.first = True
        self.inital_keys = []

    def reset_phase2(self):
        self.phase2 = 0

    def sample_nodes(self, refinement=11, verbose=False) -> Union[List,any]:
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
            local_points = np.linspace(node_1_pos,node_2_pos, refinement)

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

        Mi = gf.asm_interpolation_matrix(self.vtfem,loc_col)
        location_values = Mi.mult(self.vtx)

        location_values = np.array(location_values[:,np.newaxis])
        segment_ids = np.array(segment_ids)[:,np.newaxis]

        self.samples = np.hstack((loc_col[0],loc_col[1],loc_col[2], location_values, segment_ids))
        self.phase = 1

        if verbose:
            self.logger.log("DISPLAYING SAMPLES")
            self.logger.log(self.samples)
            self.logger.log("################## ENDING NODE SAMPLING ##################")
            
        return self.samples

    def sample_gradient(self,location:np.ndarray, verbose=False) -> np.ndarray:
        mesh3D = self.vtfem.mesh()
        mf_du = gf.MeshFem(mesh3D, 1)
        mf_du.set_fem(gf.Fem('FEM_PK_DISCONTINUOUS(3,0)'))

        loc_col = np.hsplit(location,3)

        grad_field = gf.compute_gradient(self.vtfem,self.vtx,mf_du)
        gradient = gf.compute_interpolate_on(mf_du, grad_field, loc_col)

        if verbose:
            self.logger.log("################## SAMPLING GRADIENT ##################")
            self.logger.log("SAMPLING LOCATION")
            self.logger.log(loc_col)
            self.logger.log("LOCAL GRADIENT")
            self.logger.log(gradient)
            self.logger.log("################## SAMPLING COMPLETE ##################")

        return gradient


    def process_samples(self, samples:Union[List,any]=None, inhibition_radius=8e-5, activation_threshold=1, verbose=False) -> Tuple[Union[List,any], int]:
        if self.phase != 1:
            raise ValueError("process_samples requires locations sampled from the 1D space. As such it must be called after sample_nodes().")
        if samples is None:
            samples = self.samples

        # Step 1: Order rows by value (highest to lowest)
        sorted_indices = np.argsort(samples[:, 3])[::-1]
        sorted_array = samples[sorted_indices]

        # Add a 5th column to capture markings
        # Create a column of zeros
        zeros_column = np.zeros((sorted_array.shape[0], 1))

        # Add the zeros_column to the original array along axis=1
        sorted_array = np.hstack((sorted_array, zeros_column))


        # Initialize an index to keep track of the top rows
        current_top_row = 0
        num_passed = 0

        if verbose:
            self.logger.log("################## BEGINNING SAMPLE PROCESSING ##################")
            self.logger.log("DISPLAYING SORTED SAMPLES")
            self.logger.log(sorted_array)

        while current_top_row < sorted_array.shape[0] and sorted_array[current_top_row, 3] > activation_threshold: 
            if sorted_array[current_top_row, -1] == 0:
                # Step 2: Add a 5th column with value 1 to the top row
                sorted_array[current_top_row, -1] = 1

                # Step 3: Search in a radius and mark points within the radius with -1 in the 5th row
                top_row_position = sorted_array[current_top_row, :3]
                distances = np.linalg.norm(sorted_array[:, :3] - top_row_position, axis=1)
                mask = (distances <= inhibition_radius) & (sorted_array[:, -1] != 1)
                sorted_array[mask, -1] = -1

                # Increment the number of passed points
                num_passed += 1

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

    def make_sprout_bases(self,corrective_step=0.4, verbose=False) -> Dict:
        if self.phase != 2:
            raise ValueError("make_sprout_bases requires a processed array of locations sampled from the 1D space. As such it must be called after process_samples.")

        if verbose:
            self.logger.log("################## MAKING SPROUT BASES ##################")

        self.base_nodes = {}
        a = corrective_step

        for sprouts in range(self.num_passed):
            location = self.processed_samples[sprouts,:3]
            segment_id = self.processed_samples[sprouts,4]

            node_1_id = self.tree.segment_dict[segment_id].node_1_id
            node_2_id = self.tree.segment_dict[segment_id].node_2_id
            node_1_loc, node_2_loc = self.tree.get_segment_node_locations(segment_id)

            if np.allclose(location, node_1_loc,1e-8):
                if self.tree.check_node_in_junction(node_1_id) or not self.tree.check_node_internal(node_1_id):
                    component1 = [element * (1-a) for element in node_1_loc]
                    component2 = [element * a for element in node_2_loc]
                    corrected_loc = [x + y for x, y in zip(component1, component2)]
                    new_node_id = self.tree.break_segment(segment_id, corrected_loc)
                    self.base_nodes.update({sprouts:{"id":new_node_id,"new":True}})
                else:
                    self.base_nodes.update({sprouts:{"id":node_1_id,"new":False}})
            elif np.allclose(location, node_2_loc,1e-8):
                if self.tree.check_node_in_junction(node_2_id) or not self.tree.check_node_internal(node_2_id):
                    component1 = [element * (1-a) for element in node_2_loc]
                    component2 = [element * a for element in node_1_loc]
                    corrected_loc = [x + y for x, y in zip(component1, component2)]
                    new_node_id = self.tree.break_segment(segment_id, corrected_loc)
                    self.base_nodes.update({sprouts:{"id":new_node_id,"new":True}})
                else:
                    self.base_nodes.update({sprouts:{"id":node_2_id,"new":False}})
            else:
                new_node_id = self.tree.break_segment(segment_id, location)
                self.base_nodes.update({sprouts:{"id":new_node_id,"new":True}})

        self.phase = 3
        if verbose:
            self.logger.log("################## SPROUT BASES MADE ##################")

        return self.base_nodes

    def make_sprouts(self, verbose=False) -> Dict:
        if self.phase != 3:
            raise ValueError("make_sprouts requires the establishment of sprout bases. As such it must be called after using make_sprout_bases.")
        self.sprout_dict = {}

        if verbose:
            self.logger.log("################## MAKING SPROUT OBJECTS ##################")

        for sprouts in self.base_nodes.keys():
            new_sprout = Sprout(None,self.processed_samples[sprouts,:3],\
                self.processed_samples[sprouts,4],self.tree,self.base_nodes[sprouts]["id"])
            self.sprout_dict.update({sprouts:new_sprout})

        self.phase = 4

        if verbose:
            self.logger.log("################## SPROUT OBJECTS MADE ##################")

        return self.sprout_dict
    
    @staticmethod
    def _grad_to_vector(grad):
        # PLACEHOLDER FOR NEEDED FUNCTIONALITY
        vec = grad.flatten()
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


    def grow_sprout(self,sprout_id,max_angle=80,stochastic=False,stochastic_angle=5, verbose=False):
        if self.phase != 4:
            raise ValueError("grow_sprout requires the establishment of the sprouts. As such it must be called after using make_sprouts.")
        if self.phase2 != 0:
            raise ValueError("grow_sprout is the first step in the secondary loop. Call the sprout growth methods in sequence.")

        if verbose:
            self.logger.log("################## GROWING SPROUT ##################")

        loc = self.sprout_dict[sprout_id].get_tip_loc()
        gradient = self.sample_gradient(loc)
        step_size = self.step_size

        #GRAD TO VECTOR
        vec = self._grad_to_vector(gradient)

        if False:
            self.logger.log("DISPLAYING GRADIENT VECTOR")
            self.logger.log(vec)

        # PROBLEM HERE?
        angle, primary_vector, base_case = self.sprout_dict[sprout_id].calculate_angle(vec)
        if verbose:
            self.logger.log(f"Angle of segments to gradient: {angle}")

        # if base_case:
        #     if angle > max_angle:
        #         if verbose:
        #             self.logger.log(f"Angle adjusted to: {max_angle}")
        #         vec = self._adjust_secondary_vector(primary_vector,vec,max_angle)
        # else:
        if angle < max_angle:
            if verbose:
                self.logger.log(f"Angle adjusted to: {max_angle}")
            vec = self._adjust_secondary_vector(primary_vector,vec,max_angle)

        if stochastic:
            random_factor = np.random.random()
            random_angle = 2*stochastic_angle*random_factor - stochastic_angle
            if verbose:
                self.logger.log(f"Applying stochastic adjustment of: {random_angle}")
            vec = self.add_stochastic_noise(primary_vector,stochastic_angle)

        # normalize vector
        vec /= np.linalg.norm(vec)

        step_loc = loc + step_size*vec
        self.sprout_dict[sprout_id].add_step(step_loc)

        if verbose:
            self.logger.log("################## SPROUT GROWN ##################")

        return step_loc

    def check_for_tip_to_sprout(self, verbose=False):
        tips = []
        sprout_ids = []
        for keys in self.sprout_dict.keys():
            tips.append(self.sprout_dict[keys].get_tip_loc())
            sprout_ids.append(keys)

        i = 0
        distances = np.zeros([len(self.sprout_dict.keys()),len(self.sprout_dict.keys())])
        pairs = []
        key_list = list(self.sprout_dict.keys())
        for i, tip in enumerate(tips):
            for j, keys in enumerate(key_list):
                if verbose:
                    self.logger.log("SHADOW DICT")
                    self.logger.log(self.sprout_dict[keys].shadow_node_dict)
                matching_point, distance = self.sprout_dict[keys].in_search_radius(self.l1,self.l2,tip)
                if matching_point != None and distance != 0:
                    pairs.append([sprout_ids[i],matching_point,keys])
                    if verbose:
                        self.logger.log("DISTANCES")
                        self.logger.log(f"[{key_list.index(sprout_ids[i])}{j}]")
                        self.logger.log(distances)
                    distances[key_list.index(sprout_ids[i]),j] = distance

            # i += 1

        return pairs, distances

    def check_for_tip_to_segment(self,inhibition_radius=8e-5,corrective_step=0.1):
        tips = []
        bases = []
        sprout_ids = []
        for keys in self.sprout_dict.keys():
            tips.append(self.sprout_dict[keys].get_tip_loc())
            bases.append(self.sprout_dict[keys].get_base_loc())
            sprout_ids.append(keys)

        key_list = list(self.sprout_dict.keys())

        i = 0
        a = corrective_step
        distances = np.zeros([len(self.sprout_dict.keys()),len(self.tree.segment_dict.keys())])
        pairs = []
        for tip in tips:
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

                    if np.array_equal(matching_point, node_1_loc):
                        if self.tree.check_node_in_junction(node_1_id) or not self.tree.check_node_internal(node_1_id):
                            component1 = [element * (1-a) for element in node_1_loc]
                            component2 = [element * a for element in node_2_loc]
                            matching_point = [x + y for x, y in zip(component1, component2)]
                    elif np.array_equal(matching_point, node_2_loc):
                        if self.tree.check_node_in_junction(node_2_id) or not self.tree.check_node_internal(node_2_id):
                            component1 = [element * (1-a) for element in node_2_loc]
                            component2 = [element * a for element in node_1_loc]
                            matching_point = [x + y for x, y in zip(component1, component2)]

                    pairs.append([sprout_ids[i],matching_point,keys])
                    distances[key_list.index(sprout_ids[i]),keys] = distance

            i += 1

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
                    self.logger.log(f"PAIR = {pair}")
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

    def resolve_anastomosis_process(self,tip_info,verbose=False):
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
                # Cut the target sprout to facilitate the anastomosis
                dangling_points = self.sprout_dict[target_sprout_id].sever_sprout(matching_point)

                # Attach the primary and target sprouts
                tip_primary_id = self.tree.attach_sprout(self.sprout_dict[primary_sprout_id])
                tip_target_id = self.tree.attach_sprout(self.sprout_dict[target_sprout_id])

                if verbose:
                    self.logger.log(f"TIP PRIMARY ID: {tip_primary_id}")
                    self.logger.log(f"TIP TARGET ID: {tip_target_id}")

                # Add the final connecting segment
                connecting_seg_id = self.tree.add_segment(tip_primary_id,tip_target_id)

                # Remove the sprouts from the iteration process.
                self.sprout_dict.pop(primary_sprout_id)
                self.sprout_dict.pop(target_sprout_id)

                self.anastomosis_pairs = {key: value for key, value in self.anastomosis_pairs.items() if (value[0][2] != primary_sprout_id) and value[-1] == "sprouts"}
                self.anastomosis_pairs = {key: value for key, value in self.anastomosis_pairs.items() if (value[0][2] != target_sprout_id) and value[-1] == "sprouts"}

                if verbose:
                    self.logger.log(f"REMAINING LEN OF SPROUT DICT: {len(self.sprout_dict)}")

                # Reintroduce any dangling sprouts to the system: IF YOU WANT TO CUT INSTEAD REMOVE BENEATH THIS
                # if len(dangling_points) > 0:
                #     dangling_sprout = Sprout(None,self.tree.node_dict[tip_target_id].location(),connecting_seg_id,self.tree,tip_target_id)
                #     for point in dangling_points:
                #         dangling_sprout.add_step(point)
                        
                # self.sprout_dict.update({target_sprout_id:dangling_sprout})

                
            return 

        elif tip_info[-1] == "segments":
            primary_sprout_id = tip_info[0][0] 
            matching_point = tip_info[0][1] 
            segment_id = tip_info[0][2]

            # Attach the primary sprout
            tip_primary_id = self.tree.attach_sprout(self.sprout_dict[primary_sprout_id])

            # Add the final connecting segment
            if verbose:
                self.logger.log(f"ATTACHING TIP TO SEGMENT")
                self.logger.log(f"TIP PRIMARY ID: {tip_primary_id}")
                self.logger.log(f"MATCHING POINT ID: {tuple(matching_point)}")

            connecting_id = self.tree.break_segment(segment_id,tuple(matching_point))
            self.tree.add_segment(tip_primary_id,connecting_id)

            # Remove the sprouts from the iteration process.
            self.sprout_dict.pop(primary_sprout_id)

            self.anastomosis_pairs = {key: value for key, value in self.anastomosis_pairs.items() if (value[0][2] != primary_sprout_id) and value[-1] == "sprouts"}

            if verbose:
                self.logger.log(f"REMAINING LEN OF SPROUT DICT: {len(self.sprout_dict)}")

        return
    
    def visualize_geometry_old(self):
        point_list = []
        node_ids = []  # List to store node IDs
        for keys in self.tree.node_dict.keys():
            point = self.tree.node_dict[keys].spatial_location
            point_list.append(point)
            node_ids.append(keys)  # Append node ID to the list

        line_connectivity = []
        for keys in self.tree.segment_dict.keys():
            line_connectivity.extend([2, self.tree.segment_dict[keys].node_1_id, self.tree.segment_dict[keys].node_2_id])

        number_of_lines = self.tree.count_segments()
        current_point_id = self.tree.count_nodes()

        for keys in self.sprout_dict.keys():
            next_point_id = self.sprout_dict[keys].base_node_id
            for i in range(self.sprout_dict[keys].tip_node):
                next_point = self.sprout_dict[keys].shadow_node_dict[i+1]

                last_point_id = next_point_id
                next_point_id = current_point_id

                point_list.append(next_point)
                node_ids.append(next_point_id)
                line_connectivity.extend([2, last_point_id, next_point_id])
                number_of_lines += 1
                current_point_id += 1

        mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)

        # Add point data for node IDs
        mesh.point_data["Node IDs"] = node_ids

        # Plot the mesh with annotations
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, line_width=5, scalars="Node IDs", render_points_as_spheres=True)
        
        # Show the plot
        plotter.show()

    def visualize_geometry(self,plotter=None,last=False):
        # Plot the mesh with annotations
        if plotter is None:
            plotter = pv.Plotter()
        else:
            self.first = False


        # Iterate through line segments and add them to the plotter with different line widths
        for keys in self.tree.segment_dict.keys():
            xyz1,xyz2 =self.tree.get_segment_node_locations(keys)
            center = [(x+y)/2 for x,y in zip(xyz2,xyz1)]
            direction = [x-y for x,y in zip(xyz2,xyz1)]
            radius = self.tree.segment_dict[keys].radius
            height = np.linalg.norm(direction)
            if self.first: 
                plotter.add_mesh(pv.Cylinder(tuple(center),tuple(direction),radius,height), color='blue')
                self.inital_keys.append(keys)
            elif not keys in self.inital_keys or not keys in self.inital_keys:
                plotter.add_mesh(pv.Cylinder(tuple(center),tuple(direction),radius,height), color='lightblue')

        for keys in self.sprout_dict.keys():
            sprout = self.sprout_dict[keys]
            for i in range(sprout.tip_node):
                xyz1 = sprout.shadow_node_dict[i]
                xyz2 = sprout.shadow_node_dict[i+1]
                center = [(x+y)/2 for x,y in zip(xyz2,xyz1)]
                direction = [x-y for x,y in zip(xyz2,xyz1)]
                radius = 2e-6
                height = np.linalg.norm(direction)
                plotter.add_mesh(pv.Cylinder(tuple(center),tuple(direction),radius,height), color='lightgreen')
        # Show the plot
        if last == True:
            plotter.show(screenshot=(os.path.join(self.output_path,f"Geometry_Generation_{self.generation}.png")),window_size=(1200, 1200))
        elif self.first:
            plotter.show(screenshot=(os.path.join(self.output_path,f"Geometry_{self.age}.png")),window_size=(1200, 1200))
        else:
            plotter.show(creenshot=(os.path.join(self.output_path,f"Geometry_{self.age}.png")),window_size=(1200, 1200))

        return plotter

    def initialize_growth(self):
        self.reset_phase()
        self.sample_nodes()
        self.process_samples()
        self.make_sprout_bases()
        self.make_sprouts()
        self.past_first_growth = False
        self.l1 = 5e-5

    def take_growth_step(self,visualize=False):
        self.reset_phase2()
        for i in self.sprout_dict.keys():
            self.grow_sprout(i)
        self.phase2 += 1
        if visualize == True:
            self.plotter = self.visualize_geometry(self.plotter)
        if self.past_first_growth == True:
            resolve_anastomosis = self.run_anastomosis_candidate_checks()
            if resolve_anastomosis:
                while len(self.anastomosis_pairs) > 0:
                    pair = self.anastomosis_pairs.popitem()[-1]
                    self.resolve_anastomosis_process(pair)


        self.past_first_growth = True
        self.sprout_growth_amount += self.step_size
        if self.sprout_growth_amount >= self.sprout_growth_limit:
            self.logger.log(F"MAXIMUM SPROUT GROWTH LIMIT REACHED")
            self.sprout_dict = {}



    def run_growth_process(self):
        self.initialize_growth()
        while len(self.sprout_dict) > 0:
            self.take_growth_step()
            self.l1 += self.step_size/2
            self.age += 1
        # self.visualize_geometry(last=True)
        self.generation += 1
        

        


        







        






        
        






        