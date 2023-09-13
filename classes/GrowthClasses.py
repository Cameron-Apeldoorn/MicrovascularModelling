import getfem as gf
import numpy as np
from classes.GeometryClasses import TissueHandler, Tree, Segment, Node, Junction, Tissue, Sprout
from classes.MatrixHandlerClasses import MatrixHandler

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

    def __init__(self, tree, mat_handler, config):
        self.tree = tree
        self.vtx = mat_handler.solution_vegf["vtx"]
        self.vtfem = mat_handler.vtfem
        self.mim = mat_handler.getfem_handler_3D.mim

        self.cells_1D = config.config_access["1D_CONDITIONS"]["num_cells"]

        self.l1 = 5e-5
        self.l2 = 5e-5

        self.phase = 0

    def sample_nodes(self, refinement=1):
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("vt", self.vtfem)
        model.set_fem_variable("vt", self.vtx)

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

            master_points.append(local_points)
            # Store the segment ID for each point
            segment_ids.extend([keys] * len(local_points))
        
        location_array = np.array(master_points)

        location_values = model.interpolation(self.mim, "vt", location_array)

        self.samples = np.hstack((location_array, location_values, np.array(segment_ids)[:, np.newaxis]))
        self.phase = 1
            
        return self.samples

    def sample_gradient(self,location):
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("vt", self.vtfem)
        model.set_fem_variable("vt", self.vtx)
        gradient = model.interpolation(self.mim, "Grad_vt", location)

        return gradient


    def process_samples(self, samples=None, search_radius=2e-5, activation_threshold=0.005):
        if samples is None:
            samples = self.samples

        # Step 1: Order rows by value (highest to lowest)
        sorted_indices = np.argsort(samples[:, 3])[::-1]
        sorted_array = samples[sorted_indices]

        # Add a 5th column to capture markings
        np.hstack((sorted_array, np.zeros((sorted_array.shape[0], 1))))

        # Initialize an index to keep track of the top rows
        current_top_row = 0
        num_passed = 0

        while current_top_row < sorted_array.shape[0] and sorted_array[current_top_row, 3] > activation_threshold: 
            if sorted_array[current_top_row, -1] == 0:
                # Step 2: Add a 5th column with value 1 to the top row
                sorted_array[current_top_row, -1] = 1

                # Step 3: Search in a radius and mark points within the radius with -1 in the 5th row
                top_row_position = sorted_array[current_top_row, :3]
                distances = np.linalg.norm(sorted_array[:, :3] - top_row_position, axis=1)
                mask = (distances <= search_radius) & (sorted_array[:, -1] != 1)
                sorted_array[mask, 4] = -1

                # Increment the number of passed points
                num_passed += 1

            # Move to the next top remaining row
            current_top_row += 1

        # Extract passed rows into a new array
        passed_array = sorted_array[sorted_array[:, -1] == 1]
        self.processed_samples = passed_array
        self.num_passed = num_passed
        self.phase = 2

        if num_passed == 0:
            raise ValueError("There were no locations that passed the process under current conditions.")

        return passed_array, num_passed

    def make_sprout_bases(self):
        if self.phase != 2:
            raise ValueError("make_sprout_bases requires a processed array of locations sampled from the 1D space. As such it must be called after process_samples.")

        self.base_nodes = {}

        for sprouts in range(self.num_passed):
            location = self.processed_samples[sprouts,:3]
            segment_id = self.processed_samples[sprouts,4]

            node_1_loc, node_2_loc = self.tree.get_segment_node_locations(segment_id)

            if location == node_1_loc:
                self.base_nodes.update({sprouts:{"id":self.tree.segment_dict[segment_id].node_1_id,"new":False}})
            elif location == node_2_loc:
                self.base_nodes.update({sprouts:{"id":self.tree.segment_dict[segment_id].node_2_id,"new":False}})
            else:
                new_node_id = self.tree.break_segment(segment_id, location)
                self.base_nodes.update({sprouts:{"id":new_node_id,"new":True}})

        self.phase = 3
        return self.base_nodes

    def make_sprouts(self):
        if self.phase != 3:
            raise ValueError("make_sprouts requires the establishment of sprout bases. As such it must be called after using make_sprout_bases.")
        self.sprout_dict = {}

        for sprouts in self.base_nodes.keys():
            new_sprout = Sprout(None,self.processed_samples[sprouts,:3],self.processed_samples[sprouts,4],self.tree)
            self.sprout_dict.update({sprouts:new_sprout})

        self.phase = 4

        return self.sprout_dict
    
    @staticmethod
    def _grad_to_vector(grad):
        vec = grad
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


    def grow_sprout(self,sprout_id,max_angle,step_size,stochastic=False,stochastity=5, noisy=True):
        loc = self.sprout_dict[sprout_id].get_tip_loc()
        gradient = self.sample_gradient(loc)

        #GRAD TO VECTOR
        vec = self._grad_to_vector(gradient)

        angle, primary_vector = self.sprout_dict[sprout_id].calculate_angle(vec)
        if noisy:
            print(f"Angle of segments to gradient: {angle}")

        if angle > max_angle:
            if noisy:
                print(f"Angle adjusted to: {max_angle}")
            vec = self._adjust_secondary_vector(primary_vector,vec,max_angle)

        if stochastic:
            random_factor = np.random.random()
            random_angle = 2*stochastity*random_factor - stochastity
            if noisy:
                print(f"Applying stochastic adjustment of: {random_angle}")
            vec = self._adjust_secondary_vector(primary_vector,vec,random_angle)

        # normalize vector
        vec /= np.linalg.norm(vec)

        step_loc = loc + step_size*vec
        self.sprout_dict[sprout_id].add_step(step_loc)

        return step_loc

    def check_for_tip_to_sprout(self):
        tips = []
        for keys in self.sprout_dict.keys():
            tips.append(self.sprout_dict[keys].get_tip_loc())

        i = 0
        distances = np.empty([len(self.sprout_dict.keys()),len(self.sprout_dict.keys())])
        pairs = []
        for tip in tips:
            for keys in self.sprout_dict.keys():
                matching_point, distance = self.sprout_dict[keys].in_search_radius(self.l1,self.l2,tip)
                if matching_point != -1:
                    pairs.append([i,matching_point,keys])
                    distances[i,matching_point] = distance

            i += 1

        return pairs, distances

    def check_for_tip_to_segment(self):
        tips = []
        for keys in self.sprout_dict.keys():
            tips.append(self.sprout_dict[keys].get_tip_loc())

        i = 0
        distances = np.empty([len(self.sprout_dict.keys()),len(self.sprout_dict.keys())])
        pairs = []
        for tip in tips:
            for keys in self.tree.segment_dict.keys():
                if i != keys:
                    matching_point, distance = self.tree.in_search_radius(self.l1,self.l2,tip,keys)
                    if matching_point != -1:
                        pairs.append([i,matching_point,keys])
                        distances[i,matching_point] = distance

            i += 1

        return pairs, distances

    def check_for_inhibited_range(self,sprout_id,point,inhbition_radius):
        base_loc = self.sprout_dict[sprout_id].get_base_loc()
        


    def run_anastomosis_candidate_checks(self):
        pairs_check1, distances_sprout = self.check_for_tip_to_sprout()
        pairs_check2, distances_segment = self.check_for_tip_to_segment()

        # Check if both lists are empty
        if not pairs_check1 and not pairs_check2:
            return -1

        # Create a dictionary to group pairs by their first number
        grouped_pairs = {}

        # Group pairs from check1
        for pair in pairs_check1:
            first_number, second_number = pair
            if first_number not in grouped_pairs:
                grouped_pairs[first_number] = []
            grouped_pairs[first_number].append((pair, "check1"))  # Indicate source of pair
        
        # Group pairs from check2
        for pair in pairs_check2:
            first_number, second_number = pair
            if first_number not in grouped_pairs:
                grouped_pairs[first_number] = []
            grouped_pairs[first_number].append((pair, "check2"))  # Indicate source of pair
        
        # Initialize variables to track pairs with shortest distance
        shortest_distances = {}

        # Iterate through grouped pairs
        for first_num, pairs in grouped_pairs.items():
            shortest_distance = float('inf')
            shortest_pair = None
            
            # Find the pair with the shortest distance for the current group
            for pair in pairs:
                distance = distances_sprout[pair[0], pair[1]] if pair in pairs_check1 else distances_segment[pair[0], pair[1]]
                if distance < shortest_distance:
                    shortest_distance = distance
                    shortest_pair = pair
            
            # Store the shortest pair for the current group
            shortest_distances[first_num] = shortest_pair

        # Now shortest_distances dictionary contains the shortest pairs for each group
        self.anastomosis_pairs = shortest_distances
        return 1


        


        







        






        
        






        