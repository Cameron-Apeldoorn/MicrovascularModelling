import json
import numpy as np
import pyvista as pv
from scipy.spatial import distance
from scipy.integrate import simpson
from operator import length_hint
from typing import List, Dict, Tuple, Union
from classes.ConfigClass import Config


class Node:
    """
    A class used to handle the information needed to define a single node in the vascular tree.

    ----------
    Class Attributes
    ----------
    __NODE_COUNT : int
        An integer stating the total number of nodes in the system
    
    __INLET_COUNT : int
        An integer stating the total number of nodes in the system that are inlets
    
    __OUTLET_COUNT : int
        An integer stating the total number of nodes in the system that are outlets
    
    __X_LIM : [int, int]
        A range of valid X coordinate values

    __Y_LIM : [int, int]
        A range of valid Y coordinate values

    __Z_LIM : [int, int]
        A range of valid Z coordinate values

    ----------
    Instance Attributes
    ----------
    node_id : int
        A unique id number representing the node

    spatial_location : [int, int, int]
        An XYZ coordinate representing the location of the node in 3D space.

    _node_type : int
        An int indicating whether the node is an inlet, an outlet, or a junction
    
    junction_id : int
        A unique id number representing the junction associated with the node, if it is a junction

    ----------
    Class Methods
    ----------  
    increment_count(amount=0)
        Adds or subtracts from the __NODE_COUNT Attribute

    reset_count()
        Resets the __NODE_COUNT Attribute
    
    set_limits([x_min,x_max], [y_min,y_max], [z_min,z_max])
        Sets the values of the limits on valid spatial location coordinates

    ----------
    Instance Methods
    ----------  
    node_type()
        Returns the type of node indicated by _node_type as a string

    x_coord()
        Returns the x component of the spatial location

    y_coord()
        Returns the y component of the spatial location

    z_coord()
        Returns the z component of the spatial location

    location()
         Returns the [x,y,z] spatial location
    
    """

    __NODE_COUNT = 0
    __INLET_COUNT = 0
    __OUTLET_COUNT = 0
    __X_LIM = [0, 100]
    __Y_LIM = [0, 100]
    __Z_LIM = [0, 100]

    def __init__(self, node_id:int, spatial_location:List[float], _node_type:int, junction_id:int=None):
        """
        Initializes a Node object with a unique ID, spatial location, node type, and optional junction ID.

        :param node_id: A unique id number representing the node.
        :param spatial_location: An XYZ coordinate representing the location of the node in 3D space.
        :param _node_type: An int indicating whether the node is an inlet, an outlet, or a junction.
        :param junction_id: A unique id number representing the junction associated with the node, if it is a junction.
        """
        if node_id is None:
            self.node_id = self.__NODE_COUNT
        else:
            self.node_id = node_id

        if spatial_location[0] < Node.__X_LIM[0] or spatial_location[0] > Node.__X_LIM[1]:
            raise ValueError("The x coordinate of this node is not within the spatial limits")
        elif spatial_location[1] < Node.__Y_LIM[0] or spatial_location[1] > Node.__Y_LIM[1]:
            raise ValueError("The y coordinate of this node is not within the spatial limits")
        elif spatial_location[2] < Node.__Z_LIM[0] or spatial_location[2] > Node.__Z_LIM[1]:
            raise ValueError("The z coordinate of this node is not within the spatial limits")
        else:
            self.spatial_location = spatial_location

        self._node_type = _node_type
        self.junction_id = junction_id

    @classmethod
    def increment_count(cls, amount=1):
        """
        Adds or subtracts from the __NODE_COUNT attribute.

        :param amount: The amount to add to the __NODE_COUNT attribute. Defaults to 1.
        """
        cls.__NODE_COUNT += amount

    @classmethod
    def reset_count(cls):
        """
        Resets the __NODE_COUNT, __INLET_COUNT, and __OUTLET_COUNT attributes to 0.
        """
        cls.__NODE_COUNT = 0
        cls.__INLET_COUNT = 0
        cls.__OUTLET_COUNT = 0

    @classmethod
    def increment_inlet(cls, amount=1):
        """
        Adds or subtracts from the __INLET_COUNT attribute.

        :param amount: The amount to add to the __INLET_COUNT attribute. Defaults to 1.
        """
        cls.__INLET_COUNT += amount

    @classmethod
    def increment_outlet(cls, amount=1):
        """
        Adds or subtracts from the __OUTLET_COUNT attribute.

        :param amount: The amount to add to the __OUTLET_COUNT attribute. Defaults to 1.
        """
        cls.__OUTLET_COUNT += amount

    @classmethod
    def set_limits(cls, xlim, ylim, zlim):
        """
        Sets the values of the limits on valid spatial location coordinates.

        :param xlim: A range of valid X coordinate values.
        :param ylim: A range of valid Y coordinate values.
        :param zlim: A range of valid Z coordinate values.
        """
        cls.__X_LIM = xlim
        cls.__Y_LIM = ylim
        cls.__Z_LIM = zlim
    
    def node_type(self):
        """
        Returns the type of node indicated by _node_type as a string.

        :return: A string representing the type of node ('Inlet', 'Outlet', 'Internal').
        """
        if self._node_type == 0:
            return "Inlet"
        elif self._node_type == 1:
            return "Outlet"
        elif self._node_type == 2:
            return "Internal"
        else:
            raise ValueError("The node_type is not correctly set, valid values are: 0, 1, 2")

    def x_coord(self):
        """
        Returns the x component of the spatial location.

        :return: The x coordinate of the node.
        """
        return self.spatial_location[0]

    def y_coord(self):
        """
        Returns the y component of the spatial location.

        :return: The y coordinate of the node.
        """
        return self.spatial_location[1]

    def z_coord(self):
        """
        Returns the z component of the spatial location.

        :return: The z coordinate of the node.
        """
        return self.spatial_location[2]

    def location(self):
        """
        Returns the [x, y, z] spatial location.

        :return: A numpy array representing the XYZ coordinates of the node.
        """
        return np.array([self.spatial_location[0], self.spatial_location[1], self.spatial_location[2]])

    def __str__(self):
        """
        Returns a string representation of the node information.

        :return: A string representing the node's ID, coordinates, type, and junction ID.
        """
        return f"""
        Node Information:
          Node ID: {self.node_id}
          XYZ coordinate: {self.spatial_location}
          Node Type: {self.node_type()}
          Junction ID: {self.junction_id}
      """
 

class Segment:
    """
    A class used to handle the information needed to define a single segment in the vascular tree.

    ----------
    Class Attributes
    ----------
    __SEGMENT_COUNT : int
        An integer stating the total number of segments in the system
    
    __DEFAULT_RADIUS : int
        An integer stating the default radius of newly created segments

    __RADIUS_RANGE : [int, int]
        A pair of integers setting lower and upper bounds of the valid radius values

    ----------
    Instance Attributes
    ----------
    segment_id : int
        A unique id number representing the segment

    radius : int
        A value for the radius of the segment in m

    node_1_id :
        The id number associated with the first node of the segment

    node_2_id :
        The id number associated with the second node of the segment

    ----------
    Class Methods
    ----------  
    increment_count(amount=0)
        Adds or subtracts from the __SEGMENT_COUNT Attribute

    reset_count()
        Resets the __SEGMENT_COUNT Attribute

    set_default_radius(default_radius)
        Sets the default radius of a newly created segment

    ----------
    Instance Methods
    ----------  
    set_radius(radius)
        Set the radius of the segment
    
    area()
        Returns the area of the segment based on its radius

    circumference()
        Returns the circumference of the segment based on its radius

    """

    __SEGMENT_COUNT = 0
    __DEFAULT_RADIUS = 4e-6
    __RADIUS_RANGE = [4e-6, 20e-4]


    def __init__(self, segment_id:int, radius:float, node_1_id:int, node_2_id:int):
        if segment_id == None:
            self.segment_id = self.__SEGMENT_COUNT
        else:
            self.segment_id = segment_id
        

        if radius == None:
            radius = self.__DEFAULT_RADIUS

        if radius < Segment.__RADIUS_RANGE[0]:
            raise ValueError("The provided radius was too small.")
        elif radius > Segment.__RADIUS_RANGE[1]:
            raise ValueError("The provided radius was too large.")
        else:
            self._radius = radius

        self.node_1_id = node_1_id
        self.node_2_id = node_2_id

    @classmethod
    def increment_count(cls, amount:int=1):
        cls.__SEGMENT_COUNT += amount

    @classmethod
    def reset_count(cls):
        cls.__SEGMENT_COUNT = 0

    @classmethod
    def set_default_radius(cls, default_radius:int):
        cls.__DEFAULT_RADIUS = default_radius

    @property
    def radius(self):
        return self._radius

    @radius.setter
    def radius(self, radius:float):
        if radius < Segment.__RADIUS_RANGE[0]:
            raise ValueError("The provided radius was too small.")
        elif radius > Segment.__RADIUS_RANGE[1]:
            raise ValueError("The provided radius was too large.")
        else:
            self._radius = radius

    def area(self):
        return np.pi * self.radius * self.radius

    def circumference(self):
        return 2 * np.pi * self.radius

    def __str__(self):
        return f"""
        Segment Information:
          Segment ID: {self.segment_id}
          Segment Radius: {self.radius}
          Node 1 ID: {self.node_1_id}
          Node 2 ID: {self.node_2_id}
      """  
    


class Junction:
    """
    A class used to handle the information needed to define a single junction in the vascular tree.

    ----------
    Class Attributes
    ----------
    __JUNCTION_COUNT : int
        An integer stating the total number of junctions in the system

    ----------
    Instance Attributes
    ----------
    junction_id : int
        A unique id number representing the junction

    node_id : int
        A unique id number representing the node associated with the junction

    segment_1_id : int
        The id number associated with the first segment of the junction

    segment_2_id : int
        The id number associated with the second segment of the junction

    segment_3_id : int
        The id number associated with the third segment of the junction

    ----------
    Class Methods
    ----------  
    increment_count(amount=0)
        Adds or subtracts from the __JUNCTION_COUNT Attribute

    reset_count()
        Resets the __JUNCTION_COUNT Attribute

    ----------
    Instance Methods
    ----------
    is_connection()
        Returns true if the junction connects only two segments

    is_bifurcation()
        Returns true if the junction connects three segments

    """

    __JUNCTION_COUNT = 0

    def __init__(self, junction_id:int, node_id:int, segment_1_id:int, segment_2_id:int, segment_3_id:int = None):
        if junction_id == None:
            self.junction_id = self.__JUNCTION_COUNT
        else:
            self.junction_id = junction_id

        self.node_id = node_id
        self.segment_1_id = segment_1_id
        self.segment_2_id = segment_2_id
        self.segment_3_id = segment_3_id

    @classmethod
    def increment_count(cls, amount=1):
        cls.__JUNCTION_COUNT += amount

    @classmethod
    def reset_count(cls):
        cls.__JUNCTION_COUNT = 0

    def is_connection(self)-> bool:
        if self.segment_3_id == None:
            return True
        else:
            return False

    def is_bifurcation(self) -> bool:
        if self.segment_3_id != None:
            return True
        else:
            return False

    def segments_in_junction(self):
        if self.segment_3_id == None:
            return 2
        return 3

    def __str__(self):
        return f"""
        Junction Information:
          Junction ID: {self.junction_id}
          Node ID: {self.node_id}
          Segment 1 ID: {self.segment_1_id}
          Segment 2 ID: {self.segment_2_id}
          Segment 3 ID: {self.segment_3_id}
      """  
class Tissue():
    """
    A class used to handle the information needed to define the tissue space.

    ----------
    Class Attributes
    ----------
    __X_LIM : [int, int]
        Min and Max X coordinate values for the tissue

    __Y_LIM : [int, int]
        Min and Max X coordinate values for the tissue

    __Z_LIM : [int, int]
        Min and Max X coordinate values for the tissue

    __TISSUE_COUNT : int
        An integer stating the total number of tissues generated in the system
    ----------
    Instance Attributes
    ----------
    tissue_id: int
        A unique id number representing the tissue

    x_values: [int, int]
        The x coordinates defining the opposite sides of the tissue block

    y_values: [int, int]
        The y coordinates defining the opposite sides of the tissue block

    z_values: [int, int]
        The z coordinates defining the opposite sides of the tissue block

    num_cells: [int, int, int]
        A list of integers specifiying the number of cells in the tissue mesh in each of the cardinal directions

    cell_type: int
        An int specifying the type of cells making up the mesh of the tissue, 0 = Tetrahedron


    ----------
    Class Methods
    ----------      
    increment_count(amount=0)
        Adds or subtracts from the __TISSUE_COUNT Attribute

    reset_count()
        Resets the __TISSUE_COUNT Attribute

    set_limits([x_min,x_max], [y_min,y_max], [z_min,z_max])
        Sets the values of the limits on valid spatial location coordinates

    ----------
    Instance Methods
    ----------  
    bottom_corner():
        Returns the XYZ coordinates of the bottom corner of the tissue

    top_corner():
        Returns the XYZ coordinates of the top corner of the tissue

    define_box([x_min,x_max], [y_min,y_max], [z_min,z_max])
        Sets the values of the limits on valid spatial location coordinates

    define_cells([x_cells,y_cells,z_cells], cell_type)
        Sets the cell characterstics of the tissue mesh 
    
    """

    __X_LIM = [0, 100]
    __Y_LIM = [0, 100]
    __Z_LIM = [0, 100]


    def __init__(self, x_values:List[float], y_values:List[float], z_values:List[int], num_cells:int, cell_type=0, tissue_id:int = None):
        if tissue_id == None:
            self.tissue_id = self.__TISSUE_COUNT
        else:
            self.tissue_id = tissue_id
        
        self.define_box(x_values, y_values, z_values)
        self.num_cells = num_cells

        self._cell_type = cell_type

    @classmethod
    def increment_count(cls, amount=1):
        cls.__TISSUE_COUNT += amount

    @classmethod
    def reset_count(cls):
        cls.__TISSUE_COUNT = 0

    @classmethod
    def set_limits(cls, xlim:float, ylim:float, zlim:float):
        cls.__X_LIM = xlim
        cls.__Y_LIM = ylim
        cls.__Z_LIM = zlim
    
    def define_box(self, x_values:List[float], y_values:List[float], z_values:List[float]):
        if x_values[0] < Tissue.__X_LIM[0] or x_values[0] > Tissue.__X_LIM[1] and x_values[1] < Tissue.__X_LIM[0] or x_values[1] > Tissue.__X_LIM[1]:
            raise ValueError("The x coordinate of the tissue is not within the spatial limits")
        elif y_values[0] < Tissue.__Y_LIM[0] or y_values[0] > Tissue.__Y_LIM[1] and y_values[1] < Tissue.__Y_LIM[0] or y_values[1] > Tissue.__Y_LIM[1]:
            raise ValueError("The y coordinate of the tissue is not within the spatial limits")
        elif z_values[0] < Tissue.__Z_LIM[0] or z_values[0] > Tissue.__Z_LIM[1] and z_values[1] < Tissue.__Z_LIM[0] or z_values[1] > Tissue.__Z_LIM[1]:
            raise ValueError("The z coordinate of the tissue is not within the spatial limits")
        else:
            self.x_values = x_values
            self.y_values = y_values
            self.z_values = z_values

    @property
    def cell_type(self):
        if self._cell_type == 0:
            return "Tetrahedron"
        else:
            raise ValueError("The node_type is not correctly set, valid values are currently: 0")

    def define_cells(self, num_cells:int, cell_type = 0):
        self.num_cells = num_cells
        self._cell_type = cell_type

    def bottom_corner(self) -> List[float]:
        return [self.x_values[0],self.y_values[0],self.z_values[0]]

    def top_corner(self) -> List[float]:
        return [self.x_values[1],self.y_values[1],self.z_values[1]]

    def tissue_limits(self) -> Tuple[List,List,List]:
        xlims = [self.x_values[0],self.x_values[1]]
        ylims = [self.y_values[0],self.y_values[1]]
        zlims = [self.z_values[0],self.z_values[1]]
        return xlims,ylims,zlims

    def check_point_in_bounds(self, point:List[float]) -> bool:
        corner1 = np.array(self.bottom_corner())
        corner2 = np.array(self.top_corner())
        point = np.array(point)

        return np.all(np.logical_and(corner1 <= point, point <= corner2))

    def __str__(self):
        return f"""
        Tissue Information:
          Tissue ID: {self.tissue_id}
          Bottom coordinate: {self.bottom_corner()}
          Top coordinate: {self.top_corner()}
          Mesh elements: {self.num_cells}
          Cell Type: {self.cell_type()}
      """  

class TissueHandler(Tissue):
    """
    A class used to handle the information needed to define the tissue space.

    ----------
    Class Attributes
    ----------

    ----------
    Instance Attributes
    ----------
    tissue_dict: Dictionary of Tissue instances
        A dictionary containing Tissue class instances

    tissue_age: int
        An integer recording the number of generations the Tissue has gone through

    ----------
    Class Methods
    ----------      
    load_file(filepath)
        Returns class instance from file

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

    def __init__(self, tissues:Dict[int,Tissue]=None, age:int=None):
        Tissue.reset_count()
        self.tissue_dict = {}
        if tissues != None:
            for key, object in tissues.items():
                self.tissue_dict.update({int(key): Tissue(object["x_values"],object["y_values"],object["z_values"],object["_num_cells"],object["_num_cells"],object["tissue_id"])})

        if age != None:
            self._tisue_age = age
        else:
            self._tisue_age = 0

        Tissue.increment_count(self.count_tissues())

    @staticmethod
    def to_jsons(dict):
        json_string = ''
        for key, object in dict.items():
            json_string += json.dumps({key:object.__dict__}) 
            json_string += ";\;"
        return json_string

    @classmethod
    def load_file(cls, tissue_path:str, age:int):
        with open(tissue_path, "r") as f:
            data = json.load(f)
            tissues = {}
            for partial in data.split(";\;")[:-1]:
                tissues.update(json.loads(partial))
        
            return cls(tissues, age)

    def save_file(self, tissue_path:str):
        with open(tissue_path, "w") as f:
            save_string = self.to_jsons(self.node_dict)
            json.dump(save_string, f)
        

    def add_tissue(self, x_values:List[int], y_values:List[int], z_values:List[int], num_cells:int, cell_type=0, tissue_id:int = None):
        temp_tissue = Tissue(x_values, y_values, z_values, num_cells, cell_type, tissue_id)
        self.tissue_dict.update({temp_tissue.tissue_id: temp_tissue})
        Tissue.increment_count()

        return temp_tissue.tissue_id

    def volume(self, tissue_id:int, verbose=False, units="um3") -> float:
        if tissue_id in self.tissue_dict:
            bottom_corner = self.tissue_dict[tissue_id].bottom_corner()
            top_corner = self.tissue_dict[tissue_id].top_corner()

            volume = (top_corner[0]-bottom_corner[0])*(top_corner[1]-bottom_corner[1])*(top_corner[2]-bottom_corner[2])
        else:
            raise ValueError("The provided tissue_id does not correspond to an existing tissue")
        
        if units == "um3":
            volume *= 1e18
        elif units == "m3":
            volume = volume
        else: 
            raise ValueError("The provided units string is not valid, use 'um3' or 'm3'")

        if verbose:
            print("The Volume of the tissue is: ", volume, units)
        
        return volume

    @property
    def tissue_age(self) -> int:
        return self._tissue_age
        
    @tissue_age.setter
    def tissue_age(self, new_age:int):
        if new_age < 0:
            raise ValueError("The age of the tissue must be >= 0")
        else:
            self._tissue_age = new_age

    def count_tissues(self):
        return int(length_hint(self.tissue_dict))

    def current_tissue(self) -> Tissue:
        return self.tissue_dict[self.count_tissues()-1]


    def __str__(self):
        return f"""
        Tissue Handler Information:
          Number of Tissues: {self.count_tissues()}
          Tissue Handler Age: {self.tissue_age}
      """  

class Tree(Node,Segment,Junction):
    """
    A class used to handle the information needed to define the entire vascular tree.

    ----------
    Class Attributes
    ----------
    None
    ----------
    Instance Attributes
    ----------
    segment_dict : Dictionary of Segment instances
        A dictionary containing Segment class instances

    node_dict : Dictionary of Node instances
        A dictionary containing Node class instances

    junction_dict : Dictionary of Junction instances
        A dictionary containing Junction class instances

    tree_age : int
        An integer recording the number of generations the tree has gone through

    ----------
    Class Methods
    ----------  
    load_file(filepath)
        Returns class instance from file

    ----------
    Instance Methods
    ----------  
    save_file(filepath)
        Saves class instance to file
    
    add_node(spatial_location)
        Adds a new node to the vascular tree

    add_inlet(spatial_location)
        Adds a new inlet node to the vascular tree

    add_outlet(spatial_location)
        Adds a new outlet node to the vascular tree

    add_segment(segment_id, radius, node_1_id, node_2_id)
        Adds a new segment to the vascular tree
    
    add_junction(junction_id, node_id, segment_1_id, segment_2_id, segment_3_id = None)
        Adds a new junction to the vascular tree

    break_segment(segment_id, new_node_location)
        Breaks a segment into two segments by adding a new node in the middle that is associated with two segments and serves as a junction.

    grow_older()
        Increment the tree age

    length(segment_id, verbose = False)
        Returns the distance between node 1 and node 2 in the segment

    volume(segment_id, verbose = False)
        Returns the volume, length, and area of a segment

    count_nodes()
        Returns the length of the node list

    count_segments()
        Returns the length of the segment list

    count_junctions()
        Returns the length of the junction list

    get_tangent_versor(segment_id)
        Returns the tangent versors in the x, y, and z direction for a specific segment

    get_segment_node_locations(segment_id)
        Returns the x,y,z locations of the two nodes associated with a segment

    push_nodes(Tissue)
        Pushes node locations so that they are internal to the bounding box of the tissue

    apply_maximum_segment_length(cell_size)
        Breaks every segment such that no segment has length > cell_size
    """

    def __init__(self, nodes:Dict[int,Node]=None, segments:Dict[int,Segment]=None, junctions:Dict[int,Junction]=None, age:int=None):
        Node.reset_count()
        Segment.reset_count()
        Junction.reset_count()

        self.node_dict = {}
        if nodes != None:
            for key, object in nodes.items():
                self.node_dict.update({int(key): Node(object["node_id"],object["spatial_location"],object["_node_type"],object["junction_id"])})
        
        self.segment_dict = {}
        if segments != None:
            for key, object in segments.items():
                self.segment_dict.update({int(key): Segment(object["segment_id"],object["_radius"],object["node_1_id"],object["node_2_id"])})
        
        self.junction_dict = {}
        if junctions != None:
            for key, object in junctions.items():
                self.junction_dict.update({int(key): Junction(object["junction_id"],object["node_id"],object["segment_1_id"],object["segment_2_id"],object["segment_3_id"])})
        
        if age != None:
            self._tree_age = age
        else:
            self._tree_age = 0

        Node.increment_count(self.count_nodes())
        Segment.increment_count(self.count_segments())
        Junction.increment_count(self.count_junctions())

    @staticmethod
    def to_jsons(dict:Dict):
        json_string = ''
        for key, object in dict.items():
            json_string += json.dumps({key:object.__dict__}) 
            json_string += ";\;"
        return json_string

    # @classmethod
    # def load_file(cls, node_path, segment_path, junction_path, age):
    #     with open(node_path, "r") as f:
    #         data = json.load(f)
    #         nodes = {}
    #         for partial in data.split(";\;")[:-1]:
    #             nodes.update(json.loads(partial))
        
    #     with open(segment_path, "r") as f:
    #         data = json.load(f)
    #         segments = {}
    #         for partial in data.split(";\;")[:-1]:
    #             segments.update(json.loads(partial))
        
    #     with open(junction_path, "r") as f:
    #         data = json.load(f)
    #         junctions = {}
    #         for partial in data.split(";\;")[:-1]:
    #             junctions.update(json.loads(partial))
        
    #         return cls(nodes, segments, junctions, age)
    
    @classmethod
    def load_from_config(cls, config:Config):
        node_path = config.return_filepath("node")
        segment_path = config.return_filepath("segment")
        junction_path = config.return_filepath("junction")
        age = config.age_to_load
        
        with open(node_path, "r") as f:
            data = json.load(f)
            nodes = {}
            for partial in data.split(";\;")[:-1]:
                nodes.update(json.loads(partial))
        
        with open(segment_path, "r") as f:
            data = json.load(f)
            segments = {}
            for partial in data.split(";\;")[:-1]:
                segments.update(json.loads(partial))
        
        with open(junction_path, "r") as f:
            data = json.load(f)
            junctions = {}
            for partial in data.split(";\;")[:-1]:
                junctions.update(json.loads(partial))
        
        class_object = cls(nodes, segments, junctions, age)
        class_object.logger = config.logger

        return class_object
    # def save_file(self, node_path, segment_path, junction_path):
    #     with open(node_path, "w") as f:
    #         save_string = self.to_jsons(self.node_dict)
    #         json.dump(save_string, f)
    #     with open(segment_path, "w") as f:
    #         save_string = self.to_jsons(self.segment_dict)
    #         json.dump(save_string, f)
    #     with open(junction_path, "w") as f:
    #         save_string = self.to_jsons(self.junction_dict)
    #         json.dump(save_string, f)

    def save_from_config(self, config:Config):
        node_path = config.return_filepath("node")
        segment_path = config.return_filepath("segment")
        junction_path = config.return_filepath("junction")

        with open(node_path, "w") as f:
            save_string = self.to_jsons(self.node_dict)
            json.dump(save_string, f)
        with open(segment_path, "w") as f:
            save_string = self.to_jsons(self.segment_dict)
            json.dump(save_string, f)
        with open(junction_path, "w") as f:
            save_string = self.to_jsons(self.junction_dict)
            json.dump(save_string, f)
        

    def add_node(self, spatial_location:List[float], node_id:int = None):
        for other_node_id, node in self.node_dict.items():
            if all(np.isclose(node.location(),spatial_location,atol=1e-10)):
                return other_node_id
        temp_node = Node(node_id, spatial_location, 2, None)
        self.node_dict.update({temp_node.node_id: temp_node})
        Node.increment_count()

        
        return temp_node.node_id
        
    
    def add_inlet(self, spatial_location:List[float], node_id:int = None):
        for other_node_id, node in self.node_dict.items():
            if all(np.isclose(node.location(),spatial_location,atol=1e-10)):
                if node._node_type != 0:
                    Node.increment_inlet()
                    node._node_type = 0
                return other_node_id
        temp_node = Node(node_id, spatial_location, 0, None)
        self.node_dict.update({temp_node.node_id: temp_node})
        Node.increment_count()
        Node.increment_inlet()

        return temp_node.node_id

    def add_outlet(self, spatial_location:List[float], node_id:int = None):
        for other_node_id, node in self.node_dict.items():
            if all(np.isclose(node.location(),spatial_location,atol=1e-10)):
                if node._node_type != 1:
                    Node.increment_outlet()
                    node._node_type = 1
                return other_node_id
        temp_node = Node(node_id, spatial_location, 1, None)
        self.node_dict.update({temp_node.node_id: temp_node})
        Node.increment_count()
        Node.increment_outlet()

        return temp_node.node_id

    def add_segment(self, node_1_id:int, node_2_id:int, segment_id:int = None, radius:float = None):
        # NEED TO CHECK IF THE NODES THAT ARE BEING ADDED EXIST
        if not (node_1_id in self.node_dict and node_2_id in self.node_dict):
            raise ValueError("Neither provided node id corresponded to an existing node")
        if not node_1_id in self.node_dict:
            raise ValueError("The provided node_1_id does not correspond to an existing node")
        if not node_2_id in self.node_dict:
            raise ValueError("The provided node_2_id does not correspond to an existing node")


        new = True
        # NEED TO CHECK IF THE NODES ALREADY HAVE A CONNECTING SEGMENT
        node_1_segments, _ = self.check_node_segment_ids(node_1_id)
        node_2_segments, _ = self.check_node_segment_ids(node_2_id)

        if len(node_1_segments) > 0:
            for seg_id in node_1_segments:
                if seg_id in node_2_segments:
                    new = False
                    segment_id = seg_id
                    break

        if new:
            temp_segment = Segment(segment_id, radius, node_1_id, node_2_id)
            self.segment_dict.update({temp_segment.segment_id: temp_segment})
            Segment.increment_count()
            segment_id = temp_segment.segment_id

        return segment_id
    
    def remove_segment(self, segment_id:int):
        # NEED TO CHECK THAT THE SEGMENT BEING REMOVED EXISTS
        if not segment_id in self.segment_dict:
            raise ValueError(f"Attempted to remove nonexistant segment id: {segment_id}")
        


    def add_junction(self, node_id:int, segment_1_id:int, segment_2_id:int, segment_3_id:int = None, junction_id:int = None):
        # NEED TO CHECK IF THE NODES AND SEGMENTS THAT ARE BEING ADDED EXIST
        if not node_id in self.node_dict:
            raise ValueError("The provided node_id does not correspond to an existing node")

        segment_1_real = False
        segment_2_real = False
        segment_3_real = False

        if segment_1_id in self.segment_dict:
            segment_1_real = True
        if segment_2_id in self.segment_dict:
            segment_2_real = True
        if segment_3_id in self.segment_dict:
            segment_3_real = True

        if segment_3_id != None and segment_1_real == False and segment_2_real == False and segment_3_real == False:
            raise ValueError("None of the provided segment_id's correspond to existing segments")
        if segment_1_real == False and segment_2_real == False:
            raise ValueError("The provided segment_1_id and the segment_2_id do not correspond to existing segments")
        if segment_3_id != None and segment_1_real == False and segment_3_real == False:
            raise ValueError("The provided segment_1_id and the segment_3_id do not correspond to existing segments")
        if segment_3_id != None and segment_3_real == False and segment_3_real == False:
            raise ValueError("The provided segment_2_id and the segment_3_id do not correspond to existing segments")
        if segment_1_real == False:
            raise ValueError("The provided segment_1_id does not correspond to an existing segment")
        if segment_2_real == False:
            raise ValueError("The provided segment_2_id does not correspond to an existing segment")
        if segment_3_id != None and segment_3_real == False:
            raise ValueError("The provided segment_3_id does not correspond to an existing segment")

        temp_junction = Junction(junction_id, node_id, segment_1_id, segment_2_id, segment_3_id)
        self.junction_dict.update({temp_junction.junction_id: temp_junction})
        Junction.increment_count()

        # ADD JUNCTION INFORMATION TO THE NODE
        self.node_dict[node_id].junction_id = temp_junction.junction_id

        return temp_junction.junction_id

    @property
    def tree_age(self):
        return self._tree_age
        
    @tree_age.setter
    def tree_age(self, new_age:int):
        if new_age < 0:
            raise ValueError("The age of the tree must be >= 0")
        else:
            self._tree_age = new_age

    def grow_older(self, amount = 1, verbose=False):
        self.tree_age += amount
        if verbose:
            print("The tree has grown to be", self.tree_age, "generations old")

    def length(self, segment_id:int, verbose=False) -> float:
        
        if segment_id in self.segment_dict:
            node_1_id = self.segment_dict[segment_id].node_1_id
            node_2_id = self.segment_dict[segment_id].node_2_id
        else:
            raise ValueError("The provided segment_id does not correspond to an existing segment")
        
        if verbose:
            print("Segment ", segment_id, " is assoicated with node ", node_1_id, " and node ", node_2_id)

        if node_1_id in self.node_dict:
                node_1_pos = self.node_dict[node_1_id].spatial_location
        else:
            raise ValueError("Node id 1 associated with the segment does not correspond to an existing node")
        if node_2_id in self.node_dict:
                node_2_pos = self.node_dict[node_2_id].spatial_location
        else:
            raise ValueError("Node id 2 associated with the segment does not correspond to an existing node")
        
        length = np.linalg.norm(np.array(node_1_pos)-np.array(node_2_pos))

        if verbose:
            print(f"The length of segment {segment_id} is: {length}")
            print(f"Position 1: {node_1_pos}")
            print(f"Position 2: {node_2_pos}")
        
        return length


    def area(self, segment_id:int, verbose=False) -> float:
        if segment_id in self.segment_dict:
            area = self.segment_dict[segment_id].area()
        else:
            raise ValueError("The provided segment_id does not correspond to an existing segment")
        
        if verbose:
            print("The Area of the segment is: ", area)

        return area

    def volume(self, segment_id:int, verbose=False) -> Tuple[float,float,float]:
        if segment_id in self.segment_dict:
            area = self.segment_dict[segment_id].area()
        else:
            raise ValueError("The provided segment_id does not correspond to an existing segment")
        
        length = self.length(segment_id, verbose)
        volume = length * area

        if verbose:
            print("The Volume of the segment is: ", volume)
        
        return volume, length, area

    def get_network_surface(self, verbose=False) -> float:
        total_surface = 0
        for seg_id in self.segment_dict.keys():
            local_circumference = self.segment_dict[seg_id].circumference()
            local_length = self.length(seg_id)
            total_surface += local_length * local_circumference

        if verbose:
            print(f"The total surface area of the network is: {total_surface}")

        return total_surface

    def break_segment(self, segment_id:int, new_node_location:List[float]) -> Tuple[int,List]:
        if segment_id in self.segment_dict:
            node_1_id = self.segment_dict[segment_id].node_1_id
            node_2_id = self.segment_dict[segment_id].node_2_id

            node_1_loc = self.node_dict[node_1_id].location()
            node_2_loc = self.node_dict[node_2_id].location()

            if np.allclose(new_node_location, node_1_loc, 1e-9):
                if self.get_junction_on_node(node_1_id) is False:
                    seg_ids = self.check_node_segment_ids(node_1_id)
                    self.add_junction(node_1_id, seg_ids[0][0], seg_ids[0][1])
                return node_1_id, [segment_id]
            if np.allclose(new_node_location, node_2_loc, 1e-9):
                if self.get_junction_on_node(node_2_id) is False:
                    seg_ids = self.check_node_segment_ids(node_2_id)
                    print(f"node id: {node_2_id}")
                    print(f"seg ids: {seg_ids}")
                    self.add_junction(node_2_id, seg_ids[0][0], seg_ids[0][1])
                return node_2_id, [segment_id]
        else:
            raise ValueError("Segment ID is not valid")

        new_node_id = self.add_node(new_node_location)
        self.segment_dict[segment_id].node_2_id = new_node_id

        self.add_segment(new_node_id,node_2_id, radius=self.segment_dict[segment_id].radius)
        new_segment_id = next(reversed(self.segment_dict.keys()))

        self.add_junction(new_node_id, int(segment_id), new_segment_id)

        if self.node_dict[node_2_id].node_type == 2:
            if self.junction_dict[self.node_dict[node_2_id].junction_id].segment_1_id == segment_id:
                self.junction_dict[self.node_dict[node_2_id].junction_id].segment_1_id = new_segment_id
            if self.junction_dict[self.node_dict[node_2_id].junction_id].segment_2_id == segment_id:
                self.junction_dict[self.node_dict[node_2_id].junction_id].segment_2_id = new_segment_id
            if self.junction_dict[self.node_dict[node_2_id].junction_id].segment_3_id == segment_id:
                self.junction_dict[self.node_dict[node_2_id].junction_id].segment_3_id = new_segment_id

        return new_node_id, [segment_id,new_segment_id]

    def subdivide_segment(self, segment_id:int, new_num_segments:int):

        if segment_id in self.segment_dict:
            node_first_id = self.segment_dict[segment_id].node_1_id
            node_last_id = self.segment_dict[segment_id].node_2_id
        else:
            raise ValueError("Segment ID is not valid")
        
        node_first_pos = self.node_dict[node_first_id].location()
        node_last_pos = self.node_dict[node_last_id].location()

        pos_list = np.linspace(node_first_pos,node_last_pos, new_num_segments+2)
        
        node_id_list = [node_first_id]
        segment_id_list = [segment_id]
        radius = self.segment_dict[segment_id].radius


        for position in range(1,len(pos_list)-1):
            self.add_node(pos_list[position])
            node_id_list.append(next(reversed(self.node_dict.keys())))
            if position == 1:
                self.segment_dict[segment_id].node_2_id = node_id_list[-1]
            else:
                self.add_segment(node_id_list[-2],node_id_list[-1],radius=radius)
                segment_id_list.append(next(reversed(self.segment_dict.keys())))

                self.add_junction(node_id_list[-2],segment_id_list[-2],segment_id_list[-1])
                
        node_id_list.append(node_last_id)
        self.add_segment(node_id_list[-2],node_id_list[-1],radius=radius)
        segment_id_list.append(next(reversed(self.segment_dict.keys())))

        self.add_junction(node_id_list[-2],segment_id_list[-2],segment_id_list[-1])

        if self.node_dict[node_last_id].node_type == 2:
            if self.junction_dict[self.node_dict[node_last_id].junction_id].segment_1_id == segment_id:
                self.junction_dict[self.node_dict[node_last_id].junction_id].segment_1_id = segment_id_list[-1]
            if self.junction_dict[self.node_dict[node_last_id].junction_id].segment_2_id == segment_id:
                self.junction_dict[self.node_dict[node_last_id].junction_id].segment_2_id = segment_id_list[-1]
            if self.junction_dict[self.node_dict[node_last_id].junction_id].segment_3_id == segment_id:
                self.junction_dict[self.node_dict[node_last_id].junction_id].segment_3_id = segment_id_list[-1]

    def get_fractional_segment_position(self, segment_id:int, fraction:float) -> List[float]:
        if not (fraction >= 0 and fraction <= 1):
            raise ValueError(f"Attempted to access fraction {fraction}, fraction must be in the range [0,1]")
        node_first_id = self.segment_dict[segment_id].node_1_id
        node_last_id = self.segment_dict[segment_id].node_2_id

        node_first_pos = self.node_dict[node_first_id].location()
        node_last_pos = self.node_dict[node_last_id].location()

        fractional_pos = (1-fraction)*node_first_pos + fraction*node_last_pos
        return fractional_pos

    def check_node_in_junction(self,node_id:int) -> bool:
        for keys in self.junction_dict.keys():
            if self.junction_dict[keys].node_id == node_id:
                return self.junction_dict[keys].is_bifurcation()
        return False

    def get_junction_on_node(self,node_id:int) -> bool:
        for keys in self.junction_dict.keys():
            if self.junction_dict[keys].node_id == node_id:
                return self.junction_dict[keys].junction_id
        return False

    def check_node_internal(self,node_id:int) -> bool:
        return self.node_dict[node_id].node_type() == "Internal"

    def get_node_ids_inlet(self) -> List:
        inlet_list = []
        for id, node in self.node_dict.items():
            if node.node_type() == "Inlet":
                inlet_list.append(id)
        return inlet_list

    def get_node_ids_outlet(self) -> List:
        outlet_list = []
        for id, node in self.node_dict.items():
            if node.node_type() == "Outlet":
                outlet_list.append(id)
        return outlet_list

    def get_node_ids_internal(self) -> List:
        internal_list = []
        for id, node in self.node_dict.items():
            if node.node_type() == "Internal":
                internal_list.append(id)
        return internal_list

    def get_node_ids_by_type(self) -> Tuple[List,List,List]:
        inlets = self.get_node_ids_inlet()
        outlets = self.get_node_ids_outlet()
        internals = self.get_node_ids_internal()
        return inlets,outlets,internals

    def check_node_segment_ids(self,node_id:int) -> Tuple[List,List]:
        segment_ids = []
        node_side = []
        for keys in self.segment_dict.keys():
            if self.segment_dict[keys].node_1_id == node_id:
                segment_ids.append(keys)
                node_side.append(1)
            if self.segment_dict[keys].node_2_id == node_id:
                segment_ids.append(keys)
                node_side.append(2)
        return segment_ids, node_side

    def count_segments_connected_to_node(self, node_id:int) -> int:
        count = 0
        for keys in self.segment_dict.keys():
            if self.segment_dict[keys].node_1_id == node_id:
                count += 1
            if self.segment_dict[keys].node_2_id == node_id:
                count += 1
        return count

    def count_nodes(self) -> int:
        return int(length_hint(self.node_dict))
    
    def count_segments(self) -> int:
        return int(length_hint(self.segment_dict))
    
    def count_junctions(self) -> int:
        return int(length_hint(self.junction_dict))

    def specify_radius(self, segment_id:int, radius:float):
        self.segment_dict[segment_id].radius = radius

    def populate_junctions(self):
        for keys in self.node_dict.keys():
            node_id = self.node_dict[keys].node_id
            found = False
            if self.check_node_internal(node_id):
                for keys in self.junction_dict.keys():
                    if self.junction_dict[keys].node_id == node_id:
                        found = True
                        break
                if found:
                    segments_on_node,_ = self.check_node_segment_ids(node_id)
                    if len(segments_on_node) > self.junction_dict[keys].segments_in_junction():
                        self.junction_dict[keys].segment_1_id = segments_on_node[0]
                        self.junction_dict[keys].segment_2_id = segments_on_node[1]
                        self.junction_dict[keys].segment_3_id = segments_on_node[2]
                else:
                    segments_on_node,_ = self.check_node_segment_ids(node_id)
                    if len(segments_on_node) == 2:
                        self.add_junction(node_id,segments_on_node[0],segments_on_node[1])
                    elif len(segments_on_node) == 3:
                        self.add_junction(node_id,segments_on_node[0],segments_on_node[1],segments_on_node[2])
                    else:
                        raise ValueError("Unusual number of segments conencting to internal node found")


    def __str__(self):
        return f"""
        Tree Information:
          Number of Nodes: {self.count_nodes()}
          Number of Segments: {self.count_segments()}
          Number of Junctions: {self.count_junctions()}
          Tree Age: {self.tree_age}
        """ 

    def visualize_geometry(self):
        point_list = []
        node_ids = []  # List to store node IDs
        for keys in self.node_dict.keys():
            point = self.node_dict[keys].spatial_location
            point_list.append(point)
            node_ids.append(keys)  # Append node ID to the list

        line_connectivity = []
        for keys in self.segment_dict.keys():
            line_connectivity.extend([2, self.segment_dict[keys].node_1_id, self.segment_dict[keys].node_2_id])

        number_of_lines = self.count_segments()

        mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)

        # Add point data for node IDs
        mesh.point_data["Node IDs"] = node_ids

        # Plot the mesh with annotations
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, line_width=5, scalars="Node IDs", render_points_as_spheres=True)
        
        # Show the plot
        plotter.show()

        

    def get_tangent_versor(self, segment_id:int) -> Tuple[float,float,float]:
        node_1_pos, node_2_pos = self.get_segment_node_locations(segment_id)

        lx = node_2_pos[0]-node_1_pos[0]
        ly = node_2_pos[1]-node_1_pos[1]
        lz = node_2_pos[2]-node_1_pos[2]

        l_norm = np.sqrt(lx*lx+ly*ly+lz*lz)

        x = lx / l_norm
        y = ly / l_norm
        z = lz / l_norm

        return x,y,z

    def get_segment_node_locations(self, segment_id:int) -> Tuple[List,List]:
        if not segment_id in self.segment_dict:
            raise ValueError(f"Segment ID {segment_id} is not valid")

        node_1_id = self.segment_dict[segment_id].node_1_id
        node_2_id = self.segment_dict[segment_id].node_2_id

        node_1_pos = self.node_dict[node_1_id].location()
        node_2_pos = self.node_dict[node_2_id].location()

        return node_1_pos, node_2_pos

    def get_midpoint(self, segment_id:int) -> List:
        pos1, pos2 = self.get_segment_node_locations(segment_id)
        mid_pos = [(x + y) / 2 for x, y in zip(pos1, pos2)]

        return mid_pos

    def push_nodes(self, tissue:Tissue):
        x0,y0,z0 = tissue.bottom_corner()
        x1,y1,z1 = tissue.top_corner()
        for keys in self.node_dict.keys():
            x,y,z = self.node_dict[keys].location()
            if x <= x0:
                self.node_dict[keys].spatial_location[0] = x0 + 1e-7
            elif x >= x1:
                self.node_dict[keys].spatial_location[0] = x1 - 1e-7

            if y <= y0:
                self.node_dict[keys].spatial_location[1] = y0 + 1e-7
            elif y >= y1:
                self.node_dict[keys].spatial_location[1] = y1 - 1e-7

            if z <= z0:
                self.node_dict[keys].spatial_location[2] = z0 + 1e-7
            elif z >= z1:
                self.node_dict[keys].spatial_location[2] = z1 - 1e-7

    def apply_maximum_segment_length(self, cell_size:int, verbose=False):
        # Create a copy of the dictionary keys before iterating
        key_list = list(self.segment_dict.keys())

        for keys in key_list:
            current_length = self.length(keys,True)
            subdivisions = int(current_length // cell_size)
            if verbose:
                print(f"Segment {keys}, has length: {current_length}")
                print(f"this results in {subdivisions} subdivisions given cell size: {cell_size}")
            if subdivisions > 0:
                self.subdivide_segment(keys,subdivisions)
                # node_1_pos, node_2_pos = self.get_segment_node_locations(keys)
                # positions = np.linspace(node_1_pos,node_2_pos,2+subdivisions)
                # positions = positions[1:-1]
                # for pos in positions[::-1]:
                #     self.break_segment(keys,pos)

    @staticmethod
    def _distance_point_to_line(query_point: List[float], line_start: List[float], line_end: List[float]) -> Tuple[float, np.ndarray]:
        # Convert input lists to NumPy arrays for vectorized operations
        query_point = np.array(query_point)
        line_start = np.array(line_start)
        line_end = np.array(line_end)
        
        # Calculate the vector along the line segment
        line_vec = line_end - line_start

        # Calculate the vector from line_start to the query_point
        point_vec = query_point - line_start

        # Calculate the length of the line segment
        line_len = np.linalg.norm(line_vec)

        # Calculate the unit vector along the line
        line_unitvec = line_vec / line_len

        # Calculate the projection of point_vec onto the line
        proj = np.dot(point_vec, line_unitvec)
        
        if proj <= 0:
            # Closest point is at the start of the line segment
            closest_point = line_start
            distance = np.linalg.norm(query_point - line_start)
        elif proj >= line_len:
            # Closest point is at the end of the line segment
            closest_point = line_end
            distance = np.linalg.norm(query_point - line_end)
        else:
            # Closest point is somewhere on the line segment
            closest_point = line_start + proj * line_unitvec
            distance = np.linalg.norm(query_point - closest_point)

        return distance, closest_point

    def in_search_radius(self, l1:float, l2:float, query_point:List[float], segment_id:int) -> Tuple[Union[None,List[float]],float]:
        p1, p2 = self.get_segment_node_locations(segment_id)
        closest_distance, closest_point = self._distance_point_to_line(query_point, p1, p2)

        # Check if the closest distance is greater than l (outside the delineated space)
        if closest_distance > l1+l2:
            return None, 0
        else:
            return closest_point, closest_distance
            
    def attach_sprout(self, sprout:"Sprout",use_base_raidus=True) -> int:
        # get information associated with the base of the sprout
        node_1_id = sprout.base_node_id
        base_segments = []
        seg_ids = []
        for seg_id in self.segment_dict.keys():
            seg_node_1_id = self.segment_dict[seg_id].node_1_id
            seg_node_2_id = self.segment_dict[seg_id].node_2_id
            if node_1_id == seg_node_1_id or node_1_id == seg_node_2_id:
                base_segments.append(seg_id)

        # turn the sprout into segments
        first = True
        for keys in sprout.shadow_node_dict.keys():
            if keys != 0:
                node_2_id = self.add_node(sprout.shadow_node_dict[keys])
                if use_base_raidus:
                    R1 = self.segment_dict[base_segments[0]].radius
                    R2 = self.segment_dict[base_segments[1]].radius
                    seg_id = self.add_segment(node_1_id,node_2_id,radius=(R1+R2)/2)
                else:
                    seg_id = self.add_segment(node_1_id,node_2_id)
                # add the junction associated with the base of the sprout
                if first:
                    junction_id = self.get_junction_on_node(node_1_id)
                    self.junction_dict[junction_id].segment_3_id = seg_id
                    first = False
                node_1_id = node_2_id
                seg_ids.append(seg_id)

        # return the id of the node associated with the tip of the sprout for anastomosis purposes.
        if first:
            return node_1_id, seg_ids
        else:
            tip_node_id = node_2_id
            return tip_node_id, seg_ids

    def set_and_propagate_inhibition(self,inhibited_nodes:np.ndarray,inhibition_distance:float=120e-6) -> dict:
        # This function is to approximate the effect of delta-notch inhibition signalling 
        inhibitor_signal_dict = {}
        for keys in self.node_dict.keys():
            inhibitor_signal_dict.update({keys:-1})

        to_propagate_from = []
        
        for i in range(len(inhibited_nodes[:,0])):
            seg_id = inhibited_nodes[i,4]
            inhibition_point_xyz = inhibited_nodes[i,:3]
            node_1_pos, node_2_pos = self.get_segment_node_locations(seg_id)

            node_1_id = self.segment_dict[seg_id].node_1_id
            node_2_id = self.segment_dict[seg_id].node_2_id

            node_1_id = self.segment_dict[seg_id].node_1_id
            node_2_id = self.segment_dict[seg_id].node_2_id

            distance = np.linalg.norm(node_1_pos - inhibition_point_xyz)
            inhibitor_signal_dict[node_1_id] = max(inhibitor_signal_dict[node_1_id], inhibition_distance - distance)

            distance = np.linalg.norm(node_2_pos - inhibition_point_xyz)
            inhibitor_signal_dict[node_2_id] = max(inhibitor_signal_dict[node_2_id], inhibition_distance - distance)

            to_propagate_from.extend([node_1_id, node_2_id])

        for node_ids in to_propagate_from:
            self._propagate_inhibition(node_ids, inhibitor_signal_dict)

        self.inhibited_nodes = inhibited_nodes
        self.num_inhibition_points = i+1
        self.inhibitor_signal_dict = inhibitor_signal_dict

        return inhibitor_signal_dict

    def _propagate_inhibition(self, node_id:int, inhibitor_signal_dict:dict):
        node_signal = inhibitor_signal_dict[node_id]
        segment_ids, node_side = self.check_node_segment_ids(node_id)
        for i, seg_id in enumerate(segment_ids):
            segment_length = self.length(seg_id)
            other_node_side = 3-node_side[i]
            if other_node_side == 1:
                other_node_id = self.segment_dict[seg_id].node_1_id
            elif other_node_side == 2:
                other_node_id = self.segment_dict[seg_id].node_2_id

            other_node_signal = node_signal - segment_length
            if other_node_signal > inhibitor_signal_dict[other_node_id]:
                inhibitor_signal_dict.update({other_node_id:other_node_signal})
                if other_node_signal > 0:
                    self._propagate_inhibition(other_node_id,inhibitor_signal_dict)

    def measure_inhibition_signal(self,sorted_array:list,passed_array:list=None,inhibitor_signal_dict:dict=None,inhibition_range:float=8e-5) -> np.ndarray:
        if passed_array is None:
            passed_array = self.inhibited_nodes
        if inhibitor_signal_dict is None:
            inhibitor_signal_dict = self.inhibitor_signal_dict
        
        row = 0
        signal = []
        
        while row < sorted_array.shape[0]:
            same_seg_signal = -1
            seg_id = sorted_array[row,4]
            P = sorted_array[row,:3]
            P1, P2 = self.get_segment_node_locations(seg_id)

            indices = [index for index, value in enumerate(passed_array[:,4]) if value == seg_id]
            for index in indices:
                P3 = passed_array [index,:3]
                same_seg_dist = np.linalg.norm(np.array(P)-np.array(P3))
                same_seg_signal = max(same_seg_signal,inhibition_range-same_seg_dist)
                

            node_1_id = self.segment_dict[seg_id].node_1_id
            node_2_id = self.segment_dict[seg_id].node_2_id

            # Calculate alpha
            alpha = np.linalg.norm(np.array(P) - np.array(P1)) / np.linalg.norm(np.array(P2) - np.array(P1))
            
            # Ensure alpha is between 0 and 1
            alpha = max(0.0, min(1.0, alpha))

            local_signal = (1-alpha)*inhibitor_signal_dict[node_1_id] + alpha*inhibitor_signal_dict[node_2_id]
            final_signal = max(same_seg_signal,local_signal)
            if final_signal >= 0:
                signal.append(1)
            else:
                signal.append(0)
            row += 1


        return np.array(signal)


class Sprout():
    """
    A class used to handle the information needed to define a sprout in the process of growing.

    ----------
    Class Attributes
    ----------
    __SPROUT_COUNT : int
        An integer stating the total number of sprouts in the system

    ----------
    Instance Attributes
    ----------
    sprout_id : int
        A unique id number representing the sprout

    shadow_node_dict : dict
        A dictionary of the form {shadow_node_id:[x,y,z]}

    starting_node : int
        An int specifying at which node the sprout begins

    tip_node : int
        An int specifying at which node the sprout currently ends

    base_segment_vector : xyz vector
        A vector in 3D space of the segment the sprout is growing from

    ----------
    Class Methods
    ----------  
    increment_count(amount=0)
        Adds or subtracts from the __SPROUT_COUNT Attribute

    reset_count()
        Resets the __SEGMENT_COUNT Attribute

    ----------
    Instance Methods
    ----------  
    add_step(x,y,z)
        Adds a new node to the system

    in_search_radius(sprout_signal_dist,search_dist,query_xyz)
        Function that checks if the sprout is within the radius of a searching tip node, 
        returns either: -1 for False or the id of the closest shadow node for True.

    sever_sprout(shadow_node_id)
        Severs the sprout removing nodes after the supplied shadow node id

    """

    __SPROUT_COUNT = 0

    def __init__(self, sprout_id:int, xyz:List[float], segment_id:int, tree:Tree, base_node_id:int, oxygen_tension:float):
        if sprout_id == None:
            self.sprout_id = self.__SPROUT_COUNT
            self.increment_count()
        else:
            self.sprout_id = sprout_id

        self.shadow_node_dict = {}
        self.shadow_node_dict.update({0:xyz})
        self.base_node_id = base_node_id
        self.starting_node = 0
        self.tip_node = 0
        self.oxygen_tension_score = oxygen_tension

        self.base_segment_vector = tree.get_tangent_versor(segment_id)
        self.macrophage_connection = None
        self.num_macrophages = 0

    @classmethod
    def increment_count(cls, amount=1):
        cls.__SPROUT_COUNT += amount

    @classmethod
    def reset_count(cls):
        cls.__SPROUT_COUNT = 0

    def add_step(self,xyz:List[float]):
        self.shadow_node_dict.update({self.tip_node+1:xyz})
        self.tip_node += 1

    def calculate_angle(self,vector:List[float]) -> Tuple[float, List[float], bool]:
        if self.tip_node == 0:
            vector2 = self.base_segment_vector
            base_case = True
        else:
            vector2 = self.shadow_node_dict[self.tip_node] - self.shadow_node_dict[self.tip_node-1]
            base_case = False
        
        # Calculate the cross product to find the normal vector of the plane
        normal_vector = np.cross(vector, vector2)
        
        # Normalize the normal vector to get a unit vector
        normal_unit = normal_vector / np.linalg.norm(normal_vector)
        
        # Calculate the dot product of the unit normal vector and v1
        dot_product = np.dot(vector, normal_unit)
        
        # Take the absolute value of the dot product to ensure the angle is acute
        dot_product = abs(dot_product)
        
        # Calculate the angle in radians using arccosine
        angle_rad = np.arccos(dot_product)
        
        # Convert the angle to degrees
        angle_deg = np.degrees(angle_rad)
        
        return angle_deg, vector2, base_case

    @staticmethod
    def _distance_point_to_line(point:List[float], line_start:List[float], line_end:List[float]) -> float:
        line_vec = line_end - line_start
        point_vec = point - line_start
        line_len = np.linalg.norm(line_vec)

        # Check if line_len is zero (i.e., line_start and line_end are the same point)
        if line_len == 0:
            return np.linalg.norm(point - line_start)

        line_unitvec = line_vec / line_len
        proj = np.dot(point_vec, line_unitvec)
        
        if proj <= 0:
            return np.linalg.norm(point - line_start)
        if proj >= line_len:
            return np.linalg.norm(point - line_end)

        closest_point = line_start + proj * line_unitvec
        return np.linalg.norm(point - closest_point)

    def in_search_radius(self, filopodia_length:float, macrophage_size:float, query_point:List[float]) -> Tuple[Union[None,List[float]],float]:
        num_points = len(self.shadow_node_dict.keys())

        closest_distance = float('inf')
        closest_point = None

        # Check points not including the base
        for i in range(num_points)[1:]:
            p1 = self.shadow_node_dict[i]
            p2 = self.shadow_node_dict[min((i + 1),num_points-1)]
            
            distance_to_line = self._distance_point_to_line(query_point, p1, p2)
            # If point is the tip adjust for filopodia length
            if i == self.tip_node:
                distance_to_line -= filopodia_length

            if distance_to_line < closest_distance:
                closest_distance = distance_to_line
                closest_point = i

        # Check if the closest distance is greater than l (outside the delineated space)
        if closest_distance > filopodia_length+macrophage_size:
            return None, 0
        else:
            return closest_point, closest_distance

    def sever_sprout(self, cutoff:int) -> Dict[int,List[float]]:
        # Extract values that are cut from the dictionary
        removed_values = [value for key, value in self.shadow_node_dict.items() if key > cutoff]
        # Use dictionary comprehension to filter out entries with keys greater than cutoff
        self.shadow_node_dict = {key: value for key, value in self.shadow_node_dict.items() if key <= cutoff}
        self.tip_node = cutoff

        return removed_values

    def get_tip_loc(self) -> List[float]:
        return self.shadow_node_dict[self.tip_node]

    def get_base_loc(self) -> List[float]:
        return self.shadow_node_dict[0]

    def add_macrophage_connection(self, target_type:str, target_id:int, target_pos:Union[int,float]):
        if self.check_has_macrophage():
            raise ValueError(f"Sprout {self.sprout_id} already has a macrophage connection defined as: {self.macrophage_connection}")
        self.macrophage_connection = {}
        self.macrophage_connection.update({"type":target_type})
        self.macrophage_connection.update({"id":target_id})
        self.macrophage_connection.update({"position":target_pos})
        self.num_macrophages +=1
        return

    def remove_macrophage_connection(self):
        self.macrophage_connection = None
        self.num_macrophages = 0
        return

    def check_has_macrophage(self):
        if self.num_macrophages == 0:
            return False
        else:
            return True

    def get_sprout_age(self):
        return len(self.shadow_node_dict.keys())

    def calculate_bending(self):
        # Check if sprout is long enough to make a second derviative
        if self.get_sprout_age() < 3:
            return 0
        
        second_derivatives = []
        for i in range(1,self.get_sprout_age()-1):
            p1 = self.shadow_node_dict[i-1]
            p2 = self.shadow_node_dict[i]
            p3 = self.shadow_node_dict[i+1]
            p1_p2_grad = (p2-p1)/np.linalg.norm(p2-p1)
            p2_p3_grad = (p3-p2)/np.linalg.norm(p3-p2)
            second_derivative = (p2_p3_grad - p1_p2_grad) / (np.linalg.norm(p3-p1)/2)
            second_derivatives.append(np.linalg.norm(second_derivative))

        # Integrate the norm of second derivatives over the length of the line
        line_length = 0
        for i in range(0, self.get_sprout_age()-1):
            line_length += np.linalg.norm(self.shadow_node_dict[i + 1] - self.shadow_node_dict[i])

        bending = simpson(second_derivatives, dx=line_length / len(second_derivatives))

        return bending

    def __str__(self):
        return f"""
        Sprout Information:
          Sprout ID: {self.sprout_id}
          Phantom Nodes: {self.shadow_node_dict}
          Base Node ID: {self.base_node_id}
          Tip ID: {self.tip_node}
      """  


class GraphRepresentation():
    """
    A class used to handle the formation of directed graphs to navigate the vascular tree.

    ----------
    Class Attributes
    ----------
    ----------
    Instance Attributes
    ----------
    adjacency_list : dict
        A dictionary of the form {node_id:[adjacent_downstream_node1,adjacent_downstream_node2...]}

    incoming_edges_count : dict
        A dictionary of the form {node_id:number of incoming segments}

    edge_list : dict
        A dictionary of the form {node_id_1:{node_id_2:edge_id}}

    ----------
    Class Methods
    ----------  
    ----------
    Instance Methods
    ----------  
    add_directed_edge(u,v,edge_id)
        Adds a directed edge to the graph

    reset_graph()
        Resets the graph

    build_directed(tree, direction)
        Takes information about the geometry of the tree and the directionality to add all of the directed edges to the graph

    build_undirected(tree)
        Takes information about the geometry of the tree to add all of the edges to the graph

    add_undirected_edge(u,v,edge_id)
        Adds an undirected edge to the graph

    _dfs(self, u, parent, time, discovery_time, low, visited, bridges)
        A recursive depth first search algorithm used to determine the location of critical bridges in the graph

    find_critical_connections()
        Finds critical bridges in the graph using _dfs and returns a dictionary of the form {edge_id:bool_is_critical}

    """

    def __init__(self):
        self.reset_graph()

    def add_directed_edge(self, u:int, v:int, edge_id:int):
        """
        Function used to add an undirected edge to the graph using node adjacency and edge information

        :param u: A graph vertex ID associated with the starting point of the edge.
        :param v: A graph vertex ID associated with the ending point of the edge.
        :param edge_id: A graph edge ID associated with the pair of vertex ID's u and v.
        """
        if u not in self.adjacency_list:
            self.adjacency_list[u] = []
            self.incoming_edges_count[u] = 0
            self.edge_list[u] = {}

        if v not in self.adjacency_list:
            self.adjacency_list[v] = []
            self.incoming_edges_count[v] = 0
            self.edge_list[v] = {}

        self.adjacency_list[u].append(v)
        self.incoming_edges_count[v] += 1
        self.edge_list[u][v] = edge_id
        return

    def reset_graph(self):
        """
        Resets the dictionaries containing the graph information.
        """
        self.adjacency_list = {}
        self.incoming_edges_count = {}
        self.edge_list = {}
        return

    def build_directed(self,tree:Tree,direction:np.ndarray):
        """
        Takes a tree object and a numpy array indicating direction associated with the segments of the tree to build a directed graph

        :param tree: A Tree object.
        :param direction: A numpy array indicating flow direction derived from the haemodynamic solution associated with the tree object.
        """
        for seg_id in tree.segment_dict.keys():
            node_1_id = tree.segment_dict[seg_id].node_1_id
            node_2_id = tree.segment_dict[seg_id].node_2_id
            if direction[seg_id] > 0:
                self.add_directed_edge(node_1_id,node_2_id,seg_id)
            elif direction[seg_id] < 0:
                self.add_directed_edge(node_2_id,node_1_id,seg_id)
            else:
                raise ValueError("Undetermined vessel flow direction in directional graph building.")

    def build_undirected(self, tree:Tree):
        """
        Takes a tree object to build an undirected graph

        :param tree: A Tree object.
        """
        self.connectivity_graph = []
        for segment_id in tree.segment_dict.keys():
            node_1_id = tree.segment_dict[segment_id].node_1_id
            node_2_id = tree.segment_dict[segment_id].node_2_id
            self.add_undirected_edge(node_1_id,node_2_id,segment_id) #(u, v, id) where u and v are the vertices and id is the edge ID.
        
        return

    def add_undirected_edge(self, u:int, v:int, edge_id:int):
        """
        Function to add an undirected edge to the graph.

        :param u: A graph vertex ID associated with the starting point of the edge.
        :param v: A graph vertex ID associated with the ending point of the edge.
        :param edge_id: A graph edge ID associated with the pair of vertex ID's u and v.
        """
        if u not in self.adjacency_list:
            self.adjacency_list[u] = []
            self.edge_list[u] = {}

        if v not in self.adjacency_list:
            self.adjacency_list[v] = []
            self.edge_list[v] = {}

        self.adjacency_list[u].append(v)
        self.adjacency_list[v].append(u)
        self.edge_list[u][v] = edge_id
        self.edge_list[v][u] = edge_id

    def _dfs(self, u:int, parent:int, time:int, discovery_time:list, low:list, visited:list, bridges:list) -> int:
        """
        Performs a Depth-First Search (DFS) to find bridges in the graph.

        :param u: The current vertex.
        :param parent: The parent vertex in the DFS tree.
        :param time: The current discovery time.
        :param discovery_time: List storing discovery times of visited vertices.
        :param low: List storing the lowest discovery times reachable from each vertex.
        :param visited: List indicating whether a vertex has been visited.
        :param bridges: List to store the found bridges.
        :return: Updated discovery time.
        """
        visited[u] = True
        discovery_time[u] = low[u] = time
        time += 1

        for v in self.adjacency_list[u]:
            if not visited[v]:
                time = self._dfs(v, u, time, discovery_time, low, visited, bridges)
                low[u] = min(low[u], low[v])
                
                if low[v] > discovery_time[u]:
                    bridges.append((u, v, self.edge_list[u][v]))
            elif v != parent:
                low[u] = min(low[u], discovery_time[v])
        
        return time

    def find_critical_connections(self) -> dict:
        """
        Finds all bridges (critical connections) in the undirected graph.

        :return: A dictionary with edge IDs as keys and boolean values indicating whether the edge is critical.
        """
        n = len(self.adjacency_list)
        discovery_time = [-1] * n
        low = [-1] * n
        visited = [False] * n
        bridges = []

        time = 0
        for i in self.adjacency_list.keys():
            if not visited[i]:
                time = self._dfs(i, -1, time, discovery_time, low, visited, bridges)
        
        edge_id_map = {self.edge_list[u][v]: False for u in self.edge_list for v in self.edge_list[u]}
        
        for edge_id in bridges:
            edge_id_map[edge_id] = True
        
        return edge_id_map

    def __str__(self):
        return f"""
        Graph Information:
          Adjaceny list: {self.adjacency_list}
          Incoming edge count: {self.incoming_edges_count}
          Edge list: {self.edge_list}
      """  



            

        
    

    