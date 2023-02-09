import json
import numpy as np
import pyvista as pv
from operator import length_hint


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
    
    """
    __NODE_COUNT = 0
    __INLET_COUNT = 0
    __OUTLET_COUNT = 0
    __X_LIM = [0, 2]
    __Y_LIM = [0, 2]
    __Z_LIM = [0, 2]


    def __init__(self, node_id, spatial_location, _node_type, junction_id = None):
        if node_id == None:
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
        cls.__NODE_COUNT += amount

    @classmethod
    def reset_count(cls):
        cls.__NODE_COUNT = 0
        cls.__INLET_COUNT = 0
        cls.__OUTLET_COUNT = 0

    @classmethod
    def increment_inlet(cls, amount=1):
        cls.__INLET_COUNT += amount

    @classmethod
    def increment_outlet(cls, amount=1):
        cls.__OUTLET_COUNT += amount

    @classmethod
    def set_limits(cls, xlim, ylim, zlim):
        cls.__X_LIM = xlim
        cls.__Y_LIM = ylim
        cls.__Z_LIM = zlim
    
    def node_type(self):
        if self._node_type == 0:
            return "Inlet"
        elif self._node_type == 1:
            return "Outlet"
        elif self._node_type == 2:
            return "Junction"
        else:
            raise ValueError("The node_type is not correctly set, valid values are: 0, 1, 2")

    def x_coord(self):
        return self.spatial_location[0]

    def y_coord(self):
        return self.spatial_location[1]

    def z_coord(self):
        return self.spatial_location[2]

    def __str__(self):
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

    set_default_radius(default_radius)
        Sets the default radius of a newly created segment

    ----------
    Instance Methods
    ----------  
    set_radius(radius)
        Set the radius of the segment
    
    area()
        Returns the area of the segment based on its radius

    """

    __SEGMENT_COUNT = 0
    __DEFAULT_RADIUS = 4*10**-6
    __RADIUS_RANGE = [4*10**-6, 20*10**-6]


    def __init__(self, segment_id, radius, node_1_id, node_2_id):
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
    def increment_count(cls, amount=1):
        cls.__SEGMENT_COUNT += amount

    @classmethod
    def reset_count(cls):
        cls.__SEGMENT_COUNT = 0

    @classmethod
    def set_default_radius(cls, default_radius):
        cls.__DEFAULT_RADIUS = default_radius

    @property
    def radius(self):
        return self._radius

    @radius.setter
    def radius(self, radius):
        if radius < Segment.__RADIUS_RANGE[0]:
            raise ValueError("The provided radius was too small.")
        elif radius > Segment.__RADIUS_RANGE[1]:
            raise ValueError("The provided radius was too large.")
        else:
            self._radius = radius

    def area(self):
        return np.pi * self.radius * self.radius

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

    ----------
    Instance Methods
    ----------
    None
    """

    __JUNCTION_COUNT = 0

    def __init__(self, junction_id, node_id, segment_1_id, segment_2_id, segment_3_id = None):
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

    def __str__(self):
        return f"""
        Junction Information:
          Junction ID: {self.junction_id}
          Node ID: {self.node_id}
          Segment 1 ID: {self.segment_1_id}
          Segment 2 ID: {self.segment_2_id}
          Segment 3 ID: {self.segment_3_id}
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
    segment_dict : list of Segment instances
        A list containing Segment class instances

    node_dict : list of Node instances
        A list containing Node class instances

    junction_dict : list of Junction instances
        A list containing Junction class instances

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
    """

    def __init__(self, nodes=None, segments=None, junctions=None, age=None):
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
    def to_jsons(dict):
        json_string = ''
        for key, object in dict.items():
            json_string += json.dumps({key:object.__dict__}) 
            json_string += ";\;"
        return json_string

    @classmethod
    def load_file(cls, node_path, segment_path, junction_path, age):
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
        
            return cls(nodes, segments, junctions, age)

    def save_file(self, node_path, segment_path, junction_path):
        with open(node_path, "w") as f:
            save_string = self.to_jsons(self.node_dict)
            json.dump(save_string, f)
        with open(segment_path, "w") as f:
            save_string = self.to_jsons(self.segment_dict)
            json.dump(save_string, f)
        with open(junction_path, "w") as f:
            save_string = self.to_jsons(self.junction_dict)
            json.dump(save_string, f)
        

    def add_node(self, spatial_location, node_id = None):
        temp_node = Node(node_id, spatial_location, 2, None)
        self.node_dict.update({temp_node.node_id: temp_node})
        Node.increment_count()

        return temp_node.node_id
        
    
    def add_inlet(self, spatial_location, node_id = None):
        temp_node = Node(node_id, spatial_location, 0, None)
        self.node_dict.update({temp_node.node_id: temp_node})
        Node.increment_count()
        Node.increment_inlet()

        return temp_node.node_id

    def add_outlet(self, spatial_location, node_id = None):
        temp_node = Node(node_id, spatial_location, 1, None)
        self.node_dict.update({temp_node.node_id: temp_node})
        Node.increment_count()
        Node.increment_outlet()

        return temp_node.node_id

    def add_segment(self, node_1_id, node_2_id, segment_id = None, radius = None):
        # NEED TO CHECK IF THE NODES THAT ARE BEING ADDED EXIST
        if not (node_1_id in self.node_dict and node_2_id in self.node_dict):
            raise ValueError("Neither provided node id corresponded to an existing node")
        if not node_1_id in self.node_dict:
            raise ValueError("The provided node_1_id does not correspond to an existing node")
        if not node_2_id in self.node_dict:
            raise ValueError("The provided node_2_id does not correspond to an existing node")

        
        temp_segment = Segment(segment_id, radius, node_1_id, node_2_id)
        self.segment_dict.update({temp_segment.segment_id: temp_segment})
        Segment.increment_count()

        return temp_segment.segment_id

    def add_junction(self, node_id, segment_1_id, segment_2_id, segment_3_id = None, junction_id = None):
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
    def tree_age(self, new_age):
        if new_age < 0:
            raise ValueError("The age of the tree must be >= 0")
        else:
            self._tree_age = new_age

    def grow_older(self, amount = 1, verbose = False):
        self.tree_age += amount
        if verbose:
            print("The tree has grown to be", self.tree_age, "generations old")

    def length(self, segment_id, verbose=False):
        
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
            print("The length of the segment is: ", length)
        
        return length

    def volume(self, segment_id, verbose = False):
        if segment_id in self.segment_dict:
            area = self.segment_dict[segment_id].area()
        else:
            raise ValueError("The provided segment_id does not correspond to an existing segment")
        
        length = self.length(segment_id, verbose)
        volume = length * area

        if verbose:
            print("The Volume of the segment is: ", volume)
        
        return volume, length, area

    def break_segment(self, segment_id, new_node_location):
        self.add_node(new_node_location)
        
        if segment_id in self.segment_dict:
            node_2_id = self.segment_dict[segment_id].node_2_id
            new_node_id = next(reversed(self.node_dict.keys()))
            self.segment_dict[segment_id].node_2_id = new_node_id

        self.add_segment(new_node_id,node_2_id)
        new_segment_id = next(reversed(self.segment_dict.keys()))

        self.add_junction(new_node_id, segment_id, new_segment_id)

        if self.node_dict[node_2_id].node_type == 2:
            if self.junction_dict[self.node_dict[node_2_id].junction_id].segment_1_id == segment_id:
                self.junction_dict[self.node_dict[node_2_id].junction_id].segment_1_id = new_segment_id
            if self.junction_dict[self.node_dict[node_2_id].junction_id].segment_2_id == segment_id:
                self.junction_dict[self.node_dict[node_2_id].junction_id].segment_2_id = new_segment_id
            if self.junction_dict[self.node_dict[node_2_id].junction_id].segment_3_id == segment_id:
                self.junction_dict[self.node_dict[node_2_id].junction_id].segment_3_id = new_segment_id

    def count_nodes(self):
        return int(length_hint(self.node_dict))
    
    def count_segments(self):
        return int(length_hint(self.segment_dict))
    
    def count_junctions(self):
        return int(length_hint(self.junction_dict))

    def specify_radius(self, segment_id, radius):
        self.segment_dict[segment_id].radius = radius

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
        for keys in self.node_dict.keys():
            point_list.append(self.node_dict[keys].spatial_location)

        line_connectivity = []
        for keys in self.segment_dict.keys():
            line_connectivity.extend([2, self.segment_dict[keys].node_1_id, self.segment_dict[keys].node_2_id])

        number_of_lines = self.count_segments()

        mesh = pv.PolyData(point_list, lines=line_connectivity, n_lines=number_of_lines)
        mesh.plot(line_width=5)








            

        
    

    