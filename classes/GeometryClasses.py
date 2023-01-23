class Node:
    """
    A class used to handle the information needed to define a single node in the vascular tree.

    ----------
    Class Attributes
    ----------
    __NODE_TYPES : list of strings
        A list of valid strings for the node_type attribute

    __NODE_COUNT : int
        An integer stating the total number of nodes in the system
    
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

    node_type : string
        A string saying whether the node is an inlet, an outlet, or a junction
    
    junction_id : int
        A unique id number representing the junction associated with the node, if it is a junction

    ----------
    Class Methods
    ----------  
    increment_count(amount=0)
        Adds or subtracts from the __NODE_COUNT Attribute
    
    set_limits([x_min,x_max][y_min,y_max][z_min,z_max])
        Sets the values of the limits on valid spatial location coordinates

    ----------
    Instance Methods
    ----------  
    from_file(filepath)
        Returns class instance from file
    
    """

class Segment:
    """
    A class used to handle the information needed to define a single segment in the vascular tree.

    ----------
    Class Attributes
    ----------
    __SEGMENT_COUNT : int
        An integer stating the total number of segments in the system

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

    ----------
    Instance Methods
    ----------  
    alter_radius(amount=0)
        Alter the radius of the segment

    length()
        Returns the distance between node 1 and node 2

    area()
        Returns the area of the segment based on its radius

    volume()
        Returns the volume of a segment based on its length and area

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
    segment_list : list of Segment instances
        A list containing Segment class instances

    node_list : list of Node instances
        A list containing Node class instances

    junction_list : list of Junction instances
        A list containing Junction class instances

    tree_age : int
        An integer recording the number of generations the tree has gone through

    ----------
    Class Methods
    ----------  
    None
    ----------
    Instance Methods
    ----------  
    load_file()
        Returns class instance from file

    save_file()
        Saves class instance to file

    verify_unique()
        Checks whether all segments, nodes, and junctions are unique.
    
    add_node()
        Adds a new node to the vascular tree

    add_segment()
        Adds a new segment to the vascular tree
    
    add_junction()
        Adds a new junction to the vascular tree

    break_segment()
        Breaks a segment into two segments by adding a new node in the middle that is associated with two segments and serves as a junction.

    grow_older()
        Increment the tree age
    """

    