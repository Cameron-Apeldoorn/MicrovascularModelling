import numpy as np
from petsc4py import PETSc

# function to evaluate the length that exists between two nodes 
def segment_length(node1, node2):
    return np.linalg.norm(node1-node2)


# function to globally define the variables needed for the in_cylinder and out_cylinder functions
# node 1 is the first point on the line
# node 2 is the second point on the line
# radius is the radius of the cylinder
# cylinder characteristics should always be called before in_cylinder is called
def cylinder_characteristics(node1, node2, r):
    global line_node1
    line_node1 = node1[:, np.newaxis]

    global line_node2
    line_node2 = node2[:, np.newaxis]

    global cylinder_radius
    cylinder_radius = r

    return

# function to find if an evaluation is within a cylinder radiating from a line defined by two points with a radius
# point is the evaluated location
# node 1 is the first point on the line
# node 2 is the second point on the line
# radius is the radius of the cylinder
# node 1, node 2, and radius are defined through global variables in the function cylinder_characteristics
# cylinder characteristics should always be called before in_cylinder is called
def in_cylinder(x):
    # the cross product of the vectors is used to find the infinite projection of the cylinder along the vector between the nodes 
    distance = np.linalg.norm(np.cross(x - line_node1, line_node2 - line_node1, axisa = 0, axisb=0, axisc=0), axis=0) \
                / np.linalg.norm(line_node2 - line_node1)
    inside = distance <= cylinder_radius
    # this infinite projection needs to be reduced to only the space of the line between the vessel
    # we do this by calculating the length of the vectors which constitute the triangle of points
    # if the angle x N1 N2 and the angle x N2 N1 are both acute then the point is inside the cylinder space
    line_vector = np.linalg.norm(line_node2 - line_node1, axis = 0)
    point_vector1 = np.linalg.norm(x - line_node1, axis = 0)
    point_vector2 = np.linalg.norm(x - line_node2, axis = 0)

    acute1 = np.square(point_vector1) <= np.square(line_vector) + np.square(point_vector2)
    acute2 = np.square(point_vector2) <= np.square(line_vector) + np.square(point_vector1)

    both_acute = np.logical_and(acute1,acute2)
    marking = np.logical_and(both_acute, inside)

    return marking

# function to find if an evaluation is outside of a cylinder radiating from a line defined by two points with a radius
# point is the evaluated locationaxisa=0,axisb=0
# node 1 is the first point on the line
# node 2 is the second point on the line
# radius is the radius of the cylinder
# node 1, node 2, and radius are defined through global variables in the function cylinder_characteristics
# cylinder characteristics should always be called before out_cylinder is called
def out_cylinder(x):
    # the cross product of the vectors is used to find the infinite projection of the cylinder along the vector between the nodes 
    distance = np.linalg.norm(np.cross(x - line_node1, line_node2 - line_node1, axisa = 0, axisb=0, axisc=0), axis=0) \
                / np.linalg.norm(line_node2 - line_node1)
    outside = distance >= cylinder_radius

    # this infinite projection needs to be reduced to only the space of the line between the vessel
    # we do this by calculating the length of the vectors which constitute the triangle of points
    # if the angle x N1 N2 and the angle x N2 N1 are both acute then the point is inside the cylinder space
    line_vector = np.linalg.norm(line_node2 - line_node1, axis = 0)
    point_vector1 = np.linalg.norm(x - line_node1, axis = 0)
    point_vector2 = np.linalg.norm(x - line_node2, axis = 0)

    acute1 = np.square(point_vector1) >= np.square(line_vector) + np.square(point_vector2)
    acute2 = np.square(point_vector2) >= np.square(line_vector) + np.square(point_vector1)

    both_acute = np.logical_or(acute1,acute2)
    marking = np.logical_or(both_acute, outside)

    return marking

# calculate the circumference of a vessel slice given its radius
def vessel_circumference(radius):
    return PETSc.ScalarType(2*np.pi*radius)

# calculate the surface area of a vessel segment given its radius and its length
def vessel_surface(radius,length):
    circumference = vessel_circumference(radius)
    return PETSc.ScalarType(circumference*length)

# calculate the area of a vessel slice given its radius
def vessel_area(radius):
    return float(float(np.pi)*radius*radius)

# calculate the volume of a vessel segment given its radius and its length
def vessel_volume(radius,length):
    area = vessel_area(radius)
    return PETSc.ScalarType(area*length)

# Define functions to find boundaries of the vessel segments
# Function to find the inlet boundary
def inlet(x):
    return np.isclose(x[0],0)
# Function to find the outlet boundary (Uses knowledge about the geometry)
def outlet(x):
    return np.isclose(x[0], np.amax(x[0]))