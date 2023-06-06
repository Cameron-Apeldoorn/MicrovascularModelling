import gmsh
import pyvista as pv
import numpy as np
import getfem as gf

""" def generate_circle_points(radius, num_points):
    angles = np.linspace(0, 2*np.pi, num_points, endpoint=False)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    points = np.column_stack((x, y))
    return points

def iterate_neighboring_pairs(lst):
    pairs = []
    for i in range(len(lst) - 1):
        pairs.append((lst[i], lst[i + 1]))
    pairs.append([lst[-1], lst[0]])
    return pairs

gmsh.initialize()
gmsh.model.add("cylinder")

radius = 5e-5
height = 10e-5
cell_number = 100
x_center = 5e-5
y_center = 5e-5
gmsh.model.geo.addPoint(x_center,y_center,0)

point_mem = []
line_mem = []
curve_mem = []
for id, r in enumerate(np.linspace(radius, 0, 10, endpoint=False)):
    point_mem.append(id)
    line_mem.append(id)
    curve_mem.append(id)
    points = generate_circle_points(r,40)
    for x,y in points:
        point_mem[id].append(gmsh.model.geo.addPoint(x,y,0))
    
    pairs = iterate_neighboring_pairs(point_mem[id])
    for pair in pairs:
        line_mem[id].append(gmsh.model.geo.addLine(pair[0],pair[1]))

    curve_mem.append(gmsh.model.geo.addCurveLoop(line_mem[id]))
    gmsh.model.geo.mesh.setTransfiniteVolume() """
    

""" gmsh.initialize()
gmsh.model.add("cylinder")

# Define parameters
radius = 5e-5
height = 10e-5
center = 5e-5
cell_number = 250
cell_size = height/cell_number

def generate_circle_points(radius, num_points):
    angles = np.linspace(0, 2*np.pi, num_points, endpoint=False)
    x = radius * np.cos(angles) + center
    y = radius * np.sin(angles) + center
    points = np.column_stack((x, y))
    return points

def iterate_neighboring_pairs(lst):
    pairs = []
    for i in range(len(lst) - 1):
        pairs.append((lst[i], lst[i + 1]))
    pairs.append([lst[-1], lst[0]])
    return pairs

points = generate_circle_points(radius,40)
point_mem = []
for x,y in points:
    point_mem.append(gmsh.model.geo.addPoint(x,y,0))

pairs = iterate_neighboring_pairs(point_mem)
line_mem = []
for pair in pairs:
    line_mem.append(gmsh.model.geo.addLine(pair[0],pair[1]))

gmsh.model.geo.addCurveLoop(line_mem, 101)
surface = gmsh.model.geo.addPlaneSurface([101], 1)
gmsh.model.geo.synchronize()

p0 = gmsh.model.geo.addPoint(center, center, 0)
line_mem2 = []
for point in point_mem:
    line_mem2.append(gmsh.model.geo.addLine(p0,point))

gmsh.model.geo.synchronize()
for line in line_mem2:
    gmsh.model.mesh.embed(1, [line], 2, surface)

gmsh.model.geo.synchronize()
gmsh.model.geo.extrude([(2,surface)],0,0,height,[20],[1])
gmsh.model.geo.synchronize()

field_radius = gmsh.model.mesh.field.add("MathEval")
gmsh.model.mesh.field.setString(field_radius, "F", "sqrt((x-5e-5)^2 + (y-5e-5)^2)")

# Set the mesh field as a background mesh
resolution = cell_size
threshold = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(threshold, "IField", field_radius)
gmsh.model.mesh.field.setNumber(threshold, "LcMin", resolution)
gmsh.model.mesh.field.setNumber(threshold, "LcMax", 25*resolution)
gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.1*radius)
gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.5*radius)
gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

# Generate the mesh
gmsh.model.mesh.generate(3) 

# Save the mesh to a file
gmsh.write("structured.msh")

# Finalize GMSH
gmsh.finalize()
"""

# Initialize Gmsh
gmsh.initialize()
#gmsh.option.setNumber("General.Verbosity", 0)

# Create a new model
gmsh.model.add("cylinder")

# Define parameters
radius = 5e-5
height = 10e-5
center = 5e-5
cell_number = 300
side_number = 40
cell_size = height / cell_number

# Generate circle points
angles = np.linspace(0, 2 * np.pi, side_number, endpoint=False)
x = radius * np.cos(angles) + center
y = radius * np.sin(angles) + center

# Add points to the model
points = [gmsh.model.geo.addPoint(x[i], y[i], 0) for i in range(side_number)]

# Add lines to form the circular loop
lines = [gmsh.model.geo.addLine(points[i], points[(i + 1) % side_number]) for i in range(side_number)]

# Create the curve loop and surface
curve_loop = gmsh.model.geo.addCurveLoop(lines)
surface = gmsh.model.geo.addPlaneSurface([curve_loop])
gmsh.model.geo.synchronize()

# Make Spoke like structure
p0 = gmsh.model.geo.addPoint(center, center, 0)
lines2 = [gmsh.model.geo.addLine(p0, points[i]) for i in range(side_number)]
gmsh.model.geo.synchronize()
gmsh.model.mesh.embed(1, lines2, 2, surface)

# Extrude the surface to create the 3D cylinder
gmsh.model.geo.extrude([(2, surface)], 0, 0, height, numElements=[20], recombine=False)

# Set mesh size on the curved surface
gmsh.model.geo.synchronize()

field_radius = gmsh.model.mesh.field.add("MathEval")
gmsh.model.mesh.field.setString(field_radius, "F", "sqrt((x-5e-5)^2 + (y-5e-5)^2)")
gmsh.model.mesh.getElementType


# Set the mesh field as a background mesh
resolution = cell_size
threshold = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(threshold, "IField", field_radius)
gmsh.model.mesh.field.setNumber(threshold, "LcMin", resolution)
gmsh.model.mesh.field.setNumber(threshold, "LcMax", 25*resolution)
gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.1*radius)
gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.5*radius)
gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

gmsh.model.geo.synchronize()

gmsh.option.setNumber("Mesh.RecombineAll", 0)

# Generate the mesh
gmsh.model.mesh.generate(3)

# Save the mesh to a file
gmsh.write("structured.msh")

# Finalize Gmsh
gmsh.finalize()


# Load the cylinder mesh
mesh = pv.read("structured.msh")

# Create a separate plotter for the wireframe visualization
p = pv.Plotter()

# Add the cylinder mesh to the main plotter
#p.add_mesh(mesh, style='wireframe')

# Extract the internal edges as a separate mesh
internal_edges = mesh.extract_all_edges()

# Add the internal edges as a wireframe
p.add_mesh(internal_edges, style='wireframe')

# Show the combined visualization
p.show()

mesh = gf.Mesh('import', "gmsh", "structured.msh")
mesh.save("structured2.msh")