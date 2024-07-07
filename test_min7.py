import getfem as gf
import numpy as np
import gmsh


gmsh.initialize()
gmsh.model.add("cylinder")

radius = 5e-5
height = 10e-5
cell_number = 250
cell_size = height/cell_number

cylinder = gmsh.model.occ.addCylinder(5e-5,5e-5,0,0,0,height,radius)
gmsh.model.occ.synchronize()

# Create the internal edge
low_point = gmsh.model.occ.addPoint(5e-5,5e-5,1e-7)
high_point = gmsh.model.occ.addPoint(5e-5,5e-5,height-1e-7)
internal_edge = gmsh.model.occ.addLine(low_point, high_point)

gmsh.model.occ.synchronize()
gmsh.model.mesh.embed(1, [internal_edge], 3, cylinder)
#gmsh.model.mesh.setSize(gmsh.model.getEntities(0), cell_size)

# Set mesh sizes based on radial position
# distance = gmsh.model.mesh.field.add("Distance")
# gmsh.model.mesh.field.setNumbers(distance, "FacesList", internal_edge)
# resolution = cell_size
# threshold = gmsh.model.mesh.field.add("Threshold")
# gmsh.model.mesh.field.setNumber(threshold, "IField", distance)
# gmsh.model.mesh.field.setNumber(threshold, "LcMin", resolution)
# gmsh.model.mesh.field.setNumber(threshold, "LcMax", 20*resolution)
# gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.4*radius)
# gmsh.model.mesh.field.setNumber(threshold, "DistMax", radius)

# gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
gmsh.model.occ.synchronize()

# Create a mesh field to set the mesh size based on radial distance
field_radius = gmsh.model.mesh.field.add("MathEval")
gmsh.model.mesh.field.setString(field_radius, "F", "sqrt((x-5e-5)^2 + (y-5e-5)^2)")

# Set the mesh field as a background mesh
resolution = cell_size
threshold = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(threshold, "IField", field_radius)
gmsh.model.mesh.field.setNumber(threshold, "LcMin", resolution)
gmsh.model.mesh.field.setNumber(threshold, "LcMax", 25*resolution)
gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.05*radius)
gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.5*radius)
gmsh.model.mesh.field.setAsBackgroundMesh(threshold)


# nodes = gmsh.model.mesh.getNodes()
# print(nodes)
# for node in nodes[1]:  # Nodes are stored as (dim, nodeTags, coord)
#     x, y, z = node[1]  # Retrieve coordinates
#     r = (x ** 2 + y ** 2) ** 0.5
#     radial_cell_size = cell_size * (1 - 0.5 * (r / radius))  # Decrease in size as r increases
#     gmsh.model.mesh.setSize(node, radial_cell_size)

gmsh.model.mesh.generate(3)

# Save the mesh to a file
gmsh.write("cylinder2.msh")

# Finalize GMSH
gmsh.finalize()

import pyvista as pv

# Load the cylinder mesh
mesh = pv.read("cylinder2.msh")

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

mesh = gf.Mesh('import', "gmsh", "cylinder2.msh")
mesh.save("cylinder3.msh")

