import gmsh
from dolfinx.io import XDMFFile, gmshio
from mpi4py import MPI

# Initialize gmsh:
gmsh.initialize()

model = gmsh.model()
model.add("Bifurcation")
model.set_current("Bifurcation")

lc = 5e-1
point1 = gmsh.model.geo.add_point(0, 0, 0, lc)
point2 = gmsh.model.geo.add_point(1, 0, 0, lc)

# point3 = gmsh.model.geo.add_point(1, 0, 0, lc)
# point4 = gmsh.model.geo.add_point(1, 1, 0, lc)

# point5 = gmsh.model.geo.add_point(1, 0, 0, lc)
# point6 = gmsh.model.geo.add_point(1, 0, 1, lc)

line1 = gmsh.model.geo.add_line(point1, point2)
# line2 = gmsh.model.geo.add_line(point3, point4)
# line3 = gmsh.model.geo.add_line(point5, point6)

gmsh.model.geo.synchronize()

gmsh.model.addPhysicalGroup(1, [line1], 101)
# gmsh.model.addPhysicalGroup(1, [line3], 102)
# gmsh.model.addPhysicalGroup(1, [line3], 103)

gmsh.model.mesh.generate(1)




msh, cell_markers, facet_markers = gmshio.model_to_mesh(model, MPI.COMM_SELF, 0)
msh.name = "Bifurcation"
cell_markers.name = f"{msh.name}_cells"
facet_markers.name = f"{msh.name}_facets"

with XDMFFile(msh.comm, f"out_gmsh/mesh_rank_{MPI.COMM_WORLD.rank}.xdmf", "w") as file:
    file.write_mesh(msh)
    file.write_meshtags(cell_markers)
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    file.write_meshtags(facet_markers)