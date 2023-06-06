import gmsh
from dolfinx.io import XDMFFile, gmshio
from mpi4py import MPI
import getfem as gf

# Initialize gmsh:
gmsh.initialize()

model = gmsh.model()
model.add("Cube")
model.set_current("Cube")

x0 = 0
y0 = 0
z0 = 0
x1 = 1
y1 = 1
z1 = 1

p1 = model.occ.add_point(x0, y0, z0, tag=1)
p2 = model.occ.add_point(x1, y0, z0, tag=2)
p3 = model.occ.add_point(x1, y1, z0, tag=3)
p4 = model.occ.add_point(x0, y1, z0, tag=4)
p5 = model.occ.add_point(x0, y0, z1, tag=5)
p6 = model.occ.add_point(x1, y0, z1, tag=6)
p7 = model.occ.add_point(x1, y1, z1, tag=7)
p8 = model.occ.add_point(x0, y1, z1, tag=8)

model.occ.synchronize()

l1 = model.occ.addLine(p1, p2, tag=101)
l2 = model.occ.addLine(p2, p3, tag=102)
l3 = model.occ.addLine(p3, p4, tag=103)
l4 = model.occ.addLine(p4, p1, tag=104)
l5 = model.occ.addLine(p5, p6, tag=105)
l6 = model.occ.addLine(p6, p7, tag=106)
l7 = model.occ.addLine(p7, p8, tag=107)
l8 = model.occ.addLine(p8, p5, tag=108)
l9 = model.occ.addLine(p1, p5, tag=109)
l10 = model.occ.addLine(p2, p6, tag=110)
l11 = model.occ.addLine(p3, p7, tag=111)
l12 = model.occ.addLine(p4, p8, tag=112)

model.occ.synchronize()

cl1 = model.occ.addCurveLoop([l1, l2, l3, l4], tag=201)
s1 = model.occ.addPlaneSurface([cl1], tag=211)
cl2 = model.occ.addCurveLoop([l5, l6, l7, l8], tag=202)
s2 = model.occ.addPlaneSurface([cl2], tag=212)
cl3 = model.occ.addCurveLoop([l1, l10, -l5, -l9], tag=203)
s3 = model.occ.addPlaneSurface([cl3], tag=213)
cl4 = model.occ.addCurveLoop([l2, l11, -l6, -l10], tag=204)
s4 = model.occ.addPlaneSurface([cl4], tag=214)
cl5 = model.occ.addCurveLoop([l3, l12, -l7, -l11], tag=205)
s5 = model.occ.addPlaneSurface([cl5], tag=215)
cl6 = model.occ.addCurveLoop([l4, l9, -l8, -l12], tag=206)
s6 = model.occ.addPlaneSurface([cl6], tag=216)

model.occ.synchronize()

s_loop = model.occ.addSurfaceLoop([s1, s2, s3, s4, s5, s6], tag=301)
v1 = model.occ.addVolume([s_loop], tag=311)

model.occ.synchronize()

model.mesh.setSize(gmsh.model.getEntities(0), (x1-x0)/2)

# generate the mesh
gmsh.model.mesh.generate(3)

gmsh.write('test.msh')

gmsh.finalize()

m = gf.Mesh('import','gmsh','test.msh')
print(m)