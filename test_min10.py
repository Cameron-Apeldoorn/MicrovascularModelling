from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import FenicsHandler1D, MatrixHandler1D, MatrixSolver1D, FenicsHandler3D, MatrixHandler3D, MatrixSolver3D, Iterator1D3D
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import gmsh
from mpi4py import MPI
import json
import time
import numpy as np
from petsc4py import PETSc
import getfem as gf

config = Config.load_config("./config/config.json")

my_tree = Tree()

N0 = my_tree.add_inlet([5e-5,5e-5,0])
N1 = my_tree.add_node([5e-5,5e-5,5e-5])
N2 = my_tree.add_outlet([5e-5,5e-5,1e-4])

S0 = my_tree.add_segment(N0,N1)
S1 = my_tree.add_segment(N1,N2)

my_tree.specify_radius(S0, 10e-6)
my_tree.specify_radius(S1, 10e-6)
# my_tree.visualize_geometry()

mesh_cells = 25
tissue_handler = TissueHandler()
tissue_handler.add_tissue([0,1e-4],[0,1e-4],[0,1e-4],[mesh_cells,mesh_cells,mesh_cells])

#my_tree.push_nodes(tissue_handler.tissue_dict[0])

getfem_handler_1D = GetFEMHandler1D.load_config(config.return_filepath("fenics"))
getfem_handler_1D.num_cells = 25

fenics_handler = FenicsHandler1D.load_config(config.return_filepath("fenics"))
fenics_handler.num_cells = 1

### BUILD MONOLITHIC ###

start_time_1D = time.time()
Av, bv, pvfem, uvfem_dict, mesh1D, x = getfem_handler_1D.build_monolithic_vessel(my_tree,output='Spmat')
end_time_1D = time.time()

getfem_handler_3D = GetFEMHandler3D.load_config(config.return_filepath("fenics3D"))

for i in range(20):
    num_cells = 25*(i+1)
    print(f"Beginning iteration: {i+1}, 3D refinement: {num_cells}")

    start_time_mesh = time.time()
    getfem_handler_3D.make_cylinder(num_cells)
    end_time_mesh = time.time()

    start_time_3D = time.time()
    At, bt, mimt, ptfem, utfem, mesh3D = getfem_handler_3D.build_monolithic_tissue(my_tree,tissue_handler.current_tissue(),mesh='structured2.msh', boundary="ROBIN",cylinder_test=True)
    end_time_3D = time.time()

    #extract info from 1d handler
    mimv = getfem_handler_1D.mim
    pvfem = getfem_handler_1D.p_element

    start_time_interpolation = time.time()
    Mbar, Mlin = getfem_handler_3D._build_auxillary_matricies(mesh1D, pvfem, ptfem, my_tree,tissue_handler.current_tissue())
    Bvv, Bvt, Btv, Btt = getfem_handler_3D._build_exchange_matricies(mimv, pvfem, Mbar, Mlin, mesh1D, my_tree)
    end_time_interpolation = time.time()

    FinalMat = getfem_handler_3D._build_final_MAT(At, Av, Bvv, Bvt, Btv, Btt)
    FinalVec = getfem_handler_3D._build_final_VEC(bt,bv,Bvv,Btv)

    start_time_solve = time.time()
    ut_data, pt_data, uv_data, pv_data = getfem_handler_3D.solve(FinalMat, FinalVec, ptfem, utfem, pvfem, uvfem_dict, "out_stokes_3d/cylinder",i+1)
    end_time_solve = time.time()

    print("#################### TIME SUMMARY BEGINS ####################")
    print(f"Time to create 1D matricies: {end_time_1D-start_time_1D} seconds")
    print(f"Time to create cylinder meshes: {end_time_mesh-start_time_mesh} seconds")
    print(f"Time to create 3D matricies: {end_time_3D-start_time_3D} seconds")
    print(f"Time to create interpolation matricies: {end_time_interpolation-start_time_interpolation} seconds")
    print(f"Time to solve matricies: {end_time_solve-start_time_solve} seconds")
    print("################### TIME SUMMARY FINISHES ###################")
