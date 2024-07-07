from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config, MemoryHandler
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
from classes.GrowthClasses import GrowthHandler
import numpy as np
import getfem as gf
import sys
import pyvista as pv
import matplotlib.pyplot as plt

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_picard.py <config_file_name> <growth_case_number>")
        sys.exit(1)

    config_file = sys.argv[1]
    growth_case = int(sys.argv[2])

    config_string = "./config/Cases/"+ config_file +".json"
    config = Config.load_config(config_string)
    config.set_growth_case(growth_case)

    # CONFIG PARSER #
    cylinder_test, new_mesh, mesh_path, output_path, test_name = config.parse_run()

    my_tree = Tree().load_from_config(config)

    mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"]
    tissue_handler = TissueHandler()
    tissue_handler.add_tissue([0,5e-4],[0,5e-4],[0,5e-4],[mesh_cells,mesh_cells,mesh_cells])
    x,y,z = tissue_handler.current_tissue().tissue_limits()
    Node.set_limits(x,y,z)
    # cell_size = 8e-5
    # my_tree.apply_maximum_segment_length(cell_size)

    # initialize getfem handlers
    getfem_handler_1D = GetFEMHandler1D.load_config(config)
    getfem_handler_3D = GetFEMHandler3D.load_config(config)

    # getfem_handler_1D.num_cells = 2
    # for i in range(len(my_tree.segment_dict.keys())):
    #     my_tree.subdivide_segment(i,40)

    config.logger.log(my_tree)
    # run solver handlers
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,mesh_path,config.logger,new_mesh)
    mat_handler.set_save_details(output_path, test_name)
    mat_handler.load_from_json(True,True,True,True)

    # print(mat_handler.solution_haemodynamic)
    # print("hx" in mat_handler.solution_haematocrit.keys())
    solver = MatrixSolver(config.logger,mat_handler)

    # tracker = ClassTracker()
    # tracker.track_object(getfem_handler_1D)
    # tracker.track_object(getfem_handler_3D)
    # tracker.track_object(mat_handler)
    # tracker.track_object(solver)
    # tracker.create_snapshot()

    max_iter = 1
    config.logger.log("ENTERING GROWTH LOOP")



    for i in range(max_iter):
        if i != 50:
            solver.iterative_solve_fluid(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
            norms, convergence_rates = solver.iterative_solve_oxygen(tolerance=1e-8, max_iterations=400,alpha=0.85)
            solver.iterative_solve_vegf(alpha=1)
            solver.solve_post_processing()
            # mat_handler.save_post_process()
            # mat_handler.save_to_vtk(vegf=True)
            # tracker.create_snapshot()
            # tracker.stats.print_summary()

        # mat_handler.save_to_json(True,True,True,True)

        config.logger.log("STARTING GROWTH STEP")
        growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
        # growth_handler.deactivate_visualisation()
        growth_handler.set_weighting_eval_metric_acculmulate()
        growth_handler.load_growth_case()
        if i != 0:
            growth_handler.age = age
        # tracker.track_object(growth_handler)
        wss_solution = growth_handler.get_wss()
        growth_handler.plot_wss_values(wss_solution)
        growth_handler.run_growth_process()
        growth_handler.save_sprout_metrics_to_json()
        growth_handler.get_vessels_from_segments()
        age = growth_handler.age
        config.logger.log("ENDING GROWTH STEP")
        mat_handler.reset_system()

    adaptation_iter = 12
    for i in range(adaptation_iter):
        config.logger.log("STARTING ADAPTATION STEP")
        solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
        growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
        growth_handler.age = age
        growth_handler.run_maintenance_process()
        age = growth_handler.age
        config.logger.log("ENDING ADAPTATION STEP")
    
    config.remove_from_lock_file()

if __name__ == "__main__":
    main()



