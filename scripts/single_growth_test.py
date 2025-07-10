from classes.GeometryClasses import Node, Tree, TissueHandler, Visualizer
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
from classes.GrowthClasses import GrowthHandler
import sys

def main():
    config_file = "single_growth"
    # growth_case = 188
    age = 0
    ratio = float(sys.argv[1])
    growth_case = int(sys.argv[2])

    config_string = "./config/Cases/"+ config_file +".json"
    config = Config.load_config(config_string)
    config.set_age_to_load(age)
    config.set_growth_case(growth_case)
    config.config_access["RUN_PARAMETERS"]["output_path"] = "./outputs/SINGLE_GROWTH_TEST"
    config.test_name = f"ratio_{ratio}"
    config.setup_output_folder()
    config.setup_case_folder()

    config.logger.log(f"Output Path is {config.test_name}")

    def make_tree_baseline():
        my_tree = Tree()
        N0 = my_tree.add_inlet([0,0,0],0)
        N1 = my_tree.add_outlet([1.5e-4,1.5e-4,1.5e-4],1)

        S0 = my_tree.add_segment(N0,N1,0,radius=6e-6)
        my_tree.populate_junctions()
        return my_tree
    
    my_tree = make_tree_baseline()
    my_tree.apply_maximum_segment_length(5e-6)
    
    if age != 0:
        my_tree =  Tree.load_from_config(config,True,age)

    mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"] + 1
    tissue_handler = TissueHandler()
    tissue_handler.add_tissue([0,1.5e-4],[0,1.5e-4],[0,1.5e-4],[mesh_cells,mesh_cells,mesh_cells]) # type: ignore
    x,y,z = tissue_handler.current_tissue().tissue_limits()
    Node.set_limits(x,y,z)

    # initialize getfem handlers
    getfem_handler_1D = GetFEMHandler1D.load_config(config)
    getfem_handler_3D = GetFEMHandler3D.load_config(config)

    config.logger.log(my_tree)
    visualizer = Visualizer(config)

    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)

    growth_handler.set_inlet_pressure_for_flow_volume_ratio(ratio)
    max_iter = 1
    config.logger.log("ENTERING GROWTH LOOP")
    for i in range(max_iter):
        mat_handler.reset_system()
        solver.iterative_solve_fluid(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
        norms, convergence_rates = solver.iterative_solve_oxygen(tolerance=1e-8, max_iterations=200,alpha=0.85,momentum=0.95,very_verbose=False)
        solver.iterative_solve_vegf(alpha=1)
        mat_handler.save_tissue(age,vegf=True)

        config.logger.log("STARTING GROWTH STEP")
        
        growth_handler.set_weighting_eval_metric_acculmulate()
        growth_handler.load_growth_case()
        growth_handler.age = age
        wss_solution = growth_handler.get_wss()
        growth_handler.run_growth_process()
        growth_handler.save_sprout_metrics_to_json()
        growth_handler.get_vessels_from_segments()
        age = growth_handler.age

        config.logger.log("ENDING GROWTH STEP")
    
    solver.iterative_solve_fluid(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    norms, convergence_rates = solver.iterative_solve_oxygen(tolerance=1e-8, max_iterations=200,alpha=0.85,momentum=0.95,very_verbose=False)
    solver.iterative_solve_vegf(alpha=1)

    growth_handler.age = age + 1
    mat_handler.save_tissue(age,vegf=True)
    visualizer = growth_handler.initialize_visualizer()
    mat_handler.add_properties_to_visualizer(visualizer,True,True,True)
    visualizer.save_to_file([0])

    mat_handler.oxygen_summary()
    stats = growth_handler.get_vascular_statistics()
    config.logger.log(stats)
    config.remove_from_lock_file()


if __name__ == "__main__":
    main()



