from classes.GeometryClasses import Node, Tree, TissueHandler, Visualizer
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
from classes.GrowthClasses import GrowthHandler
import sys

def main():
    config_file = "vegf_single"
    growth_case = 105

    config_string = "./config/Cases/"+ config_file +".json"
    config = Config.load_config(config_string)
    config.set_growth_case(growth_case)
    config.config_access["RUN_PARAMETERS"]["output_path"] = "./outputs/SUBDIVISION_TEST"
    config.test_name = f"basic"
    config.setup_output_folder()
    config.setup_case_folder()

    config.logger.log(f"Output Path is {config.test_name}")

    def make_tree_baseline():
        my_tree = Tree()
        N0 = my_tree.add_inlet([0,2.5e-4,2.5e-4],0)
        N1 = my_tree.add_node([2.5e-4,2.5e-4,2.5e-4],1)
        N2 = my_tree.add_outlet([5e-4,2.5e-4,2.5e-4],2)

        S0 = my_tree.add_segment(N0,N1,0)
        S1 = my_tree.add_segment(N1,N2,1)

        my_tree.populate_junctions()
        return my_tree
    
    my_tree = make_tree_baseline()
    # BASELINE
    for segment in my_tree.segment_dict:
        config.logger.log(my_tree.segment_dict[segment])

    mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"]
    tissue_handler = TissueHandler()
    tissue_handler.add_tissue([0,5e-4],[0,5e-4],[0,5e-4],[mesh_cells,mesh_cells,mesh_cells])
    x,y,z = tissue_handler.current_tissue().tissue_limits()
    Node.set_limits(x,y,z)

    # initialize getfem handlers
    getfem_handler_1D = GetFEMHandler1D.load_config(config)
    getfem_handler_3D = GetFEMHandler3D.load_config(config)

    config.logger.log(my_tree)
    # run solver handlers
    visualizer = Visualizer(config)

    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=200)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)
    visualizer.set_file_name("subdivision_test_0.vtk")
    visualizer.save_to_file([0])
    # AFTER SUBDIVISION
    my_tree.apply_maximum_segment_length(5e-6)
    my_tree.reset_node_and_segment_numbering()
    my_tree.populate_junctions()
    for segment in my_tree.segment_dict:
        config.logger.log(my_tree.segment_dict[segment])


    mesh_cells = config.config_access["3D_CONDITIONS"]["num_cells"]
    tissue_handler = TissueHandler()
    tissue_handler.add_tissue([0,5e-4],[0,5e-4],[0,5e-4],[mesh_cells,mesh_cells,mesh_cells])
    x,y,z = tissue_handler.current_tissue().tissue_limits()
    Node.set_limits(x,y,z)

    # initialize getfem handlers
    getfem_handler_1D = GetFEMHandler1D.load_config(config)
    getfem_handler_3D = GetFEMHandler3D.load_config(config)

    config.logger.log(my_tree)
    # run solver handlers
    visualizer = Visualizer(config)

    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=200)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)
    visualizer.set_file_name("subdivision_test_1.vtk")
    visualizer.save_to_file([0])

if __name__ == "__main__":
    main()



