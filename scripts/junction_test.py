from classes.GeometryClasses import Node, Tree, TissueHandler, Visualizer
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
from classes.GrowthClasses import GrowthHandler
import sys

def main():
    config_file = "vegf_double_y"
    growth_case = 105
    ratio = float(sys.argv[1])

    config_string = "./config/Cases/"+ config_file +".json"
    config = Config.load_config(config_string)
    config.set_growth_case(growth_case)
    config.config_access["RUN_PARAMETERS"]["output_path"] = "./outputs/JUNCTION_TEST"
    config.test_name = f"ratio_{ratio}"
    config.setup_output_folder()
    config.setup_case_folder()

    config.logger.log(f"Output Path is {config.test_name}")

    def make_tree_baseline():
        my_tree = Tree()
        N0 = my_tree.add_inlet([0,2.5e-4,2.5e-4],0)
        N1 = my_tree.add_node([1e-4,2.5e-4,2.5e-4],1)
        N2 = my_tree.add_node([2e-4,4e-4,2.5e-4],2)
        N3 = my_tree.add_node([3e-4,4e-4,2.5e-4],3)
        N4 = my_tree.add_node([4e-4,2.5e-4,2.5e-4],4)
        N5 = my_tree.add_outlet([5e-4,2.5e-4,2.5e-4],5)
        N6 = my_tree.add_node([3e-4,1e-4,2.5e-4],6)
        N7 = my_tree.add_node([2e-4,1e-4,2.5e-4],7)

        S0 = my_tree.add_segment(N0,N1,0)
        S1 = my_tree.add_segment(N1,N2,1)
        S2 = my_tree.add_segment(N2,N3,2)
        S3 = my_tree.add_segment(N3,N4,3)
        S4 = my_tree.add_segment(N4,N5,4)
        S5 = my_tree.add_segment(N4,N6,5)
        S6 = my_tree.add_segment(N6,N7,6)
        S7 = my_tree.add_segment(N1,N7,7)

        my_tree.populate_junctions()
        return my_tree
    
    my_tree = make_tree_baseline()
    # my_tree.apply_maximum_segment_length(5e-6)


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
    
    config.logger.log("##################### Establish Baseline #####################")

    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)

    solver.iterative_solve_fluid(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.9, max_iterations=200)
    visualizer = growth_handler.initialize_visualizer()
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)
    visualizer.save_to_file([0])

    config.remove_from_lock_file()


if __name__ == "__main__":
    main()



