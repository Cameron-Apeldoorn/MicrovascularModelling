from classes.GeometryClasses import Node, Tree, TissueHandler, Visualizer
from classes.ConfigClass import Config
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
from classes.GrowthClasses import GrowthHandler

def main():
    config_file = "vegf_double_y"
    growth_case = 213

    config_string = "./config/Cases/"+ config_file +".json"
    config = Config.load_config(config_string)
    config.set_growth_case(growth_case)

    # CONFIG PARSER #
    my_tree = Tree().load_from_config(config)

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
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    mat_handler.load_from_json(True,True,True,True)
    solver = MatrixSolver(config.logger,mat_handler)

    config.logger.log("##################### Establish Baseline #####################")
    visualizer = Visualizer(config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    vessel_dict = growth_handler.get_vessels_from_segments()
    config.logger.log(vessel_dict)

    visualizer.set_file_name("Visualizer_Test_Baseline.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Adjusting inlet up #####################")  
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    my_tree = Tree().load_from_config(config)
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    mat_handler.load_from_json(True,True,True,True)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    growth_handler.adjust_raidus_up(0,vessel_dict,0.2,1e-6,10,5)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    visualizer.set_file_name("Visualizer_Test_Adjusted_0.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Adjusting half split up #####################")  
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    my_tree = Tree().load_from_config(config)
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    mat_handler.load_from_json(True,True,True,True)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    growth_handler.adjust_raidus_up(1,vessel_dict,0.2,1e-6,10,5)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    visualizer.set_file_name("Visualizer_Test_Adjusted_1.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Adjusting half split up #####################")  
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    my_tree = Tree().load_from_config(config)
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    mat_handler.load_from_json(True,True,True,True)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    growth_handler.adjust_raidus_up(2,vessel_dict,0.2,1e-6,10,5)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    visualizer.set_file_name("Visualizer_Test_Adjusted_2.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Adjusting half split up #####################")  
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    my_tree = Tree().load_from_config(config)
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    mat_handler.load_from_json(True,True,True,True)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    growth_handler.adjust_raidus_up(3,vessel_dict,0.2,1e-6,10,5)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    visualizer.set_file_name("Visualizer_Test_Adjusted_3.vtk")
    visualizer.save_to_file([0])

    

if __name__ == "__main__":
    main()



