from classes.GeometryClasses import Node, Tree, TissueHandler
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
    my_tree.visualize_geometry()
    # run solver handlers
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    mat_handler.load_from_json(True,True,True,True)
    solver = MatrixSolver(config.logger,mat_handler)

    config.logger.log("##################### Establish Baseline #####################")
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.save_to_vtk(blood_1D=True)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    wss_solution = growth_handler.get_wss(True)
    vessel_dict = growth_handler.get_vessels_from_segments()
    config.logger.log(vessel_dict)

    # config.logger.log("##################### Adjusting inlet up #####################")  
    # growth_handler.adjust_raidus_up(0,vessel_dict,0.2,1e-6,10,5)
    
    # solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    # mat_handler.save_to_vtk(blood_1D=True)
    # growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    # wss_solution = growth_handler.get_wss(True)

    # config.logger.log("##################### Adjusting inlet down #####################")  
    # my_tree = Tree().load_from_config(config)
    # mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    # mat_handler.load_from_json(True,True,True,True)
    # solver = MatrixSolver(config.logger,mat_handler)
    # growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)

    # growth_handler.adjust_raidus_down(0,vessel_dict,8e-6,2e-6,1e-6,1,5)
    # solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    # mat_handler.save_to_vtk(blood_1D=True)
    # wss_solution = growth_handler.get_wss(True)

    # config.logger.log("##################### Adjusting half split up #####################")  
    # my_tree = Tree().load_from_config(config)
    # mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    # mat_handler.load_from_json(True,True,True,True)
    # solver = MatrixSolver(config.logger,mat_handler)
    # growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)

    # growth_handler.adjust_raidus_up(0,vessel_dict,0.2,1e-6,10,5)
    # solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    # mat_handler.save_to_vtk(blood_1D=True)
    # wss_solution = growth_handler.get_wss(True)

    # config.logger.log("##################### Adjusting half split down #####################")  
    # my_tree = Tree().load_from_config(config)
    # mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    # mat_handler.load_from_json(True,True,True,True)
    # solver = MatrixSolver(config.logger,mat_handler)
    # growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)

    # growth_handler.adjust_raidus_down(1,vessel_dict,8e-6,2e-6,1e-6,1,5)
    # solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    # mat_handler.save_to_vtk(blood_1D=True)
    # wss_solution = growth_handler.get_wss(True)

    # config.logger.log("##################### Adjusting half split remove #####################")  
    # my_tree = Tree().load_from_config(config)
    # mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    # mat_handler.load_from_json(True,True,True,True)
    # solver = MatrixSolver(config.logger,mat_handler)
    # growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)

    # pruned_ids = growth_handler.prune_vessel(1,vessel_dict)
    # mat_handler.reset_system()
    # my_tree.visualize_geometry()
    # solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    # mat_handler.save_to_vtk(blood_1D=True)
    # wss_solution = growth_handler.get_wss(True)

    config.logger.log("##################### Adjusting inlet up #####################")  
    growth_handler.adjust_raidus_up(3,vessel_dict,0.2,1e-6,10,5)
    
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.save_to_vtk(blood_1D=True)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    wss_solution = growth_handler.get_wss(True)
    
    config.remove_from_lock_file()

if __name__ == "__main__":
    main()



