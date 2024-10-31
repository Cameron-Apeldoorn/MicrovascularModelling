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

    def make_tree_baseline():
        my_tree = Tree()
        N0 = my_tree.add_inlet([0,2.5e-4,2.5e-4],0)
        N1 = my_tree.add_node([0.8e-4,2.5e-4,2.5e-4],1)
        N2 = my_tree.add_node([1.6e-4,2.5e-4,2.5e-4],2)
        N3 = my_tree.add_node([2.5e-4,2.5e-4,2.5e-4],3)
        N4 = my_tree.add_node([2.5e-4,1.6e-4,2.5e-4],4)
        N5 = my_tree.add_node([2.5e-4,0.8e-4,2.5e-4],5)
        N6 = my_tree.add_outlet([2.5e-4,0e-4,2.5e-4],6)
        N7 = my_tree.add_node([2.5e-4,2.5e-4,1.6e-4],7)
        N8 = my_tree.add_node([2.5e-4,2.5e-4,0.8e-4],8)
        N9 = my_tree.add_outlet([2.5e-4,2.5e-4,0e-4],9)

        S0 = my_tree.add_segment(N0,N1,0)
        S1 = my_tree.add_segment(N1,N2,1)
        S2 = my_tree.add_segment(N2,N3,2)
        S3 = my_tree.add_segment(N3,N4,3)
        S4 = my_tree.add_segment(N4,N5,4)
        S5 = my_tree.add_segment(N5,N6,5)
        S6 = my_tree.add_segment(N3,N7,6)
        S7 = my_tree.add_segment(N7,N8,7)
        S8 = my_tree.add_segment(N8,N9,8)

        my_tree.populate_junctions()
        return my_tree
    
    my_tree = make_tree_baseline()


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
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)
    
    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Baseline.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Cross Vessel Connection #####################")  
    my_tree.add_segment(1,4,9)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Cross_Vessel.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Single Vessel Split #####################")  
    my_tree = make_tree_baseline()
    my_tree.add_node([1.2e-4,1.2e-4,2.5e-4],10)
    my_tree.add_segment(1,10,9)
    my_tree.add_segment(10,2,10)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Split_Vessel.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Second Stage Split #####################")  
    my_tree = make_tree_baseline()
    my_tree.add_node([1.2e-4,1.2e-4,2.5e-4],10)
    my_tree.add_segment(1,10,9)
    my_tree.add_segment(10,2,10)
    my_tree.add_segment(10,4,11)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Second_Stage.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Outlet Bridge #####################")  
    my_tree = make_tree_baseline()
    my_tree.add_segment(4,8,9)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Outlet_Bridge.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Myriad Connections #####################")  
    my_tree = make_tree_baseline()
    my_tree.add_segment(2,8,9)
    my_tree.add_segment(1,4,10)
    my_tree.add_segment(5,7,11)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Myriad_Conenctions.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Inner Layer Center #####################")  
    my_tree = make_tree_baseline()
    my_tree.add_node([1.6e-4,1.6e-4,1.6e-4],10)
    my_tree.add_segment(2,10,9)
    my_tree.add_segment(10,4,10)
    my_tree.add_segment(10,7,11)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Inner_Center.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Outer Layer Center #####################")  
    my_tree = make_tree_baseline()
    my_tree.add_node([0.8e-4,0.8e-4,0.8e-4],10)
    my_tree.add_segment(1,10,9)
    my_tree.add_segment(10,5,10)
    my_tree.add_segment(10,8,11)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Outer_Center.vtk")
    visualizer.save_to_file([0])

    config.logger.log("##################### Double Layer Center #####################")  
    my_tree = make_tree_baseline()
    my_tree.add_node([0.8e-4,0.8e-4,0.8e-4],10)
    my_tree.add_segment(1,10,9)
    my_tree.add_segment(10,5,10)
    my_tree.add_segment(10,8,11)
    my_tree.add_node([1.6e-4,1.6e-4,1.6e-4],11)
    my_tree.add_segment(2,11,12)
    my_tree.add_segment(11,4,13)
    my_tree.add_segment(11,7,14)
    my_tree.reset_junctions()
    my_tree.populate_junctions()
    
    mat_handler = MatrixHandler(my_tree,tissue_handler.current_tissue(),getfem_handler_1D,getfem_handler_3D,config)
    solver = MatrixSolver(config.logger,mat_handler)
    growth_handler = GrowthHandler(my_tree, mat_handler, solver, tissue_handler.current_tissue(), config)
    solver.iterative_solve_fluid_1D(tolerance=1e-8, tolerance_h=1e-8, alpha=0.9, beta=0.7, max_iterations=100)
    visualizer.reset_visualizer()
    visualizer.load_settings_from_config(config)
    mat_handler.add_properties_to_visualizer(visualizer,True,True,False)

    wss_solution = growth_handler.get_wss()
    vessel_dict = {0:[0,1,2],1:[3,4,5],2:[6,7,8]}
    # vessel_dict = growth_handler.get_vessels_from_segments()
    growth_handler.calculate_wss_measure_for_specific_vessels(wss_solution,vessel_dict)

    visualizer.set_file_name("WSS_Behaviour_Test_Double_Center.vtk")
    visualizer.save_to_file([0])


if __name__ == "__main__":
    main()



