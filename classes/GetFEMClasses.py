from cmath import nan
from classes.ConfigClass import Logger
from classes.GeometryClasses import TissueHandler, Tree, Segment, Node, Junction, Tissue
import numpy as np
from scipy.special import logit, expit
from petsc4py import PETSc
from mpi4py import MPI
import getfem as gf
import gmsh
import pyvista as pyvista

from haemodynamics import BloodflowHelper

class GetFEMHandler1D(Tree):
    """
    A class used to handle the Fenics implementation for the generation of segment specific submatricies.

    ----------
    Class Attributes
    ----------
    None

    ----------
    Instance Attributes
    ----------
    pressure_inlet : int
        An integer stating the pressure boundary condition at the inlet

    pressure_outlet : int
        An integer stating the pressure boundary condition at the inlet

    haematocrit_inlet: int
        An integer stating the Haematocrit boundary condition at the inlet

    __OXYGEN_BOUNDARIES: ---
        --- stating the Oxygen boundary condition

    num_cells : int
        An integer defining the number of elements used to generate the submatrix for each segment    

    ----------
    Class Methods
    ----------  
    load_config(filename)
        Returns a class instance from file

    ----------
    Instance Methods
    ----------  
    build_1D_mesh(tree)
        Returns a 1D GetFEM Mesh object where each segment is represented by a region with ID matching the segment
        
    apply_im_and_fem_pv(self,mesh):
        Returns the mesh, integration measure and the pressure and velocity elements

    build_monolithic_vessel(my_tree, h_solution=None, output='Spmat', verbose=False)
        Returns the Matrix, forcing vector, finite elements, and mesh for the 1D haemodynamic problem (Pressure and Velocity)

    build_monolithic_haematocrit(my_tree,mesh1D,u_solution,h_solution=None, output="Spmat",verbose=False)
        Returns the Matrix, forcing vector, and finite elements for the 1D haematocrit problem (Haematocrit)
        
    build_monolithic_oxygen(my_tree,mesh1D,uv_solution,h_solution,o_solution=Nonde, output="Spmat,verbose=False)
        Returns the Matrix, forcing vector, and finite elements for the 1D oxygen problem (Oxygen)

    GetFEM_to_PETSc(SpMat)
        Returns the PETSc matrix equivalent to the input GetFEM format

    haemodynamic_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], h_solution_partial)
        Returns a segment specific submatrix and subvector for the haemodynamics (Pressure and Velocity)

    haematocrit_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], u_solution_partial)
        Returns a segment specific submatrix and subvector for the Haematocrit dynamics

    oxygen_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], h_solution_partial, u_solution_partial)
        Returns a segment specific submatrix and subvector for the Oxygen dymanics

    
    """

    def __init__(self, p_inlet, p_outlet, h_inlet, wall_hydraulic_conductivity, num_cells,\
        kappa1, solubility_O2, diffusivity_O2, half_saturation, hill_exponent, P_O2_in,\
            P_O2_out, beta_ov, logger):
        self.pressure_inlet = p_inlet * 133.32
        self.pressure_outlet = p_outlet * 133.32
        self.haematocrit_inlet = h_inlet
        self.wall_hydraulic_conductivity = wall_hydraulic_conductivity
        self.num_cells = num_cells
        self.kappa1 = kappa1
        self.solubility_O2 = solubility_O2
        self.diffusivity_O2 = diffusivity_O2
        self.half_saturation = half_saturation
        self.hill_exponent = hill_exponent
        self.P_O2_in = P_O2_in
        self.P_O2_out = P_O2_out
        self.beta_ov = beta_ov
        self.kappa2 = (solubility_O2 * half_saturation)**hill_exponent
        self.logger = logger

    @classmethod
    def load_config(cls, config):
        data = config.config_access["1D_CONDITIONS"]
        return cls(data["pressure_inlet"],data["pressure_outlet"],data["haematocrit_inlet"],\
            data["wall_hydraulic_conductivity"],data["num_cells"],data["kappa1"],data["solubility_O2"],\
                data["diffusivity_O2"],data["half_saturation"],data["hill_exponent"],data["P_O2_in"],data["P_O2_out"],\
                    data["beta_ov"],config.logger)

    def make_interval_with_gmsh(self, segment_id, tree):

        node_1_id = tree.segment_dict[segment_id].node_1_id
        node_2_id = tree.segment_dict[segment_id].node_2_id

        node_1_pos = tree.node_dict[node_1_id].location()
        node_2_pos = tree.node_dict[node_2_id].location()

        x1,y1,z1 = node_1_pos
        x2,y2,z2 = node_2_pos

        # Initialize Gmsh
        gmsh.initialize()

        # Create a new model
        model = gmsh.model
        model.add("Interval")

        # Add the interval geometry
        length = tree.length(segment_id)
        mesh_size = length / self.num_cells

        p1 = model.occ.addPoint(x1,y1,z1,mesh_size,1)
        p2 = model.occ.addPoint(x2,y2,z2,mesh_size,2)

        # Create the interval curve
        line = model.occ.addLine(p1,p2,3)

        # Define the mesh size
        # length = tree.length(segment_id)
        # mesh_size = length / self.num_cells
        # self.logger.log("length = ", length)
        # self.logger.log("mesh size = ", mesh_size)

        # model.mesh.setSize(gmsh.model.getEntities(0), mesh_size)

        # Generate the mesh
        model.occ.synchronize()

        model.add_physical_group(0,[p1],1)
        model.add_physical_group(0,[p2],2)

        model.add_physical_group(1,[line],3)

        model.mesh.generate(1)

        # Save the mesh to a file
        f_string = f"meshes/interval_{segment_id}.msh"
        gmsh.write(f_string)

        # Finalize GMSH
        gmsh.finalize()      

        return gf.Mesh("import","gmsh",f_string)

    def build_1D_mesh(self, tree, verbose=False):
        points_to_add = []
        pair_list = []
        node_point_ref = {}
        segment_point_num_ref = {}
        points = 0

        # Iterate through the nodes of the tree and make 1D points for them
        for keys in tree.node_dict.keys():
            location = tree.node_dict[keys].location()
            points_to_add.append(location)
            node_point_ref.update({keys:points})
            points += 1


        # Iterate through the segments of the tree and make connectivity maps
        for keys in tree.segment_dict.keys():
            node_1_id = tree.segment_dict[keys].node_1_id
            node_2_id = tree.segment_dict[keys].node_2_id

            # Generate pusedo nodes in order to increase the cell count in 1D
            # adjusting the connectivity as appropriate
            if self.num_cells > 1:
                first_pair = node_point_ref[node_1_id]
                node_1_pos = tree.node_dict[node_1_id].location()
                node_2_pos = tree.node_dict[node_2_id].location()

                base_cell_size = 1e-4
                adjusted_cell_size = base_cell_size / self.num_cells
                length = tree.length(keys)

                num_intervals = int(length // adjusted_cell_size)

                psuedo_points = np.linspace(node_1_pos,node_2_pos, num_intervals+1)[1:-1]
                if verbose:
                    self.logger.log(psuedo_points)

                for i in range(len(psuedo_points)):
                    points_to_add.append(psuedo_points[i])
                    pair_list.append([first_pair,points]) 
                    first_pair = points
                    points += 1

                pair_list.append([first_pair,node_point_ref[node_2_id]])
                segment_point_num_ref.update({keys:len(psuedo_points)+1})

            else:
                pair_list.append([node_1_id,node_2_id])

        points_to_add = np.transpose(points_to_add)
        pair_list = np.transpose(pair_list)

        if verbose:
            self.logger.log(points_to_add)
            self.logger.log(pair_list)

        mesh = gf.Mesh('ptND', points_to_add, pair_list)

        offset = 0
        for keys in tree.segment_dict.keys():
            first = True
            for i in range(segment_point_num_ref[keys]):
                convex_id = offset + i
                if first == True:
                    mesh.set_region(keys+1, convex_id)
                    first = False
                else:
                    mesh.set_region(keys+10000, convex_id)
                    mesh.region_merge(keys+1, keys+10000)
                    mesh.delete_region(keys+10000)
            offset += segment_point_num_ref[keys]

        if verbose:
            mesh.display()
            self.logger.log(mesh)
        mesh.save("mesh1D.txt")

        return mesh, node_point_ref

    def build_1D_mesh2(self, tree, verbose=True):
        # Of note is that regions are labeled such that each segment has region id = segment id + 1
        # Iterate through the segments of the tree
        points_to_add = []
        pair_list_master = []
        pair_count = 0
        node_point_ref = {}
        first_point = True
        for keys in tree.segment_dict.keys():
            # Retrieve the node positions
            node_1_id = tree.segment_dict[keys].node_1_id
            node_2_id = tree.segment_dict[keys].node_2_id

            node_1_pos = tree.node_dict[node_1_id].location()
            node_2_pos = tree.node_dict[node_2_id].location()

            # Generate the points to add to the mesh
            points_in_seg = np.linspace(node_1_pos,node_2_pos, self.num_cells+1)

            # Generate the convex connectivity information
            # THIS IS PROBLEMATIC AS IT ASSUMES SEGMENT DIRECTION
            pair_list_seg = []

            # correct for new incoming segments
            if not node_1_id in node_point_ref.keys() and not first_point:
                pair_count +=1

            for i in range(self.num_cells):
                pair = [pair_count, pair_count+1]
                pair_count += 1
                pair_list_seg.append(pair)

            # correct for new incoming segments
            if not node_1_id in node_point_ref.keys() and not first_point:
                pair_count -=1

            if node_1_id in node_point_ref.keys():
                pair_list_seg[0][0] = node_point_ref[node_1_id]
                points_in_seg = np.delete(points_in_seg,0,0)
            elif first_point:
                node_point_ref.update({node_1_id:pair_count-self.num_cells})
                first_point = False
                #self.logger.log(f"update ref {node_1_id} => {node_point_ref[node_1_id]} using routine 1")
            else:
                # correct for new incoming segments
                node_point_ref.update({node_1_id:pair_count-self.num_cells+1})
                pair_list_seg[0][0] = node_point_ref[node_1_id]
                #points_in_seg = np.delete(points_in_seg,0,0)
                #self.logger.log(f"update ref {node_1_id} => {node_point_ref[node_1_id]} using routine 1")

            if node_2_id in node_point_ref.keys():
                pair_list_seg[-1][1] = node_point_ref[node_2_id]
                points_in_seg = np.delete(points_in_seg,-1,0)
                
            else:
                node_point_ref.update({node_2_id:pair_count})
                #self.logger.log(f"update ref {node_2_id} => {node_point_ref[node_2_id]} using routine 2")

            points_to_add.extend(points_in_seg)
            pair_list_master.extend(pair_list_seg)

        points_to_add = np.transpose(points_to_add)
        pair_list_master = np.transpose(pair_list_master)

        self.logger.log(points_to_add)
        self.logger.log(pair_list_master)

        mesh = gf.Mesh('ptND', points_to_add, pair_list_master)

        if verbose:
            mesh.display()
            mesh.save("mesh1D.txt")

        for keys in tree.segment_dict.keys():
            first = True
            for i in range(self.num_cells):
                convex_id = keys*self.num_cells + i
                if first == True:
                    mesh.set_region(keys+1, convex_id)
                    first = False
                else:
                    mesh.set_region(keys+10000, convex_id)
                    mesh.region_merge(keys+1, keys+10000)
                    mesh.delete_region(keys+10000)
        
        if verbose:
            mesh.display()
            mesh.save("mesh1D.txt")
            self.logger.log(mesh)

        return mesh, node_point_ref

    def apply_im_and_fem_pv(self,mesh):
        mim = gf.MeshIm(mesh, gf.Integ('IM_GAUSS1D(6)'))  
        p_element = gf.MeshFem(mesh)
        p_element.set_fem(gf.Fem('FEM_PK(1,1)'))

        v_element_dict = {}
        
        for i in mesh.regions():
            temp_element = gf.MeshFem(mesh)
            convex_IDs = mesh.region(i)
            temp_element.set_fem(gf.Fem('FEM_PK(1,2)'), convex_IDs[0])
            v_element_dict.update({i:temp_element})

        return mim, p_element, v_element_dict

    @staticmethod
    def _count_dofs(p_element, v_element_dict):
        _p_dofs = p_element.nbdof()
        _u_dofs = 0
        for keys in v_element_dict.keys():
            _u_dofs += v_element_dict[keys].nbdof()

        dofs_in_vessel = _p_dofs + _u_dofs
        return dofs_in_vessel, _u_dofs

    @staticmethod
    def _count_offset(v_element_dict, key):
        _u_dofs = 0
        for keys in range(1,key+1):
            _u_dofs += v_element_dict[keys].nbdof()
        return _u_dofs

    def gf_solve(self,A,b):
        x = gf.linsolve_gmres(A,b)
        return x

    def build_monolithic_vessel(self, tree, h_solution=None, output="PETSc", verbose=False, mesh1D=None):
        if not (output == "PETSc" or output == "Spmat"):
            raise ValueError("Supported output strings are only 'PETSc' and 'Spmat'")

        gf.util_trace_level(level=1)

        if mesh1D is None:
            # Build the mesh for the vessels if necessary
            mesh1D, self.node_point_ref = self.build_1D_mesh(tree)
            # Define the integration method and elements on the mesh
            self.mim, self.p_element, self.v_element_dict = self.apply_im_and_fem_pv(mesh1D)
        # self.logger.log(self.p_element)
        
        
        #self.logger.log(mesh1D)
        # Construct the monolithic matrix system
        dof_total, u_tot = self._count_dofs(self.p_element, self.v_element_dict)
        self.u_tot = u_tot
        p_dofs = self.p_element.nbdof()
        Full_MAT = gf.Spmat("empty", dof_total, dof_total)
        Full_VEC = np.zeros(dof_total)
        x = np.zeros(dof_total)

        # Iterate through each segment to obtain its local self contribution
        shift = 0
        for keys in tree.segment_dict.keys():
            Mvvi, Dvvi = self._build_Mvvi_and_Dvvi(keys, tree, h_solution=h_solution)
            u_dofs = self.v_element_dict[keys+1].nbdof()

            # Add the Mvvi component to the monolithic matrix
            Full_MAT.add(range(shift,shift+u_dofs),range(shift,shift+u_dofs),Mvvi)
            # Add the Dvvi component to the monolithic matrix
            Full_MAT.add(range(shift,shift+u_dofs),range(u_tot,u_tot+p_dofs),-Dvvi)
            # Add the DvviT component to the monolithic matrix
            Dvvi.transpose()
            Full_MAT.add(range(u_tot,u_tot+p_dofs),range(shift,shift+u_dofs),Dvvi)
            
            shift += u_dofs
            
        self.inlet, self.outlet, self.junc = self._mark_junctions_in_mesh(mesh1D,tree,self.node_point_ref,verbose)
        
        Jvv_empty = gf.Spmat("empty", p_dofs, u_tot)
        Jvv = self._build_Jvv_contributions(tree,Jvv_empty,verbose)

        Full_MAT.add(range(u_tot,u_tot+p_dofs),range(0,u_tot), Jvv)
        Jvv.transpose()
        Full_MAT.add(range(0,u_tot),range(u_tot,u_tot+p_dofs), -Jvv)

        Bu_vector = np.zeros(u_tot)
        Bu_vector = self._build_boundary_contributions(tree,Bu_vector,verbose)

        Full_VEC[:u_tot] = Bu_vector

        px = np.empty(p_dofs)
        ux = np.empty(u_tot)   

        if verbose:
            self.logger.log(mesh1D)
            for key in self.v_element_dict.keys():
                self.logger.log(self.v_element_dict[key])

        if output == 'PETSc':
            b = self._Numpy_to_Petsc(Full_VEC)
            A = self._Spmat_to_Petsc(Full_MAT)
            return A, b, ux, px, mesh1D, x
        elif output == 'Spmat':
            return Full_MAT, Full_VEC, self.p_element, self.v_element_dict, mesh1D, x

    def _build_Mvvi_and_Dvvi(self, segment_id, tree, h_solution=None, verbose=False):
        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()
        lx, ly, lz = tree.get_tangent_versor(segment_id)


        if h_solution == None:
            h_solution = self.haematocrit_inlet
            mu_v = BloodflowHelper.pries_viscosity(h_solution, R*1e6) * 1e-3
        else:
            segment_solution = h_solution[segment_id+1]
            h_mean = np.mean(segment_solution)

            if h_mean >= 1:
                h_val = 0.9
            elif h_mean <= 0:
                h_val = 0.1
            else:
                h_val = h_mean

            mu_v = BloodflowHelper.pries_viscosity(h_val, R*1e6) * 1e-3

        if verbose:
            self.logger.log(f"Presumed solution:")
            self.logger.log(f"Segment {segment_id}")
            self.logger.log(f"Hval {h_mean}")
            self.logger.log(f"Viscosity {mu_v}")

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("p", self.p_element)
        model.add_fem_variable("u", self.v_element_dict[segment_id+1])

        scale_term = 8*(mu_v/(R*R)*area)

        model.add_initialized_data("radius", [R])
        model.add_initialized_data("area", [area])
        model.add_initialized_data("mu_v", [mu_v])
        model.add_initialized_data("alpha", [8])
        model.add_initialized_data("zero", [0])
        model.add_initialized_data("lx", [lx])
        model.add_initialized_data("ly", [ly])
        model.add_initialized_data("lz", [lz])

        Mvvi = gf.asm_mass_matrix(self.mim, self.v_element_dict[segment_id+1],self.v_element_dict[segment_id+1],segment_id+1)
        Mvvi.scale(scale_term)
        #self.logger.log(Mvvi)

        duTest_ds = "(Grad_Test_u(1).[lx,ly,lz](1)+Grad_Test_u(2).[lx,ly,lz](2)+Grad_Test_u(3).[lx,ly,lz](3))"
        pv_expression = f"area*p.{duTest_ds}"
        Dvvi = gf.asm_generic(self.mim, 2, pv_expression, segment_id+1, model, 'select_output', 'u','p')
        #self.logger.log(Dvvi)

        model.clear()

        return Mvvi, Dvvi

    
    def _mark_junctions_in_mesh(self, mesh1D, tree, node_point_ref, verbose=False):
        gf.util_trace_level(level=1)
        # outflow is from the junction out
        # inflow is into the junction
        #find the frist empty non-segment region id
        fer = tree.count_segments()+1
        
        nb_extrema = 0
        inflow_pids = {}
        outflow_pids = {}
        nb_junctions = 0
        junction_pids = {}
        nb_trivial = 0


        # iterate through convexes
        convex_ids = mesh1D.cvid()
        for cvid in convex_ids:
            # get the points associated with the convex
            p0 = mesh1D.pid_from_cvid(cvid)[0][0]
            p1 = mesh1D.pid_from_cvid(cvid)[0][1]

            # check p0 for junctions
            convexes_on_p0 = mesh1D.cvid_from_pid(p0, share=True)

            # presumed extrema
            if convexes_on_p0.size == 1:
                nb_extrema += 1
                # add the extrema as its own region
                mesh1D.set_region(fer, [cvid,1])
                # record the region associated with the extrema and the branch the convex is associated with
                for keys in tree.segment_dict.keys():
                    if cvid in mesh1D.region(keys+1)[0]:
                        branch_region = keys+1
                        break

                # Check if inflow or outflow
                node_for_pid = [k for k, v in node_point_ref.items() if v == p0][0]
                node_type = tree.node_dict[node_for_pid].node_type()

                if node_type == "Inlet":
                    inflow_pids.update({p0:[fer,branch_region]})
                    fer += 1
                elif node_type == "Outlet":
                    outflow_pids.update({p0:[fer,branch_region]})
                    fer += 1
                else:
                    raise ValueError("Geometry comprehension error, node at p0 identified as extrema not specified as inlet or outlet")
            # trivial inflow junction
            # elif convexes_on_p0.size == 2:
            #     # take no action
            #     break

            # non-trivial inflow junction
            elif convexes_on_p0.size == 3:
                if not p0 in junction_pids.keys():
                    nb_junctions += 1
                    # add the junction as its own region
                    mesh1D.set_region(fer, [cvid,1])
                    junction_pids.update({p0:{"region":fer, "branches":[]}})
                    fer += 1

                for keys in tree.segment_dict.keys():
                    if cvid in mesh1D.region(keys+1)[0]:
                        branch_region = keys+1
                        break
                
                junction_pids[p0]["branches"].append(-branch_region)


            convexes_on_p1 = mesh1D.cvid_from_pid(p1, share=True)

            if verbose:
                self.logger.log(f"Convexes on p1 = {convexes_on_p1.size}")
            # presumed outflow extrema
            if convexes_on_p1.size == 1:
                nb_extrema += 1
                # add the extrema as its own region
                mesh1D.set_region(fer, [cvid,0])
                # record the region associated with the extrema and the branch the convex is associated with
                for keys in tree.segment_dict.keys():
                    if cvid in mesh1D.region(keys+1)[0]:
                        branch_region = keys+1
                        break

                # Check if inflow or outflow
                node_for_pid = [k for k, v in node_point_ref.items() if v == p1][0]
                node_type = tree.node_dict[node_for_pid].node_type()

                if node_type == "Inlet":
                    inflow_pids.update({p1:[fer,branch_region]})
                    fer += 1
                elif node_type == "Outlet":
                    outflow_pids.update({p1:[fer,branch_region]})
                    fer += 1
                else:
                    raise ValueError("Geometry comprehension error, node at p1 identified as extrema not specified as inlet or outlet")

            # trivial outflow junction
            elif convexes_on_p1.size == 2:
                if verbose:
                    self.logger.log(f"Entering trivial junction")
                
                # find the first branch region in which the point appears
                for keys in tree.segment_dict.keys():
                    if cvid in mesh1D.region(keys+1)[0]:
                        first_branch_region = keys+1
                        break

                # check for triviality of convex
                cv1 = mesh1D.cvid_from_pid(p1, share=True)[0]
                cv2 = mesh1D.cvid_from_pid(p1, share=True)[1]

                if cvid == cv1:
                    first_cv = cv1
                    other_cv = cv2
                else:
                    first_cv = cv2
                    other_cv = cv1

                is_trivial = first_cv in mesh1D.region(first_branch_region) and other_cv not in mesh1D.region(first_branch_region)
                if verbose:
                    self.logger.log(f"PID = {p1}")
                    self.logger.log(f"First cv = {first_cv}, other cv = {other_cv}, trivial? = {is_trivial}")
                if is_trivial:
                    if not p1 in junction_pids.keys():
                        nb_trivial += 1
                        mesh1D.set_region(fer, [cvid,0])
                        for keys in tree.segment_dict.keys():
                            if other_cv in mesh1D.region(keys+1)[0]:
                                second_branch_region = keys+1
                                break

                        junction_pids.update({p1:{"region":fer, "branches":[first_branch_region,-second_branch_region]}})
                        fer += 1

                

            # non-trivial inflow junction
            elif convexes_on_p1.size == 3:
                if not p1 in junction_pids.keys():
                    nb_junctions += 1
                    # add the junction as its own region
                    mesh1D.set_region(fer, [cvid,0])
                    junction_pids.update({p1:{"region":fer, "branches":[]}})
                    fer += 1

                for keys in tree.segment_dict.keys():
                    if cvid in mesh1D.region(keys+1)[0]:
                        branch_region = keys+1
                        break
                
                junction_pids[p1]["branches"].append(branch_region)

        if verbose:
            self.logger.log("THIS IS THE JUNCTION AND EXTREMA MARKING INFORMATION")
            self.logger.log("Inflow pids =", inflow_pids)
            self.logger.log("Outflow pids =", outflow_pids)
            self.logger.log("Junction pids =", junction_pids)
            self.logger.log(mesh1D)

            self.logger.log("Region double check")
            for rid in mesh1D.regions():
                cvfid = mesh1D.region(rid)
                pids = mesh1D.pid_in_faces(cvfid)
                for pid in pids:
                    self.logger.log(f"Region {rid} contains Point {pid}")

        return inflow_pids, outflow_pids, junction_pids


    
    def _build_Jvv_contributions(self, tree, Mat, verbose=True):
        if verbose:
            self.logger.log(f"Applying junction contributions")
            Mat.display()
        # loop through all branches
        offset = 0
        for keys in tree.segment_dict.keys():
            area_i = tree.segment_dict[keys].area()
            # loop through all junctions
            for junc_ids in self.junc.keys():

                #self.logger.log(self.junc[junc_ids])

                model=gf.Model('real') # real or complex space.
                model.add_fem_variable("p", self.p_element)
                p_basis = gf.asm("generic", self.mim, 1, 'p', self.junc[junc_ids]["region"], model)
                #self.logger.log(p_basis)
                row = 0
                found = False

                while (not found) and (row < self.p_element.nbdof()):
                    found = (1.0 - p_basis[row] < 1e-6)
                    if not found:
                        row += 1

                # iterate through the branches associated with the junction
                for branch in self.junc[junc_ids]['branches']:
                    # limit the junction effects to the current branch
                    if abs(branch) == keys+1:
                        # branches which are -ve are outflow, branches which are +ve are inflow
                        # outflow is from the junction out
                        # inflow is into the junction
                        if branch < 0:
                            # outflow contributions
                            #col1 = (keys)*self.v_element_dict[keys+1].nbdof()
                            col = offset
                            if verbose:
                                self.logger.log(f"Row is: {row}")
                                self.logger.log(f"Col is: {col}")
                                self.logger.log(f"Applying outflow associated with junction: {junc_ids} Area is: {area_i}")
                            Mat.add(row, col, area_i)
                            
                        if branch > 0:
                            # inflow contributions
                            #col1 = (keys+1)*self.v_element_dict[keys+1].nbdof()-1
                            col = offset + self.v_element_dict[keys+1].nbdof()-1
                            if verbose:
                                self.logger.log(f"Row is: {row}")
                                self.logger.log(f"Col is: {col}")
                                self.logger.log(f"Applying outflow associated with junction: {junc_ids} Area is: {area_i}")
                            Mat.add(row, col, -area_i)
                
            offset += self.v_element_dict[keys+1].nbdof()


            if verbose:
                self.logger.log("")
        if verbose:
            self.logger.log(Mat)
        #self.logger.log(Mat)
        return Mat

    def _build_boundary_contributions(self, tree, Vec, verbose=False):
        # loop through all inlet boundaries
        for inlet_pid in self.inlet.keys():
            region = self.inlet[inlet_pid][0]
            if verbose:
                self.logger.log(f"inlet boundary reigon = {region}")

            branch = self.inlet[inlet_pid][1]
            area_i = tree.segment_dict[branch-1].area()
            inlet_pressure = self.pressure_inlet

            model=gf.Model('real') # real or complex space.
            model.add_fem_variable("u", self.v_element_dict[branch])
            model.add_initialized_data("flux_in", [inlet_pressure * area_i])

            cvfid = self.v_element_dict[branch].mesh().region(region)
            pid_in_face = self.v_element_dict[branch].mesh().pid_in_faces(cvfid)
            points_on_cvid = self.v_element_dict[branch].mesh().pid_in_cvids(cvfid[0])
            if verbose:
                self.logger.log(f"Inlet face = {self.v_element_dict[branch].mesh().region(region)[1]}")
                self.logger.log(f"PID on face = {pid_in_face}")
                self.logger.log(f"PID on CVID = {points_on_cvid}")

            condition = points_on_cvid[cvfid[1]] == pid_in_face
            if verbose:
                self.logger.log(f"Conditional = {condition[0]}")

            # Orientate the source term based on the presumed direction
            if self.v_element_dict[branch].mesh().region(region)[1] == 1:
                model.add_source_term_brick(self.mim, "u", "flux_in", region)
            elif self.v_element_dict[branch].mesh().region(region)[1] == 0:
                model.add_source_term_brick(self.mim, "u", "-flux_in", region)
            else:
                raise ValueError("Unexpected face in 1D boundary assignment")


            model.assembly("build_rhs")

            F_inlet_i = model.rhs()
            dof = self.v_element_dict[branch].nbdof()
            offset = self._count_offset(self.v_element_dict, branch-1)
            Vec[offset:offset+dof] += F_inlet_i

        # loop through all outlet boundaries
        for outlet_pid in self.outlet.keys():
            region = self.outlet[outlet_pid][0]
            if verbose:
                self.logger.log(f"outlet boundary reigon = {region}")

            branch = self.outlet[outlet_pid][1]
            area_i = tree.segment_dict[branch-1].area()
            outlet_pressure = self.pressure_outlet

            model=gf.Model('real') # real or complex space.
            model.add_fem_variable("u", self.v_element_dict[branch])
            model.add_initialized_data("flux_out", [outlet_pressure * area_i])


            # Orientate the source term based on the presumed direction
            if self.v_element_dict[branch].mesh().region(region)[1] == 1:
                model.add_source_term_brick(self.mim, "u", "flux_out", region)
            elif self.v_element_dict[branch].mesh().region(region)[1] == 0:
                model.add_source_term_brick(self.mim, "u", "-flux_out", region)
            else:
                raise ValueError("Unexpected face in 1D boundary assignment")

                    
            model.assembly("build_rhs")

            F_outlet_i = model.rhs()
            dof = self.v_element_dict[branch].nbdof()
            offset = self._count_offset(self.v_element_dict, branch-1)
            Vec[offset:offset+dof] += F_outlet_i

        return Vec

    def make_haematocrit_elements(self, tree, mesh1D):
        self.h_element_dict = {}
        for keys in tree.segment_dict.keys():
            temp_element = gf.MeshFem(mesh1D)
            convex_IDs = mesh1D.region(keys+1)
            temp_element.set_fem(gf.Fem('FEM_PK(1,1)'), convex_IDs[0])
            self.h_element_dict.update({keys+1:temp_element})

        return self.h_element_dict


    def build_monolithic_haematocrit(self, tree, mesh1D, u_solution=None, h_solution=None, output="PETSc", verbose = True):
        if not (output == "PETSc" or output == "Spmat"):
            raise ValueError("Supported output strings are only 'PETSc' and 'Spmat'")

        # Check if a u_solution was supplied
        if u_solution == None:
            raise ValueError("You must pass a velocity solution to this function")

        # Check if v_elements exist
        if type(self.v_element_dict) != dict:
            raise ValueError("This function can only be called after build_monolithic_vessel as it requires some internal components")
        
        # Create the h_elements if necessary
        if not hasattr(self, 'h_element_dict'):
            self.make_haematocrit_elements(tree, mesh1D)

        # check if h_solution was supplied and set it to initial is not
        if h_solution == None:
            h_solution = {}
            for keys in self.h_element_dict.keys():
                temp_h_sol_vec = np.full(self.h_element_dict[keys].nbdof(),self.haematocrit_inlet)
                h_solution.update({keys:temp_h_sol_vec})
        
        # Construct the monolithic matrix system
        h_tot_dofs = 0
        for keys in self.h_element_dict.keys():
            h_tot_dofs += self.h_element_dict[keys].nbdof()
        H_MAT = gf.Spmat("empty", h_tot_dofs, h_tot_dofs)
        H_VEC = np.zeros(h_tot_dofs)
        x = np.zeros(h_tot_dofs)

        # Iterate through each segment to obtain its local self contribution
        shift = 0
        for keys in tree.segment_dict.keys():
            uv_i_sol = u_solution[keys+1]
            Bhi = self._build_Bhi(keys, tree, u_solution=uv_i_sol)
            h_dofs = self.h_element_dict[keys+1].nbdof()

            # Add the Bhi component to the monolithic matrix
            H_MAT.add(range(shift,shift+h_dofs),range(shift,shift+h_dofs),-Bhi)
            
            shift += h_dofs
        
        Jh_empty = gf.Spmat("empty", h_tot_dofs, h_tot_dofs)
        Jh = self._build_Jh_contributions(tree,Jh_empty,u_solution,h_solution)

        H_MAT.add(range(0,h_tot_dofs),range(0,h_tot_dofs), Jh)
        Jh.transpose()
        H_MAT.add(range(0,h_tot_dofs),range(0,h_tot_dofs), -Jh)


        Fh_vector = np.zeros(h_tot_dofs)
        Oh_empty = gf.Spmat("empty", h_tot_dofs, h_tot_dofs)
        Oh, Fh_vector = self._build_h_boundary(tree,Oh_empty,Fh_vector,u_solution)

        H_MAT.add(range(0,h_tot_dofs),range(0,h_tot_dofs), Oh)
        H_VEC += Fh_vector

        hx = np.empty(h_tot_dofs)

        if output == 'PETSc':
            b = self._Numpy_to_Petsc(H_VEC)
            A = self._Spmat_to_Petsc(H_MAT)
            return A, b, hx, x
        elif output == 'Spmat':
            return H_MAT, H_VEC, self.h_element_dict, x

    def _build_Bhi(self, segment_id, tree, u_solution):
        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()
        lx, ly, lz = tree.get_tangent_versor(segment_id)

        # Establish the model and assign variables and data to the model
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("h", self.h_element_dict[segment_id+1])
        model.add_fem_variable("u", self.v_element_dict[segment_id+1])

        model.add_initialized_data("area", [area])
        model.add_initialized_data("lx", [lx])
        model.add_initialized_data("ly", [ly])
        model.add_initialized_data("lz", [lz])

        # Set the value of the u_element data to the calculated values 
        model.set_variable("u", u_solution)

        # Create the weak form representation of the problem
        dhTest_ds = "(Grad_Test_h(1).[lx,ly,lz](1)+Grad_Test_h(2).[lx,ly,lz](2)+Grad_Test_h(3).[lx,ly,lz](3))"
        uh_expression = f"area*u*h.{dhTest_ds}"

        Bhi = gf.asm_generic(self.mim, 2, uh_expression, segment_id+1, model, 'select_output', 'h','h')

        return Bhi

    def _build_Jh_contributions(self, tree, Mat, u_solution, h_solution, verbose=False):
        # loop through all branches
        if verbose:
            self.logger.log("Entering haematocrit junctions")
            self.logger.log(self.junc)
        frac_dict = {}
        offset = 0

        for keys in tree.segment_dict.keys():
            area_i = tree.segment_dict[keys].area()
            # loop through all junctions
            for junc_ids in self.junc.keys():
                model=gf.Model('real') # real or complex space.
                model.add_fem_variable("p", self.p_element)
                p_basis = gf.asm("generic", self.mim, 1, 'p', self.junc[junc_ids]["region"], model)
                #self.logger.log(p_basis)
                row = 0
                found = False

                while (not found) and (row < self.p_element.nbdof()):
                    found = (1.0 - p_basis[row] < 1e-6)
                    if not found:
                        row += 1

                # iterate through the branches associated with the junction
                inflow_branches = 0
                outflow_branches = 0
                inflow_keys = []
                outflow_keys = []
                for branch in self.junc[junc_ids]['branches']:
                    # Count inflow and outflow branches
                    # Presumed outflow
                    if branch < 0:
                        # if u_solution is negative then presumption is wrong
                        if np.mean(u_solution[np.abs(branch)]) > 0:
                            outflow_branches += 1
                            outflow_keys.append(np.abs(branch))
                        if np.mean(u_solution[np.abs(branch)]) < 0:
                            inflow_branches += 1
                            inflow_keys.append(np.abs(branch))
                    # Presumed inflow
                    if branch > 0:
                        # if u_solution is negative then presumption is wrong
                        if np.mean(u_solution[np.abs(branch)]) < 0:
                            outflow_branches += 1
                            outflow_keys.append(np.abs(branch))
                        if np.mean(u_solution[np.abs(branch)]) > 0:
                            inflow_branches += 1
                            inflow_keys.append(np.abs(branch))
                
                # determine the type of branch
                if inflow_branches == outflow_branches:
                    presumed_type = "trivial"
                elif outflow_branches > inflow_branches:
                    presumed_type = "bifurcation"
                    frac_a, frac_b = self._haematocrit_distribution_function(tree,u_solution,h_solution,inflow_keys[0],outflow_keys[0],outflow_keys[1])
                    frac_dict.update({outflow_keys[0]:frac_a})
                    frac_dict.update({outflow_keys[1]:frac_b})
                elif inflow_branches > outflow_branches:
                    presumed_type = "anastomosis"


                for branch in self.junc[junc_ids]['branches']:
                    if verbose:
                        self.logger.log(f"Iterating through branch: {branch}")
                    if presumed_type == "trivial" or presumed_type == "anastomosis":
                        

                        # limit the junction effects to the current branch
                        if abs(branch) == keys+1:
                            if verbose:
                                self.logger.log(f"Presumed type: {presumed_type}")
                                self.logger.log(f"Branch: {branch}")

                            # branches which are -ve are outflow, branches which are +ve are inflow
                            # outflow is from the junction out
                            # inflow is into the junction
                            if branch < 0:
                                # outflow contributions
                                col = offset
                                Mat.add(row, col, area_i*u_solution[np.abs(branch)][0])
                                if verbose:
                                    self.logger.log("code 1")
                                    self.logger.log(f"Row is: {row}")
                                    self.logger.log(f"Col is: {col}")
                                    self.logger.log(f"Applying outflow associated with junction: {junc_ids} Flux is: {area_i*u_solution[np.abs(branch)][0]}")
                            if branch > 0:
                                # inflow contributions
                                col = offset + self.h_element_dict[keys+1].nbdof()-1
                                Mat.add(row, col, -area_i*u_solution[np.abs(branch)][-1])
                                if verbose:
                                    self.logger.log("code 2")
                                    self.logger.log(f"Row is: {row}")
                                    self.logger.log(f"Col is: {col}")
                                    self.logger.log(f"Applying inflow associated with junction: {junc_ids} Flux is: {area_i*u_solution[np.abs(branch)][-1]}")

                    if presumed_type == "bifurcation":
                        # limit the junction effects to the current branch
                        if abs(branch) == keys+1:
                            if verbose:
                                self.logger.log(f"Presumed type: {presumed_type}")
                                self.logger.log(f"Branch: {branch}")
                            # branches which are -ve are outflow, branches which are +ve are inflow
                            # outflow is from the junction out
                            # inflow is into the junction
                            if branch < 0:
                                # outflow contributions
                                col = offset
                                Mat.add(row, col, area_i*u_solution[np.abs(branch)][0]*frac_dict[np.abs(branch)])
                                self.logger.log("added outflow")
                                if verbose:
                                    self.logger.log("code 3")
                                    self.logger.log(f"Row is: {row}")
                                    self.logger.log(f"Col is: {col}")
                                    self.logger.log(f"Applying outflow associated with junction: {junc_ids} Flux is: {area_i*u_solution[np.abs(branch)][0]}")
                            if branch > 0:
                                # inflow contributions
                                col = offset + self.h_element_dict[keys+1].nbdof()-1
                                Mat.add(row, (keys+1)*self.h_element_dict[keys+1].nbdof()-1, -area_i*u_solution[np.abs(branch)][-1])
                                self.logger.log("added inflow")
                                if verbose:
                                    self.logger.log("code 4")
                                    self.logger.log(f"Row is: {row}")
                                    self.logger.log(f"Col is: {col}")
                                    self.logger.log(f"Applying inflow associated with junction: {junc_ids} Flux is: {area_i*u_solution[np.abs(branch)][-1]}")

            offset += self.h_element_dict[keys+1].nbdof()
            if verbose:
                self.logger.log("")

        return Mat
    
    
    def _haematocrit_distribution_function(self, tree, u_solution, h_solution, seg_1, seg_2, seg_3, verbose=True):
        r_parent  = tree.segment_dict[seg_1-1].radius * 10**6
        r_alpha = tree.segment_dict[seg_2-1].radius * 10**6
        r_beta = tree.segment_dict[seg_3-1].radius * 10**6

        u_parent = u_solution[seg_1][-2]
        u_alpha = u_solution[seg_2][0]
        u_beta = u_solution[seg_3][0]
        
        H_parent = h_solution[seg_1][-2]

        scale_parent = (1-H_parent) / (2*r_parent)
        A = -13.29*((((2*r_alpha)**2 / (2*r_beta)**2) - 1) / (((2*r_alpha)**2 / (2*r_beta)**2) + 1) ) * scale_parent
        B = 1 + 6.98 * scale_parent
        X0 = 0.964 * scale_parent

        q_parent = tree.segment_dict[seg_1-1].area() * u_parent
        q_alpha = tree.segment_dict[seg_2-1].area() * u_alpha
        q_beta = tree.segment_dict[seg_3-1].area() * u_beta

        step_1 = (q_alpha/q_parent - X0) / (1 - 2*X0)
        step_2 = A + B * logit(step_1)
        step_3 = expit(step_2)

        frac_alpha = step_3 * q_parent / q_alpha
        frac_beta = (1-step_3) * q_parent / q_beta

        if verbose:
            self.logger.log(f"Frac A = {frac_alpha}")
            self.logger.log(f"Frac B = {frac_beta}")
        return frac_alpha, frac_beta


    def _build_h_boundary(self, tree, Mat, Vec, u_solution, verbose=False):
        # loop through all inlet boundaries
        for inlet_pid in self.inlet.keys():
            region = self.inlet[inlet_pid][0]
            if verbose:
                self.logger.log(f"inlet boundary reigon = {region}")

            branch = self.inlet[inlet_pid][1]
            area_i = tree.segment_dict[branch-1].area()

            model=gf.Model('real') # real or complex space.
            model.add_fem_variable("u", self.v_element_dict[branch])
            model.add_fem_variable("h", self.h_element_dict[branch])
            model.set_variable("u", u_solution[branch])
            model.add_initialized_data("area", [area_i])
            model.add_initialized_data("H_in", [self.haematocrit_inlet])

            cvfid = self.v_element_dict[branch].mesh().region(region)
            pid_in_face = self.v_element_dict[branch].mesh().pid_in_faces(cvfid)
            points_on_cvid = self.v_element_dict[branch].mesh().pid_in_cvids(cvfid[0])
            if verbose:
                self.logger.log(f"Inlet face = {self.v_element_dict[branch].mesh().region(region)[1]}")
                self.logger.log(f"PID on face = {pid_in_face}")
                self.logger.log(f"PID on CVID = {points_on_cvid}")

            condition = points_on_cvid[cvfid[1]] == pid_in_face
            if verbose:
                self.logger.log(f"Conditional = {condition[0]}")

            # Orientate the source term based on the presumed direction
            if self.v_element_dict[branch].mesh().region(region)[1] == 1:
                model.add_source_term_brick(self.mim, "h", "area*u*H_in", region)
            elif self.v_element_dict[branch].mesh().region(region)[1] == 0:
                model.add_source_term_brick(self.mim, "h", "-area*u*H_in", region)
            else:
                raise ValueError("Unexpected face in 1D boundary assignment")

            model.disable_variable("u")
            model.assembly("build_rhs")

            F_inlet_i = model.rhs()
            dof = self.h_element_dict[branch].nbdof()
            offset = self._count_offset(self.h_element_dict,branch-1)
            Vec[offset:offset+dof] += F_inlet_i

        # loop through all outlet boundaries
        for outlet_pid in self.outlet.keys():
            region = self.outlet[outlet_pid][0]
            if verbose:
                self.logger.log(f"outlet boundary reigon = {region}")

            branch = self.outlet[outlet_pid][1]
            area_i = tree.segment_dict[branch-1].area()

            model=gf.Model('real') # real or complex space.
            model.add_fem_variable("u", self.v_element_dict[branch])
            model.add_fem_variable("h", self.h_element_dict[branch])
            model.set_variable("u", u_solution[branch])
            model.add_initialized_data("area", [area_i])

            # Orientate the source term based on the presumed direction
            if self.v_element_dict[branch].mesh().region(region)[1] == 1:
                Oh_brick = model.add_nonlinear_term(self.mim, "-area*u*h.Test_h", region)
            elif self.v_element_dict[branch].mesh().region(region)[1] == 0:
                Oh_brick = model.add_nonlinear_term(self.mim, "area*u*h.Test_h", region)
            else:
                raise ValueError("Unexpected face in 1D boundary assignment")

            model.disable_variable("u")        
            model.assembly("build_matrix")

            Oh_i = model.tangent_matrix()
            dof = self.h_element_dict[branch].nbdof()
            offset = self._count_offset(self.h_element_dict,branch-1)
            Mat.add(range(offset,offset+dof),range(offset,offset+dof), Oh_i)

        return Mat, Vec

        
    def _monolithic_rearrange(self, mesh1D, tree, A, b):
        A = self._Spmat_to_Petsc(A)
        used_pid = []

        row_maker = []
        dof_total, u_tot = self._count_dofs(self.p_element, self.v_element_dict)
        for keys in tree.segment_dict.keys():
            u_dof_i = self.v_element_dict[keys+1].nbdof()
            sub_switcher = self._pair_swapper_odd_len(np.arange(u_dof_i*keys,u_dof_i*keys+u_dof_i, dtype=int))
            row_maker.extend(sub_switcher)
            p0_id = tree.segment_dict[keys].node_1_id
            if not p0_id in used_pid:
                used_pid.append(p0_id)
                p0_pos = tree.node_dict[p0_id].location()
                p0 = mesh1D.pid_from_coords(p0_pos)[0]
                row_maker.extend([u_tot+p0])

            p1_id = tree.segment_dict[keys].node_2_id
            if not p1_id in used_pid:
                used_pid.append(p1_id)
                p1_pos = tree.node_dict[p1_id].location()
                p1 = mesh1D.pid_from_coords(p1_pos)[0]
                row_maker.extend([u_tot+p1])

        #permute32 = row_maker.astype(np.int32)
        swap_is = PETSc.IS().createGeneral(row_maker)
        swapped_A = A.createSubMatrix(swap_is,swap_is)

        swapped_b = b[row_maker]
        swapped_b = self._Numpy_to_Petsc(swapped_b)

        return swapped_A, swapped_b

    def make_oxygen_elements(self, mesh1D):
        self.o_element = gf.MeshFem(mesh1D)
        self.o_element.set_fem(gf.Fem('FEM_PK(1,1)'))

        return self.o_element

    def build_monolithic_oxygen(self,tree,mesh1D,u_solution,h_solution,o_solution=None, output="Spmat",verbose=False):
        if not (output == "PETSc" or output == "Spmat"):
            raise ValueError("Supported output strings are only 'PETSc' and 'Spmat'")

        # Check if a u_solution was supplied
        if u_solution == None:
            raise ValueError("You must pass a velocity solution to this function")

        # Check if a h_solution was supplied
        if h_solution == None:
            raise ValueError("You must pass a haematocrit solution to this function")

        # Check if v_elements exist
        if type(self.v_element_dict) != dict:
            raise ValueError("This function can only be called after build_monolithic_vessel as it requires some internal components")

        # Check if h_elements exist
        if type(self.h_element_dict) != dict:
            raise ValueError("This function can only be called after build_monolithic_haematocrit as it requires some internal components")
        
        # Create the o_elements if necessary
        if not hasattr(self, 'o_elements'):
            self.make_oxygen_elements(mesh1D)

        # check if h_solution was supplied and set it to initial is not
        if o_solution is None:
            o_solution = np.zeros(self.o_element.nbdof())
        
        # Construct the monolithic matrix system
        o_dofs = self.o_element.nbdof()
        O_MAT = gf.Spmat("empty", o_dofs, o_dofs)
        O_VEC = np.zeros(o_dofs)
        x = np.zeros(o_dofs)

        # Iterate through each segment to obtain its local self contribution
        for keys in tree.segment_dict.keys():
            uv_i_sol = u_solution[keys+1]
            h_i_sol = h_solution[keys+1]
            Dovi = self._build_Dovi(tree, keys)
            Aovi = self._build_Aovi(tree, keys, uv_i_sol, h_i_sol, o_solution)

            # Add the Dovi and Aovi component to the monolithic matrix
            O_MAT.add(range(0,o_dofs),range(0,o_dofs),Dovi)
            O_MAT.add(range(0,o_dofs),range(0,o_dofs),Aovi)

        
        # Jo_empty = gf.Spmat("empty", o_dofs, o_dofs)
        # Jo = self._build_Jo_contributions(tree,Jo_empty,u_solution,h_solution,verbose)

        # O_MAT.add(range(0,o_dofs),range(0,o_dofs), Jo)
        # Jo.transpose()
        # O_MAT.add(range(0,o_dofs),range(0,o_dofs), -Jo)


        Fo_vector = np.zeros(o_dofs)
        Oo_empty = gf.Spmat("empty", o_dofs, o_dofs)
        Oo, Fo_vector, dirichlet_rows = self._build_o_boundary(tree,Oo_empty,Fo_vector,u_solution)

        O_MAT.add(range(0,o_dofs),range(0,o_dofs), Oo)
        O_VEC += Fo_vector

        # Apply dirichlet rows
        for rows in dirichlet_rows:
            O_MAT.clear(rows,range(0,o_dofs))
            O_MAT.add(rows,rows,1)
            if verbose:
                self.logger.log(f"Applied dirichlet condition to row: {rows}")

        ox = np.empty(o_dofs)

        if output == 'PETSc':
            b = self._Numpy_to_Petsc(O_VEC)
            A = self._Spmat_to_Petsc(O_MAT)
            return A, b, ox, x
        elif output == 'Spmat':
            return O_MAT, O_VEC, self.o_element, x

    def _build_Dovi(self, tree, segment_id):
        # Establish parameters specific to the oxygen system
        diffusivity_O2_v = self.diffusivity_O2

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", self.o_element)

        model.add_initialized_data("diffusivity_O2_v", diffusivity_O2_v)
        model.add_initialized_data("area",tree.segment_dict[segment_id].area())

        # expression = f"area*diffusivity_O2_v*Grad_o.Grad_Test_o"
        Dovi = model.add_linear_term(self.mim, "area*diffusivity_O2_v*Grad_o.Grad_Test_o", segment_id+1)

        model.assembly("build_matrix")
        Dov_mat = model.tangent_matrix()
        return Dov_mat

    def _build_Aovi(self, tree, segment_id, u_solution, h_solution, o_solution=None):
        # Establish parameters specific to the oxygen system
        kappa1 = self.kappa1
        solubility_O2 = self.solubility_O2
        hill_exponent = self.hill_exponent
        kappa2 = self.kappa2
        lx, ly, lz = tree.get_tangent_versor(segment_id)

        # Establish the model and assign variables and data to the model
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", self.o_element)
        model.add_fem_variable("u", self.v_element_dict[segment_id+1])
        model.add_fem_variable("h", self.h_element_dict[segment_id+1])
        model.add_fem_variable("O_k", self.o_element)

        model.add_initialized_data("radius", tree.segment_dict[segment_id].radius)
        model.add_initialized_data("area", tree.segment_dict[segment_id].area())
        model.add_initialized_data("kappa1", [kappa1])
        model.add_initialized_data("solubility_O2", [solubility_O2])
        model.add_initialized_data("hill_exponent", [hill_exponent])
        model.add_initialized_data("hill_minus", [hill_exponent-1])
        model.add_initialized_data("kappa2", [kappa2])
        model.add_initialized_data("one", [1])
        model.add_initialized_data("lx", [lx])
        model.add_initialized_data("ly", [ly])
        model.add_initialized_data("lz", [lz])

        model.set_variable("u", u_solution)
        model.set_variable("h", h_solution)
        model.set_variable("O_k", o_solution)

        mod_vel_string = "kappa1*h*((pow(O_k,hill_minus))/(pow(O_k,hill_exponent)+kappa2))"
        do_ds = "(Grad_o(1).[lx,ly,lz](1)+Grad_o(2).[lx,ly,lz](2)+Grad_o(3).[lx,ly,lz](3))"
        du_ds = "(Grad_u(1).[lx,ly,lz](1)+Grad_u(2).[lx,ly,lz](2)+Grad_u(3).[lx,ly,lz](3))"
        Aov1_string = f"area*u*(one+{mod_vel_string})*{do_ds}.Test_o"
        Aov2_string = f"area*{du_ds}*(one+{mod_vel_string})*o.Test_o"

        Aov1 = model.add_nonlinear_term(self.mim, Aov1_string,segment_id+1)
        Aov2 = model.add_nonlinear_term(self.mim, Aov2_string,segment_id+1)

        model.disable_variable("u")
        model.disable_variable("h")
        model.disable_variable("O_k")

        model.assembly("build_matrix")
        Aovi_mat = model.tangent_matrix()
        return Aovi_mat

    def _build_o_boundary(self, tree, Mat, Vec, u_solution, verbose=False):
        solubility_O2 = self.solubility_O2
        P_O2_in = self.P_O2_in
        C_O2_in = solubility_O2 * P_O2_in
        beta_ov = self.beta_ov
        P_O2_out = self.P_O2_out
        C_O2_out = solubility_O2 * P_O2_out
        dirichlet_rows = []
        
        # loop through all inlet boundaries
        for inlet_pid in self.inlet.keys():
            region = self.inlet[inlet_pid][0]
            if verbose:
                self.logger.log(f"inlet boundary reigon = {region}")

            branch = self.inlet[inlet_pid][1]
            area_i = tree.segment_dict[branch-1].area()

            model=gf.Model('real') # real or complex space.
            model.add_fem_variable("o", self.o_element)
            model.add_initialized_data("C_O2_in", [C_O2_in])
            model.add_initialized_data("C_O2_in2", [-C_O2_in])

            cvfid = self.v_element_dict[branch].mesh().region(region)
            pid_in_face = self.v_element_dict[branch].mesh().pid_in_faces(cvfid)
            points_on_cvid = self.v_element_dict[branch].mesh().pid_in_cvids(cvfid[0])
            if verbose:
                self.logger.log(f"Inlet face = {self.v_element_dict[branch].mesh().region(region)[1]}")
                self.logger.log(f"PID on face = {pid_in_face}")
                self.logger.log(f"PID on CVID = {points_on_cvid}")

            condition = points_on_cvid[cvfid[1]] == pid_in_face
            if verbose:
                self.logger.log(f"Conditional = {condition[0]}")

            # Orientate the source term based on the presumed direction
            if self.v_element_dict[branch].mesh().region(region)[1] == 1:
                model.add_Dirichlet_condition_with_simplification("o",region,"C_O2_in")
            elif self.v_element_dict[branch].mesh().region(region)[1] == 0:
                model.add_Dirichlet_condition_with_simplification("o",region,"C_O2_in2")
            else:
                raise ValueError("Unexpected face in 1D boundary assignment")

            model.assembly()

            F_inlet_i = model.rhs()
            Vec += F_inlet_i
            dirichlet_rows.append(np.nonzero(F_inlet_i))

        # loop through all outlet boundaries
        for outlet_pid in self.outlet.keys():
            region = self.outlet[outlet_pid][0]
            if verbose:
                self.logger.log(f"outlet boundary reigon = {region}")

            branch = self.outlet[outlet_pid][1]
            area_i = tree.segment_dict[branch-1].area()

            model=gf.Model('real') # real or complex space.
            model.add_fem_variable("o", self.o_element)
            model.add_initialized_data("area", [area_i])
            model.add_initialized_data("betav", [beta_ov])
            model.add_initialized_data("C_O2_out", [C_O2_out])

            # Orientate the source term based on the presumed direction
            if self.v_element_dict[branch].mesh().region(region)[1] == 1:
                Aov_beta = model.add_linear_term(self.mim, "-area*betav*o.Test_o", region)
                Fov_beta = model.add_source_term_brick(self.mim, "o", "-area*betav*C_O2_out", region)
            elif self.v_element_dict[branch].mesh().region(region)[1] == 0:
                Aov_beta = model.add_linear_term(self.mim, "area*betav*o.Test_o", region)
                Fov_beta = model.add_source_term_brick(self.mim, "o", "area*betav*C_O2_out", region)
            else:
                raise ValueError("Unexpected face in 1D boundary assignment")
       
            model.assembly()

            Aov_beta_i = model.tangent_matrix()
            Fov_beta_i = model.rhs()

            dof = self.o_element.nbdof()
            Mat.add(range(0,dof),range(0,dof), Aov_beta_i)
            Vec += Fov_beta_i

        return Mat, Vec, dirichlet_rows

    def haemodynamic_submatrix(self, segment_id, tree, h_solution=None, mesh=None, mat_handler_3D=None):
        IN = 1
        OUT = 2
        if mesh == None:
            #mesh = self.make_interval_with_gmsh(segment_id,tree)
            length = tree.length(segment_id)
            steps = self.num_cells
            step_size = length/steps

            # Create a mesh with one segment
            mesh = gf.Mesh('regular simplices', np.arange(0, length+step_size, step_size))

            # Set inlet and outlet boundaries
            fb1 = mesh.outer_faces_with_direction([-1.0], 0.01)
            fb2 = mesh.outer_faces_with_direction([1.0], 0.01)

            mesh.set_region(IN, fb1)
            mesh.set_region(OUT, fb2)

        v_element = gf.MeshFem(mesh)
        p_element = gf.MeshFem(mesh)

        inlet_pressure = self.pressure_inlet
        outlet_pressure = self.pressure_outlet
        #oncotic_gradient = self.oncotic_gradient * 133.32
        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()
        #mu_v = BloodflowHelper.pries_viscosity(h_solution, R*1e6) * 1e-3

        if h_solution == None:
            h_solution = 0.45
            mu_v = BloodflowHelper.pries_viscosity(h_solution, R*1e6) * 1e-3
        else:
            total = 0
            for cells in range(self.num_cells):
                if cells == 0:
                    total += (1/6) * (h_solution.x.array[0])
                    total += (1/6) * (h_solution.x.array[1])
                    total += (4/6) * (h_solution.x.array[2])
                else:
                    total += (1/6) * (h_solution.x.array[2*cells-1])
                    total += (1/6) * (h_solution.x.array[2*cells+1])
                    total += (4/6) * (h_solution.x.array[2*cells+2])

            average_H = total / self.num_cells
            mu_v = BloodflowHelper.pries_viscosity(average_H, R*1e6) * 1e-3

        # self.logger.log("Viscosity in section is:", mu_v)
        # Establish FEM variables
        k = 1
        v_element.set_fem(gf.Fem('FEM_PK(1,2)'))
        p_element.set_fem(gf.Fem('FEM_PK(1,1)'))

        # Establish mesh integration measure      
        mim = gf.MeshIm(mesh, gf.Integ('IM_GAUSS1D(2)'))  

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("p", p_element)
        model.add_fem_variable("u", v_element)

        model.add_initialized_data("radius", [R])
        model.add_initialized_data("area", [area])
        model.add_initialized_data("mu_v", [mu_v])
        model.add_initialized_data("alpha", [8])
        model.add_initialized_data("zero", [0])

        # Create the weak form representation of the problem
        uv = model.add_nonlinear_term(mim, "alpha*(mu_v/sqr(radius))*area*u.Test_u")
        pv = model.add_nonlinear_term(mim, "-area*p.Div_Test_u")
        uq = model.add_nonlinear_term(mim, "area*Div_u.Test_p")
        pq = model.add_linear_term(mim, "zero*p*Test_p")

        # Add Boundary Node effects
        if tree.node_dict[tree.segment_dict[segment_id].node_1_id].node_type() == 'Inlet':
            model.add_initialized_data("flux_in", [inlet_pressure * area])
            model.add_source_term_brick(mim, "u", "flux_in", IN)
            #bcp.append(bc_inlet)

        if tree.node_dict[tree.segment_dict[segment_id].node_2_id].node_type() == 'Outlet':
            model.add_initialized_data("flux_out", [outlet_pressure * area])
            model.add_source_term_brick(mim, "u", "-flux_out",OUT)
            #bcp.append(bc_inlet)

        # Extract the matrix representations
        model.assembly()
        # model.display()
        A = model.tangent_matrix()
        b = model.rhs()
        u_array = model.variable("u")
        p_array = model.variable("p")
        x = model.from_variables()
 
        b = self._swap_rhs_vars(b,p_array,u_array)
        b = self._rearrange_vec_poly(b,u_array,p_array)
        b = self._Numpy_to_Petsc(b)

        A = self._Spmat_to_Petsc(A)
        A = self._swap_lhs_vars(A,p_array,u_array)
        A = self._rearrange_mat_poly(A,u_array,p_array)

        ux = u_array
        px = p_array


        # A.view()
        # b.view()
        return A, b, ux, px, mesh, x

    def haematocrit_submatrix(self, segment_id, tree, u_results, mesh):
        IN = 1
        OUT = 2
        # Esablish the elements, function spaces, and functions for Haematocrit
        h_element = gf.MeshFem(mesh)
        h_element.set_fem(gf.Fem('FEM_PK(1,2)'))
        u_element = gf.MeshFem(mesh)
        u_element.set_fem(gf.Fem('FEM_PK(1,2)'))

        H_in = PETSc.ScalarType(self.haematocrit_inlet)
        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()

        # Establish mesh integration measure      
        mim = gf.MeshIm(mesh, gf.Integ('IM_GAUSS1D(2)'))  

        # Establish the model and assign variables and data to the model
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("h", h_element)
        model.add_fem_variable("u", u_element)

        model.add_initialized_data("radius", [R])
        model.add_initialized_data("area", [area])

        # Set the value of the u_element data to the calculated values 
        u_results_array = u_results.x.array
        u_results_array = self._pair_swapper_odd_len(u_results_array)
        model.set_variable("u", u_results_array)

        # Create the weak form representation of the problem
        Bh = model.add_nonlinear_term(mim, "-area*u*h.Grad_Test_h")
        # Bh = -inner(area * u_results * h, grad(h_prime)) * dx
        if tree.node_dict[tree.segment_dict[segment_id].node_2_id].node_type() == 'Outlet':
            Oh = model.add_nonlinear_term(mim, "area*u*h.Test_h", region=OUT)
            # Oh = inner(area * u_results[0] * h, h_prime) * ds(2)
            # Bh = Bh + Oh
            
        # Create the components of the Vector haematocrit calculation
        # Fh = inner(Constant(mesh, PETSc.ScalarType(0)), h_prime) * dx
        if tree.node_dict[tree.segment_dict[segment_id].node_1_id].node_type() == 'Inlet':
            model.add_initialized_data("H_in", [H_in])
            Fh = model.add_source_term_brick(mim, "h", "area*u*H_in", region=IN)
            # Fh += inner(area * u_results[0] * H_in, h_prime) * ds(1)

        # Extract the matrix representations
        model.disable_variable("u")
        model.assembly()
        # model.display()
        A_h = model.tangent_matrix()
        b_h = model.rhs()
        h_array = model.variable("h")
        x = model.from_variables()

        b_h = self._pair_swapper_odd_len(b_h)
        b_h = self._Numpy_to_Petsc(b_h)


        A_h = self._Spmat_to_Petsc(A_h)
        A_h = self._rearrange_mat_poly(A_h,h_array)

        hx = h_array

        return A_h, b_h, hx, x


    def oxygen_submatrix(self, segment_id, tree, u_results, h_results, mesh, o_old = None):
        IN = 1
        OUT = 2
        # Esablish the elements, function spaces, and functions for Oxygen
        h_element = gf.MeshFem(mesh)
        h_element.set_fem(gf.Fem('FEM_PK(1,2)'))
        u_element = gf.MeshFem(mesh)
        u_element.set_fem(gf.Fem('FEM_PK(1,2)'))
        o_element = gf.MeshFem(mesh)
        o_element.set_fem(gf.Fem('FEM_PK(1,1)'))
        o_results = gf.MeshFem(mesh)
        o_results.set_fem(gf.Fem('FEM_PK(1,1)'))

        # Establish parameters specific to the oxygen system
        diffusivity_O2_v = 2.18e-9
        kappa1 = 0.5
        solubility_O2 =3.1e-5
        half_saturation = 38
        hill_exponent = 3
        kappa2 = (solubility_O2 * half_saturation)**hill_exponent
        P_O2_in = 50
        C_O2_in = solubility_O2 * P_O2_in
        betav = 0
        P_O2_out = 35
        C_O2_out = solubility_O2 * P_O2_out
        R = tree.segment_dict[segment_id].radius
        area = tree.segment_dict[segment_id].area()

        # Establish mesh integration measure      
        mim = gf.MeshIm(mesh, gf.Integ('IM_GAUSS1D(2)'))  

        # Establish the model and assign variables and data to the model
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("h", h_element)
        model.add_fem_variable("u", u_element)
        model.add_fem_variable("o", o_element)
        model.add_fem_variable("O_k", o_results)

        model.add_initialized_data("radius", [R])
        model.add_initialized_data("area", [area])
        model.add_initialized_data("diffusivity_O2_v", [diffusivity_O2_v])
        model.add_initialized_data("kappa1", [kappa1])
        model.add_initialized_data("solubility_O2", [solubility_O2])
        model.add_initialized_data("hill_exponent", [hill_exponent])
        model.add_initialized_data("hill_minus", [hill_exponent-1])
        model.add_initialized_data("kappa2", [kappa2])
        model.add_initialized_data("C_O2_in", [C_O2_in])
        model.add_initialized_data("betav", [betav])
        model.add_initialized_data("C_O2_out", [C_O2_out])
        model.add_initialized_data("one", [1])

        # Set the results of the previous simulations as data
        u_results_array = u_results.x.array
        u_results_array = self._pair_swapper_odd_len(u_results_array)
        model.set_variable("u", u_results_array)

        h_results_array = h_results.x.array
        h_results_array = self._pair_swapper_odd_len(h_results_array)
        model.set_variable("h", h_results_array)

        if o_old == None:
            o_results_array = np.zeros(self.num_cells+1)
        else:
            o_results_array = o_old.x.array

        model.set_variable("O_k", o_results_array)

        mod_vel_string = "kappa1*h *((pow(O_k,hill_minus))/(pow(O_k,hill_exponent)+kappa2))"
        Aov1_string = f"area*u*(one+{mod_vel_string})*Grad_o.Test_o"
        Aov2_string = f"area*Grad_u*(one+{mod_vel_string})*o.Test_o"

        Dov = model.add_linear_term(mim, "area*diffusivity_O2_v*Grad_o.Grad_Test_o")
        Aov1 = model.add_nonlinear_term(mim, Aov1_string)
        Aov2 = model.add_nonlinear_term(mim, Aov2_string)

        if tree.node_dict[tree.segment_dict[segment_id].node_2_id].node_type() == 'Outlet':
            Aov_beta = model.add_linear_term(mim, "area*betav*o.Test_o", region=OUT)
            Fov_beta = model.add_source_term_brick(mim, "o", "area*betav*C_O2_out", region=OUT)

        if tree.node_dict[tree.segment_dict[segment_id].node_1_id].node_type() == 'Inlet':
            model.add_Dirichlet_condition_with_simplification("o",IN,"C_O2_in")

        # Extract the matrix representations
        model.disable_variable("h")
        model.disable_variable("u")
        model.disable_variable("O_k")
        model.assembly()

        A_o = model.tangent_matrix()
        b_o = model.rhs()
        o_array = model.variable("o")
        x = model.from_variables()

        # self.logger.log(A_o)
        # self.logger.log(b_o)
        # self.logger.log(o_array)
        # self.logger.log(x)

        b_o = self._Numpy_to_Petsc(b_o)


        A_o = self._Spmat_to_Petsc(A_o)

        ox = o_array

        return A_o, b_o, ox, x

    @staticmethod
    def _Spmat_to_Petsc(SpMat):
        m,n = SpMat.size()

        mat = PETSc.Mat().create(comm=MPI.COMM_WORLD)
        mat.setSizes(((None, m), (None, n)))
        mat.setType('seqaij')
        mat.setFromOptions()
        mat.setUp()

        for i in range(m):
            for j in range(n):
                mat.setValue(i,j, SpMat.full()[i,j])

        mat.assemble()
        return mat

    @staticmethod
    def _Numpy_to_Petsc(np_array):
        len = np_array.shape[0]

        vec = PETSc.Vec()
        vec.create()
        vec.setSizes(len)
        vec.setFromOptions()
        vec.set(0)
        vec.assemble()

        for i in range(len):
            vec.setValue(i, np_array[i])

        vec.assemble()
        return vec
    
    @staticmethod
    def _swap_rhs_vars(b,var1,var2):
        len_var1 = var1.shape[0]
        swapped_b = np.concatenate((b[len_var1:], b[:len_var1]))

        return swapped_b

    @staticmethod
    def _swap_lhs_vars(A,var1,var2):
        len_var1 = var1.shape[0]
        len_var2 = var2.shape[0]
        var1_rows_and_cols = np.arange(len_var1)
        var2_rows_and_cols = np.arange(len_var1,len_var1+len_var2)
        permute = np.concatenate((var2_rows_and_cols,var1_rows_and_cols))
        permute32 = permute.astype(np.int32)
        swap_is = PETSc.IS().createGeneral(permute32)
        swapped_A = A.createSubMatrix(swap_is,swap_is)

        return swapped_A

    def _rearrange_mat_poly(self,A,ux,px=None):
        if type(px) == type(None):
            px = np.array([])
        len_var1 = ux.shape[0]
        len_var2 = px.shape[0]
        var1_rows_and_cols = np.arange(len_var1)
        var1_rows_and_cols = self._pair_swapper_odd_len(var1_rows_and_cols)
        var2_rows_and_cols = np.arange(len_var1,len_var1+len_var2)
        permute = np.concatenate((var1_rows_and_cols,var2_rows_and_cols))
        permute32 = permute.astype(np.int32)
        swap_is = PETSc.IS().createGeneral(permute32)
        swapped_A = A.createSubMatrix(swap_is,swap_is)

        return swapped_A

    def _rearrange_vec_poly(self,b,ux,px):
        len_var1 = ux.shape[0]
        len_var2 = px.shape[0]
        var1_rows = np.arange(len_var1)
        var1_rows = self._pair_swapper_odd_len(var1_rows)
        var2_rows = np.arange(len_var1,len_var1+len_var2)
        permute = np.concatenate((var1_rows,var2_rows))
        swapped_b = b[permute]

        return swapped_b

    @staticmethod
    def _pair_swapper_odd_len(array):
        if len(array) % 2 == 0:
            raise ValueError("Array must have odd length")

        indices = np.arange(len(array))

        for idx in indices:
            if idx % 2 == 0 and idx != 0:
                temp_val = array[idx-1]
                array[idx-1] = array[idx]
                array[idx] = temp_val

        return array

    def __str__(self):
        return f"""
        1D Settings:
          Inlet Pressure: {self.pressure_inlet}
          Outlet Pressure: {self.pressure_outlet}
          Inlet Haematocrit: {self.haematocrit_inlet}
          Inlet Haematocrit: {self.wall_hydraulic_conductivity}
          Cells per segment: {self.num_cells}
        """ 

class GetFEMHandler3D(Tissue,Tree):
    """
    A class used to handle the Fenics implementation for the generation of segment specific submatricies.

    ----------
    Class Attributes
    ----------
    None

    ----------
    Instance Attributes
    ----------
    corner_1 : [int,int,int]
        An array of ints specifying the location of base corner of the 3D tissue mesh

    corner_2 : [int,int,int]
        An array of ints specifying the location of the opposite corner of the 3D tissue mesh

    num_cells : [int,int,int]
        An array of ints specifying the number of cells in each of the XYZ directions in the mesh

    pressure_boundary : int
        An integer stating the pressure boundary condition at the inlet  

    ----------
    Class Methods
    ----------  
    load_config(filename)
        Returns a class instance from file

    ----------
    Instance Methods
    ----------  
    haemodynamic_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], h_solution_partial)
        Returns a segment specific submatrix and subvector for the haemodynamics (Pressure and Velocity)

    haematocrit_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], u_solution_partial)
        Returns a segment specific submatrix and subvector for the Haematocrit dynamics

    oxygen_submatrix(segment, node_list[segment.node_1_id], node_list[segment.node_2_id], h_solution_partial, u_solution_partial)
        Returns a segment specific submatrix and subvector for the Oxygen dymanics

    """

    def __init__(self, distant_pressure, boundary_conductivity, tissue_hydraulic_conductivity, interstitial_viscosity, wall_hydraulic_conductivity, oncotic_gradient):
        self.distant_pressure = distant_pressure
        self.boundary_conductivity = boundary_conductivity
        self.tissue_hydraulic_conductivity = tissue_hydraulic_conductivity
        self.interstitial_viscosity = interstitial_viscosity
        self.wall_hydraulic_conductivity = wall_hydraulic_conductivity
        self.oncotic_gradient = oncotic_gradient

    @classmethod
    def load_config(cls, config):
        data = config.config_access["3D_CONDITIONS"]
        object = cls(data["distant_pressure"],data["boundary_conductivity"],data["tissue_hydraulic_conductivity"],data["interstitial_viscosity"],data["wall_hydraulic_conductivity"],data["oncotic_gradient"])
        object.tissue_diffusion_coefficient_O2 = data["tissue_diffusion_coefficient_O2"]
        object.consumption_rate_O2 = data["consumption_rate_O2"]
        object.michaelis_menten_constant = data["michaelis_menten_constant"]
        object.tissue_solubility_O2 = data["tissue_solubility_O2"]
        object.beta_ot = data["beta_ot"]
        object.far_field_O2 = data["far_field_O2"]
        object.wall_O2_permeability = data["wall_O2_permeability"]
        object.O2_reflection = data["O2_reflection"]
        object.logger = config.logger
        return object

    @staticmethod
    def _make_mesh(tissue, cylinder = False, mesh_name="tissue.msh",rotation=False):
        if cylinder:
            mo = gf.MesherObject('cylinder', [5,5,0], [0,0,1], [10], [5])
            h = 10/tissue.num_cells[2]
            mesh3D = gf.Mesh('generate', mo, h, 2)

            # Define the scaling factors for each coordinate axis
            scale_x = 1e-5
            scale_y = 1e-5
            scale_z = 1e-5

            # Get the mesh vertices
            vertices = mesh3D.pts()

            # Scale the vertices
            vertices[0,:] *= scale_x
            vertices[1,:] *= scale_y
            vertices[2,:] *= scale_z

            # Update the mesh vertices
            mesh3D.set_pts(vertices)

            mesh3D.save(mesh_name)
        else:
            bottom_corner = tissue.bottom_corner()
            top_corner = tissue.top_corner()

            x0,y0,z0 = bottom_corner
            x1,y1,z1 = top_corner

            #position test
            x0 = x0
            x1 = x1

            nx,ny,nz = tissue.num_cells

            mesh3D = gf.Mesh("regular simplices", np.arange(x0,x1+(x1-x0)/nx,(x1-x0)/nx), np.arange(y0,y1+(y1-y0)/ny,(y1-y0)/ny), np.arange(z0,z1+(z1-z0)/nz,(z1-z0)/nz))
            mesh3D.save(mesh_name)

            if rotation:
                rotation_angle = 3* np.pi / 2# 90 degrees
                c = np.cos(rotation_angle)
                s = np.sin(rotation_angle)
                rotation_matrix = np.array([[c, 0, s],
                                            [0, 1, 0],
                                            [-s, 0, c]])

                translation_vector = np.array([x1/2,y1/2,z1/2])

                # translate the matrix to be centred on the origin
                mesh3D.translate(-translation_vector)
                # rotate the matrix around the y axis
                mesh3D.transform(rotation_matrix)
                # move the matrix back off the origin
                mesh3D.translate(translation_vector)
                mesh3D.save(mesh_name)

        return mesh3D

    @staticmethod
    def make_cylinder(cell_number):
        # Initialize Gmsh
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)

        # Create a new model
        gmsh.model.add("cylinder")

        # Define parameters
        radius = 5e-5
        height = 10e-5
        center = 5e-5
        side_number = 40
        cell_size = height / cell_number

        # Generate circle points
        angles = np.linspace(0, 2 * np.pi, side_number, endpoint=False)
        x = radius * np.cos(angles) + center
        y = radius * np.sin(angles) + center

        # Add points to the model
        points = [gmsh.model.geo.addPoint(x[i], y[i], 0) for i in range(side_number)]

        # Add lines to form the circular loop
        lines = [gmsh.model.geo.addLine(points[i], points[(i + 1) % side_number]) for i in range(side_number)]

        # Create the curve loop and surface
        curve_loop = gmsh.model.geo.addCurveLoop(lines)
        surface = gmsh.model.geo.addPlaneSurface([curve_loop])
        gmsh.model.geo.synchronize()

        # Make Spoke like structure
        p0 = gmsh.model.geo.addPoint(center, center, 0)
        lines2 = [gmsh.model.geo.addLine(p0, points[i]) for i in range(side_number)]
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.embed(1, lines2, 2, surface)

        # Extrude the surface to create the 3D cylinder
        gmsh.model.geo.extrude([(2, surface)], 0, 0, height, numElements=[50], recombine=False)

        # Set mesh size on the curved surface
        gmsh.model.geo.synchronize()

        field_radius = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(field_radius, "F", "sqrt((x-5e-5)^2 + (y-5e-5)^2)")

        # Set the mesh field as a background mesh
        resolution = cell_size
        threshold = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold, "IField", field_radius)
        gmsh.model.mesh.field.setNumber(threshold, "LcMin", resolution)
        gmsh.model.mesh.field.setNumber(threshold, "LcMax", 25*resolution)
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.1*radius)
        gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.5*radius)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

        gmsh.model.geo.synchronize()
        gmsh.option.setNumber("Mesh.RecombineAll", 0)

        # Generate the mesh
        gmsh.model.mesh.generate(3)

        # Save the mesh to a file
        gmsh.write("structured.msh")

        # Finalize Gmsh
        gmsh.finalize()

        # Suppress getfem text outputs
        gf.util_trace_level(level=0)
        gf.util_warning_level(0)
        mesh = gf.Mesh('import', "gmsh", "structured.msh")
        mesh.save("structured2.msh")

    def make_haemodynamic_elements(self,mesh=None,mesh3D=None):
        if mesh3D is None:
            mesh3D = gf.Mesh('load', mesh)

        # Establish FEM variables
        self.v_element = gf.MeshFem(mesh3D,3)
        self.p_element = gf.MeshFem(mesh3D,1)

        self.v_element.set_fem(gf.Fem('FEM_RT0(3)'))
        self.p_element.set_fem(gf.Fem('FEM_PK_DISCONTINUOUS(3,0)'))

        # Establish mesh integration measure      
        self.mim = gf.MeshIm(mesh3D, gf.Integ('IM_TETRAHEDRON(8)'))  

        return self.p_element,self.v_element,self.mim, mesh3D


    def build_monolithic_tissue(self, tree=None, tissue=None, new_mesh=False, mesh="tissue.msh", boundary="ROBIN", p_data=None, cylinder_test=False, verbose=False):
        if not (boundary == "ROBIN" or boundary == "DIR"):
            raise ValueError("Supported boundary strings are only 'ROBIN' and 'DIR'")
        
        # Suppress getfem text outputs
        gf.util_trace_level(level=1)
        # Make/Import mesh
        if new_mesh:
            if verbose:
                self.logger.log("Building new mesh")
            mesh3D = self._make_mesh(tissue,cylinder_test,mesh)    
        else:
            if verbose:
                self.logger.log("Loading Mesh...")
            mesh3D = gf.Mesh('load', mesh)

        if cylinder_test:
            tol = 1e-8
            boundary_region_bottom = mesh3D.outer_faces_with_direction([0, 0, -1], tol)
            boundary_region_top = mesh3D.outer_faces_with_direction([0, 0, 1], tol)
            boundary_region_side = mesh3D.outer_faces_with_direction([1, 0, 0], tol) + \
                                mesh3D.outer_faces_with_direction([-1, 0, 0], tol)

            mesh3D.set_region(1,boundary_region_side)
            mesh3D.set_region(2,boundary_region_top)
            mesh3D.set_region(3,boundary_region_bottom)
            tissue_boundaries = [1,2,3]
        else:
            # get face boundaries of the tissue
            cvfid1 = mesh3D.outer_faces_with_direction([0,0,-1],1)
            cvfid2 = mesh3D.outer_faces_with_direction([0,0,1],1)
            cvfid3 = mesh3D.outer_faces_with_direction([0,-1,0],1)
            cvfid4 = mesh3D.outer_faces_with_direction([0,1,0],1)
            cvfid5 = mesh3D.outer_faces_with_direction([-1,0,0],1)
            cvfid6 = mesh3D.outer_faces_with_direction([1,0,0],1)

            BOTTOM = mesh3D.set_region(1,cvfid1)
            TOP = mesh3D.set_region(2,cvfid2)
            LEFT = mesh3D.set_region(3,cvfid3)
            RIGHT = mesh3D.set_region(4,cvfid4)
            BACK = mesh3D.set_region(5,cvfid5)
            FRONT = mesh3D.set_region(6,cvfid6)
            
            tissue_boundaries = [1,2,3,4,5,6]
        # self.logger.log(mesh3D)

        self.make_haemodynamic_elements(mesh3D=mesh3D)

        ut_dofs = self.v_element.nbdof()
        pt_dofs = self.p_element.nbdof()
        dof_total = ut_dofs + pt_dofs


        Full_MAT = gf.Spmat("empty", dof_total, dof_total)
        Full_VEC = np.zeros(dof_total)

        Mtt = self._build_Mtt()
        Dtt = self._build_Dtt()

        Full_MAT.add(range(0,ut_dofs),range(0,ut_dofs), Mtt)

        Full_MAT.add(range(0,ut_dofs),range(ut_dofs,ut_dofs+pt_dofs), -Dtt)
        Dtt.transpose()
        Full_MAT.add(range(ut_dofs,ut_dofs+pt_dofs),range(0,ut_dofs),Dtt)

        if boundary == "ROBIN":
            Mtt_aug, RHS = self._build_tissue_bc_robin(p_data, tissue_boundaries, cylinder_test)
            Full_MAT.add(range(0,ut_dofs),range(0,ut_dofs), Mtt_aug)
            Full_VEC[:ut_dofs] = RHS
        if boundary == "DIR":
            RHS = self._build_tissue_bc_dir(tissue_boundaries,cylinder_test)
            Full_VEC[:ut_dofs] = RHS

        # if cylinder_test:
        #     identity = gf.Spmat("identity", 1)

        #     mask = np.abs(Full_VEC[:ut_dofs]) > 1e-6
        #     pos = np.where(mask)[0]

        #     Full_MAT.clear(pos, range(0, ut_dofs))
        #     Full_MAT.add(pos, pos, identity)
        #     Full_VEC[pos] = 0

        return Full_MAT, Full_VEC, self.mim, self.p_element, self.v_element, mesh3D#A, b, ux, px, domain, x, offset

    def _build_Mtt(self):
        scale_term = self.interstitial_viscosity/self.tissue_hydraulic_conductivity
        Mtt = gf.asm_mass_matrix(self.mim, self.v_element, self.v_element)
        Mtt.scale(scale_term)
        #Mtt.display()
        
        return Mtt

    def _build_Dtt(self):
        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("p", self.p_element)
        model.add_fem_variable("u", self.v_element)

        pv_expression = "p.Div_Test_u"
        Dtt = gf.asm_generic(self.mim, 2, pv_expression, -1, model, 'select_output', 'u','p')
        #Dtt.display()

        return Dtt

    def _build_tissue_bc_dir(self, tissue_boundaries,cylinder_test=False):
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("u", self.v_element)

        for boundary in tissue_boundaries:
            val = self.distant_pressure*133.32

            p_string = f"p_{boundary}"
            model.add_initialized_data(p_string, [val])
            source_string = f"-{p_string}.(Test_u.Normal)"
            model.add_source_term(self.mim, source_string, boundary)

        model.assembly("build_rhs")
        RHS = model.rhs()
        #self.logger.log(RHS.size)
        return RHS

    def _build_tissue_bc_robin(self, p_data, tissue_boundaries,cylinder_test=False):
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("u", self.v_element)
        model.add_fem_variable("p_t", self.p_element)

        # assign the p_data to the p_t variable
        if p_data is None:
            p_shape = model.variable("p_t")
            p_data = np.full_like(p_shape,1e-6)

        model.set_variable("p_t", p_data)

        #beta = 2.22e-6
        beta = self.boundary_conductivity
        model.add_initialized_data("beta", [beta])

        if cylinder_test:
            model.add_initialized_data("beta2", [beta*1e-6])

        for boundary in tissue_boundaries:
            val = self.distant_pressure*133.32

            p_string = f"p_{boundary}"
            model.add_initialized_data(p_string, [val])

            if cylinder_test and boundary != 1:
                source_string = f"-{p_string}.(Test_u.Normal)"
                model.add_source_term(self.mim, source_string, boundary)
                model.add_source_term(self.mim, "p_t.(Test_u.Normal)", boundary)
                model.add_nonlinear_term(self.mim, "(1/beta2)*(u.Normal).(Test_u.Normal)", boundary)
            else:
                source_string = f"-{p_string}.(Test_u.Normal)"
                model.add_source_term(self.mim, source_string, boundary)
                model.add_source_term(self.mim, "p_t.(Test_u.Normal)", boundary)
                model.add_nonlinear_term(self.mim, "(1/beta)*(u.Normal).(Test_u.Normal)", boundary)

        model.disable_variable("p_t")
        model.assembly()
        Mtt_aug = model.tangent_matrix()
        RHS = model.rhs()
        #self.logger.log(RHS.size)
        return Mtt_aug, RHS

    def make_oxygen_elements(self,mesh3D):
        self.o_element = gf.MeshFem(mesh3D,1)
        self.o_element.set_fem(gf.Fem('FEM_PK(3,1)'))

        return self.o_element

    def build_monolithic_oxygen_tissue(self, mesh3D, u_solution=None, o_solution=None, cylinder_test=False, verbose=False):
        # Check if a u_solution was supplied
        if u_solution is None:
            raise ValueError("You must pass a velocity solution to this function")

        # Check if a velocity elements have been established
        if not hasattr(self, 'v_element'):
            raise ValueError("You must run GetFEMHandler3D.build_monolithic_tissue() before this function will operate properly")
        
        # Suppress getfem text outputs
        gf.util_trace_level(level=1)

        if cylinder_test:
            tol = 1e-8
            boundary_region_bottom = mesh3D.outer_faces_with_direction([0, 0, -1], tol)
            boundary_region_top = mesh3D.outer_faces_with_direction([0, 0, 1], tol)
            boundary_region_all = mesh3D.outer_faces()

            mesh3D.set_region(1,boundary_region_all)
            mesh3D.set_region(2,boundary_region_top)
            mesh3D.set_region(3,boundary_region_bottom)

            # remove the top and bottom from region 1 to get the sides
            mesh3D.region_subtract(1,2)
            mesh3D.region_subtract(1,3)

            tissue_boundaries = [1,2,3]
        else:
            # get face boundaries of the tissue
            cvfid1 = mesh3D.outer_faces_with_direction([0,0,-1],1)
            cvfid2 = mesh3D.outer_faces_with_direction([0,0,1],1)
            cvfid3 = mesh3D.outer_faces_with_direction([0,-1,0],1)
            cvfid4 = mesh3D.outer_faces_with_direction([0,1,0],1)
            cvfid5 = mesh3D.outer_faces_with_direction([-1,0,0],1)
            cvfid6 = mesh3D.outer_faces_with_direction([1,0,0],1)

            BOTTOM = mesh3D.set_region(1,cvfid1)
            TOP = mesh3D.set_region(2,cvfid2)
            LEFT = mesh3D.set_region(3,cvfid3)
            RIGHT = mesh3D.set_region(4,cvfid4)
            BACK = mesh3D.set_region(5,cvfid5)
            FRONT = mesh3D.set_region(6,cvfid6)
            
            tissue_boundaries = [1,2,3,4,5,6]

        self.make_oxygen_elements(mesh3D)

        dof_total = self.o_element.nbdof()

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", self.o_element)
        # Create placeholder for o_solution in the tissue
        if o_solution is None:
            o_shape = model.variable("o")
            o_solution = np.zeros_like(o_shape)

        Full_MAT = gf.Spmat("empty", dof_total, dof_total)
        Full_VEC = np.zeros(dof_total)

        Dot = self._build_Dot()
        Aot = self._build_Aot(u_solution)
        Rot = self._build_Rot(o_solution)

        Full_MAT.add(range(0,dof_total),range(0,dof_total), Dot)
        # Full_MAT.add(range(0,dof_total),range(0,dof_total), Aot)
        Full_MAT.add(range(0,dof_total),range(0,dof_total), Rot)

        Dot_aug, RHS = self._build_oxygen_bc_robin(tissue_boundaries)
        Full_MAT.add(range(0,dof_total),range(0,dof_total), Dot_aug)
        Full_VEC += RHS

        # if cylinder_test:
        #     identity = gf.Spmat("identity", 1)

        #     mask = np.abs(Full_VEC[:ut_dofs]) > 1e-6
        #     pos = np.where(mask)[0]

        #     Full_MAT.clear(pos, range(0, ut_dofs))
        #     Full_MAT.add(pos, pos, identity)
        #     Full_VEC[pos] = 0

        return Full_MAT, Full_VEC, self.mim, self.o_element

    def _build_Dot(self):
        scale_term = self.tissue_diffusion_coefficient_O2
        dof_total = self.o_element.nbdof()
        scale = np.ones(dof_total)
        scale = scale*scale_term
        Dot = gf.asm_laplacian(self.mim, self.o_element, self.o_element, scale)
        
        # Dot = gf.asm_mass_matrix(self.mim, self.o_element, self.o_element)
        # Dot.scale(scale_term)

        return Dot

    def _build_Aot(self, u_solution):
        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", self.o_element)
        model.add_fem_variable("u", self.v_element)

        model.set_variable("u", u_solution)

        Aot1 = model.add_nonlinear_term(self.mim, "u.Grad_o.Test_o")
        Aot2 = model.add_nonlinear_term(self.mim, "Div_u*o.Test_o")

        model.disable_variable("u")
        model.assembly("build_matrix")
        Aot = model.tangent_matrix()

        return Aot

    def _build_Rot(self, o_solution):
        KM = self.tissue_solubility_O2*self.michaelis_menten_constant

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", self.o_element)
        model.add_fem_variable("O_k", self.o_element)

        #o_solution[o_solution < 0] = 0
        model.set_variable("O_k", o_solution)

        model.add_initialized_data("M0", [self.consumption_rate_O2])
        model.add_initialized_data("KM", [KM])

        consumption_string = "((M0)/(O_k+KM))"
        Rot = model.add_nonlinear_term(self.mim, f"{consumption_string}*o.Test_o")

        model.disable_variable("O_k")
        model.assembly("build_matrix")
        Rot = model.tangent_matrix()

        return Rot

    def _build_oxygen_bc_robin(self, tissue_boundaries, test=False):
        beta_ot = self.beta_ot
        beta_ot = 1e-6
        cot = self.far_field_O2

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", self.o_element)

        model.add_initialized_data("beta_ot", [beta_ot])
        model.add_initialized_data("cot", [cot])

        model.add_initialized_data("override_beta", [1e-6])
        model.add_initialized_data("override_cot", [-100])
        model.add_initialized_data("override_cot2", [100])

        for boundary in tissue_boundaries:
            if boundary == 3 and test:
                model.add_source_term(self.mim, "-override_beta*override_cot.Test_o", boundary)
                model.add_linear_term(self.mim, "override_beta*o.Test_o", boundary)
            elif boundary == 4 and test:
                model.add_source_term(self.mim, "-override_beta*override_cot2.Test_o", boundary)
                model.add_linear_term(self.mim, "override_beta*o.Test_o", boundary)
            else:
                model.add_source_term(self.mim, "-beta_ot*cot.Test_o", boundary)
                model.add_linear_term(self.mim, "beta_ot*o.Test_o", boundary)

        model.assembly()
        LHS = model.tangent_matrix()
        RHS = model.rhs()

        return LHS, RHS

    def _build_auxillary_matricies(self, mesh1D, pv, pt, tree, tissue, verbose=False):
        pv_dofs = pv.nbdof()
        pt_dofs = pt.nbdof()

        gf.util_warning_level(level= 1)

        # build the interpolation matrix projecting:  pt -> pv
        Mlin = gf.asm_interpolation_matrix(pt, pv)

        # preallocate the interpolation matrix projecting:  pt -> cylinder projection of pv
        Mbar = gf.Spmat("empty", pv_dofs, pt_dofs)

        #define the number of discretisation point for 3D-1D interpolation
        N_int = 50

        # iterate through all points associated with all convexes
        i = 0
        """ point_vectors = {}
        # Possible problem with bifuractions, different radii and numbering for determining projected circle.
        while i < pv_dofs:
            for keys in tree.segment_dict.keys():
                convexes_in_branch = mesh1D.region(keys+1)[0]
                # self.logger.log(f"convexes = {convexes_in_branch}")
                # self.logger.log(f"pids in region = {mesh1D.pid_in_regions(keys+1)}")

                for cvid in convexes_in_branch:
                    # get the points associated with the convex
                    pid0 = mesh1D.pid_from_cvid(cvid)[0][0]
                    pid1 = mesh1D.pid_from_cvid(cvid)[0][1]

                    # get the vector and radius associated with the convex
                    # self.logger.log(f"cvid = {cvid}")
                    # self.logger.log(f"pids = {mesh1D.pid_from_cvid(cvid)}")
                    # self.logger.log(f"pid1 = {pid1}, pid0 = {pid0}")
                    nodes1 = pv.basic_dof_nodes(pid1)
                    nodes0 = pv.basic_dof_nodes(pid0)
                    convex_vector = nodes1 - nodes0
                    radius = tree.segment_dict[keys].radius

                    # apply the vector to the appropriate points
                    convexes_on_p0 = mesh1D.cvid_from_pid(pid0, share=True)

                    # presumed extrema
                    if convexes_on_p0.size == 1:
                        point_vectors.update({pid0:{"vec":convex_vector,"radius":radius}})
                        i += 1
                    
                    point_vectors.update({pid1:{"vec":convex_vector,"radius":radius}})
                    i += 1 """
        
        point_vectors = {}
        for pid in mesh1D.pid():
            cvids_for_pid = mesh1D.cvid_from_pid(pid, share=True)
            if verbose:
                self.logger.log(f"################Iterating on pid: {pid:2}#################")
                self.logger.log(f"    pid on convexes: {cvids_for_pid}")
            normal_vectors = []
            radii = []
            for cvid in cvids_for_pid:
                pid0 = mesh1D.pid_from_cvid(cvid)[0][0]
                pid1 = mesh1D.pid_from_cvid(cvid)[0][1]

                nodes1 = mesh1D.pts(pid1)
                nodes0 = mesh1D.pts(pid0)

                if verbose:
                    self.logger.log(f"    Iterating convex: {cvid}")
                    self.logger.log(f"        pid0 = {pid0}")
                    self.logger.log(f"                {nodes0[0]}{nodes0[1]}{nodes0[2]}")
                    self.logger.log(f"        pid1 = {pid1}")
                    self.logger.log(f"                {nodes1[0]}{nodes1[1]}{nodes1[2]}")

                convex_vector = nodes1 - nodes0
                convex_vector = convex_vector / np.linalg.norm(convex_vector)
                # self.logger.log(convex_vector)
                normal_vectors.append(convex_vector)
                
                for region in mesh1D.regions():
                    if pid0 in mesh1D.pid_in_regions(region) and pid1 in mesh1D.pid_in_regions(region):
                        radius = tree.segment_dict[region-1].radius
                        radii.append(radius)
                        break
            
            # self.logger.log(f"radii = {radii}")
            final_vector = [[0],[0],[0]]
            for vectors in normal_vectors:
                final_vector += vectors
                
                
            point_vectors.update({pid:{"vec":final_vector,"radius":radius}})
            if verbose:
                self.logger.log(f"#####################################################")
        
        if verbose:
            self.logger.log(mesh1D)
    
       

        # iterate through all 1D dofs to get the projected cylinder points in the 3D
        counter = 0
        percent = 0
        point_data = []
        for i in range(pv_dofs):
            if verbose:
                counter += 1
                percent = 100 * counter/pv_dofs
                bar_length = 50
                filled_length = int(bar_length * percent/100)
                bar = '█' * filled_length + '-' * (bar_length - filled_length)
                self.logger.log('\rInterpolation Progress: |%s| %d%%' % (bar, percent), end='', flush=True)
            
            # construct orthonormal system v0, v1, v2
            # retrieve v0 and radius from previous step
            mesh_pid = mesh1D.pid_from_coords(pv.basic_dof_nodes(i))
            if verbose:
                self.logger.log(f"DOF id: {i:2}, Mesh id: {mesh_pid[0]:2}")
            v0 = point_vectors[mesh_pid[0]]["vec"]
            radius = point_vectors[mesh_pid[0]]["radius"]

            # generate orthogonal vectors of v0
            # Can use cross product to get third component
            v1 = [[0.0], -v0[2], v0[1]]
            v2 = [v0[1]*v1[2]-v0[2]*v1[1], v0[2]*v1[0]-v0[0]*v1[2],v0[0]*v1[1]-v0[1]*v1[0]]
            #[v0[1]*v0[1] + v0[2]*v0[2], -v0[0]*v0[1], -v0[0]*v0[2]]

            # correct for edge case where v1 and v2 are colinear 
            if np.linalg.norm(v2) < 1.0e-8 * np.linalg.norm(v0):
                v1 = np.array([-v0[1], v0[0], [0.0]])
                v2 = np.array([-v0[0]*v0[2], -v0[1]*v0[2], v0[0]*v0[0]+v0[1]*v0[1]])

            # normalize v1 and v2
            v1 = v1 / np.linalg.norm(v1)
            v2 = v2 / np.linalg.norm(v2)
            
            # build the circle orthogonal to the vector associated with the dof
            # plot this to check
            circle_points = np.empty((N_int,3))
            for j in range(N_int):
                pts = pv.basic_dof_nodes(i) + radius*(np.cos(2*np.pi*j/N_int)*v1 + np.sin(2*np.pi*j/N_int)*v2)
                #self.logger.log(pts)
                circle_points[j,:] = pts.squeeze()
                point_data.append(pts.squeeze())

                

            # It is possible for points on this cricle to go outside the borders of the mesh, 
            # here we restrict this by capping values to the max or min allowed by the geometry
            # Possibly the issue, plot to check, Throw the values away instead, only applicable for box domains.
            # xyz_min = tissue.bottom_corner()
            # xyz_max = tissue.top_corner()
            # circle_points[:] = np.clip(circle_points,xyz_min,xyz_max)

            # Create the interpolation matrix associated with the circle
            Mbari = gf.asm_interpolation_matrix(pt, circle_points)
            Mbari = Mbari.full()

            # Apply the interpolation matrix associated with the circle to the dofs of the 1D as an average.
            # when removing points from boundaries n_points will decrease
            for j in range(N_int):
                row = Mbari[j,:]
                sum_row = np.sum(row)
                for index, value in np.ndenumerate(row):
                    if value != 0:
                        Mbar.add(i, index, value/sum_row)
        
        # mesh = pyvista.PolyData(point_data)
        # plot = pyvista.Plotter()
        # plot.add_points(mesh)
        # plot.show()
        # #plot.export_html("projected_circles.html")
        # mesh.save('projected_circles.vtk')
        points = np.array(point_data)
        with open("projected_circles.csv", "w") as f:
            f.write("X,Y,Z\n")
            np.savetxt(f, points, delimiter=",", fmt="%.6f")

        if verbose:
            self.logger.log("")

        return Mbar, Mlin

    def _build_exchange_matricies(self, mimv, p_element, Mbar, Mlin, mesh1D, tree):
        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("p", p_element)

        data = gf.MeshFem(mesh1D)
        data.set_fem(gf.Fem('FEM_PK(1,1)'))
        model.add_fem_data("data", data)

        model.add_initialized_data("Lp", [self.wall_hydraulic_conductivity])

        # iterate through all points associated with all convexes
        i = 0
        pv_dofs = p_element.nbdof()
        pv_surface = np.empty(pv_dofs)
        while i < pv_dofs:
            for keys in tree.segment_dict.keys():
                convexes_in_branch = mesh1D.region(keys+1)[0]
                for cvid in convexes_in_branch:
                    # get the points associated with the convex
                    pid0 = mesh1D.pid_from_cvid(cvid)[0][0]
                    pid1 = mesh1D.pid_from_cvid(cvid)[0][1]

                    # get the area associated with the convex
                    surface = tree.segment_dict[keys].circumference()

                    # apply the area to the appropriate points
                    if i == 0:
                        pv_surface[pid0] = surface
                        i += 1
                    
                    pv_surface[pid1] = surface
                    i += 1

        # Assemble Bvv
        model.set_variable("data", pv_surface)
        model.add_nonlinear_term(mimv, "data*Lp*p.Test_p")
        model.assembly("build_matrix")
        Bvv = model.tangent_matrix()
        model.clear()

        # Build Bvt using the auxilary matricies
        Bvt = gf.Spmat('mult', Bvv, Mbar)

        Mlin.transpose()
        # Build Btv using the auxialry matricies
        Btv = gf.Spmat('mult', Mlin, Bvv)

        # Build Btt using the auxialry matricies
        Btt = gf.Spmat('mult', Mlin, Bvt)

        return Bvv, Bvt, Btv, Btt

    def _build_oxygen_exchange(self, mimv, o_element, Mbar, Mlin, mesh1D, tree):
        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", o_element)

        data = gf.MeshFem(mesh1D)
        data.set_fem(gf.Fem('FEM_PK(1,1)'))
        model.add_fem_data("data", data)
        # iterate through all points associated with all convexes
        i = 0
        ov_dofs = o_element.nbdof()
        ov_surface = np.empty(ov_dofs)
        while i < ov_dofs:
            for keys in tree.segment_dict.keys():
                convexes_in_branch = mesh1D.region(keys+1)[0]
                for cvid in convexes_in_branch:
                    # get the points associated with the convex
                    pid0 = mesh1D.pid_from_cvid(cvid)[0][0]
                    pid1 = mesh1D.pid_from_cvid(cvid)[0][1]

                    # get the area associated with the convex
                    surface = tree.segment_dict[keys].circumference()

                    # apply the area to the appropriate points
                    if i == 0:
                        ov_surface[pid0] = surface
                        i += 1
                    
                    ov_surface[pid1] = surface
                    i += 1
        
        # Assign area quantities to each point
        model.set_variable("data", ov_surface)
        
        model.add_initialized_data("Po", [self.wall_O2_permeability])
        
        # Assemble Bvv and auxiliaries for the diffusive component
        diffusive_flux = model.add_nonlinear_term(mimv, "data*Po*o.Test_o")
        model.assembly("build_matrix")
        Bvv_diff = model.tangent_matrix()
        model.clear()

        # Build Bvt using the auxilary matricies
        Bvt_diff = gf.Spmat('mult', Bvv_diff, Mbar)

        Mlin.transpose()
        # Build Btv using the auxialry matricies
        Btv_diff = gf.Spmat('mult', Mlin, Bvv_diff)

        # Build Btt using the auxialry matricies
        Btt_diff = gf.Spmat('mult', Mlin, Bvt_diff)

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("o", o_element)
        model.add_fem_data("data", data)

        model.set_variable("data", ov_surface)
        
        model.add_initialized_data("Phiv", [0])
        model.add_initialized_data("one_minus_sigma", [1-self.O2_reflection])
        model.add_initialized_data("half",[0.5])
        
        # Assemble Bvv and auxiliaries for the advective component
        advective_flux = model.add_nonlinear_term(mimv, "data*(one_minus_sigma)*half*Phiv*o.Test_o")
        model.assembly("build_matrix")
        Bvv_adv = model.tangent_matrix()
        model.clear()

        # Build Bvt using the auxilary matricies
        Bvt_adv = gf.Spmat('mult', Bvv_adv, Mbar)

        Mlin.transpose()
        # Build Btv using the auxialry matricies
        Btv_adv = gf.Spmat('mult', Mlin, Bvv_adv)

        # Build Btt using the auxialry matricies
        Btt_adv = gf.Spmat('mult', Mlin, Bvt_adv)

        Bvv = Bvv_diff + Bvv_adv
        Bvt = Bvt_diff + Bvt_adv
        Btv = Btv_diff + Btv_adv
        Btt = Btt_diff + Btt_adv
        return Bvv, Bvt, Btv, Btt

    def make_vegf_elements(self,mesh3D):
        self.vegf_element = gf.MeshFem(mesh3D,1)
        self.vegf_element.set_fem(gf.Fem('FEM_PK(3,1)'))

        return self.vegf_element

    def build_monolithic_vegf_tissue(self, mesh3D, u_solution=None, o_solution=None, cylinder_test=False, verbose=False):
        # Check if a u_solution was supplied
        if u_solution is None:
            raise ValueError("You must pass a velocity solution to this function")

        if o_solution is None:
            raise ValueError("You must pass an oxygen solution to this function")

        # Check if a velocity elements have been established
        if not hasattr(self, 'v_element'):
            raise ValueError("You must run GetFEMHandler3D.build_monolithic_tissue() before this function will operate properly")

        # Check if oxygen elements have been established
        if not hasattr(self, 'o_element'):
            raise ValueError("You must run GetFEMHandler3D.build_monolithic_oxygen_tissue() before this function will operate properly")
        
        # Suppress getfem text outputs
        gf.util_trace_level(level=1)

        if cylinder_test:
            tol = 1e-8
            boundary_region_bottom = mesh3D.outer_faces_with_direction([0, 0, -1], tol)
            boundary_region_top = mesh3D.outer_faces_with_direction([0, 0, 1], tol)
            boundary_region_side = mesh3D.outer_faces_with_direction([1, 0, 0], tol) + \
                                mesh3D.outer_faces_with_direction([-1, 0, 0], tol)

            mesh3D.set_region(1,boundary_region_side)
            mesh3D.set_region(2,boundary_region_top)
            mesh3D.set_region(3,boundary_region_bottom)
            tissue_boundaries = [1,2,3]
        else:
            # get face boundaries of the tissue
            cvfid1 = mesh3D.outer_faces_with_direction([0,0,-1],1)
            cvfid2 = mesh3D.outer_faces_with_direction([0,0,1],1)
            cvfid3 = mesh3D.outer_faces_with_direction([0,-1,0],1)
            cvfid4 = mesh3D.outer_faces_with_direction([0,1,0],1)
            cvfid5 = mesh3D.outer_faces_with_direction([-1,0,0],1)
            cvfid6 = mesh3D.outer_faces_with_direction([1,0,0],1)

            BOTTOM = mesh3D.set_region(1,cvfid1)
            TOP = mesh3D.set_region(2,cvfid2)
            LEFT = mesh3D.set_region(3,cvfid3)
            RIGHT = mesh3D.set_region(4,cvfid4)
            BACK = mesh3D.set_region(5,cvfid5)
            FRONT = mesh3D.set_region(6,cvfid6)
            
            tissue_boundaries = [1,2,3,4,5,6]

        self.make_vegf_elements(mesh3D)

        dof_total = self.vegf_element.nbdof()

        Full_MAT = gf.Spmat("empty", dof_total, dof_total)
        Full_VEC = np.zeros(dof_total)

        Dvt = self._build_Dvt()
        Kvt = self._build_Kvt()
        Avt = self._build_Avt(u_solution)

        Ovt = self._build_Ovt(o_solution)

        Full_MAT.add(range(0,dof_total),range(0,dof_total), Dvt)
        Full_MAT.add(range(0,dof_total),range(0,dof_total), -Kvt)
        Full_MAT.add(range(0,dof_total),range(0,dof_total), Avt)

        Dvt_aug, RHS = self._build_vegf_bc_robin(tissue_boundaries, cylinder_test)
        Full_MAT.add(range(0,dof_total),range(0,dof_total), Dvt_aug)
        Full_VEC += RHS
        Full_VEC += Ovt

        return Full_MAT, Full_VEC, self.mim, self.vegf_element

    def _build_Dvt(self):
        vegf_diffusion_coef = 0.00145
        scale_term = vegf_diffusion_coef
        dof_total = self.vegf_element.nbdof()
        scale = np.ones(dof_total)
        scale = scale*scale_term
        Dvt = gf.asm_laplacian(self.mim, self.vegf_element, self.vegf_element, scale)

        return Dvt

    def _build_Avt(self, u_solution):
        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("vegf", self.vegf_element)
        model.add_fem_variable("u", self.v_element)

        model.set_variable("u", u_solution)

        Avt1 = model.add_nonlinear_term(self.mim, "u.Grad_vegf.Test_vegf")
        Avt2 = model.add_nonlinear_term(self.mim, "Div_u*vegf.Test_vegf")

        model.disable_variable("u")
        model.assembly("build_matrix")
        Avt = model.tangent_matrix()

        return Avt

    def _build_Kvt(self):
        degradation_rate_constant = 2.82e-3 #×10−3 s−1
        Kv = degradation_rate_constant

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("vegf", self.vegf_element)
        model.add_initialized_data("Kv", [Kv])

        model.add_linear_term(self.mim, "Kv*vegf.Test_vegf")

        model.assembly("build_matrix")
        Kvt = model.tangent_matrix()

        return Kvt


    def _build_Ovt(self, o_solution):
        basal_rate = 1.97e-3 #×10−3 pM s−1

        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("vegf", self.vegf_element)
        model.add_fem_variable("o", self.o_element)
        model.add_fem_variable("high", self.o_element)
        model.add_fem_variable("mid", self.o_element)
        model.add_fem_variable("low", self.o_element)

        o_mask_high = (o_solution >= 20).astype(int)
        o_mask_mid = ((o_solution > 1) & (o_solution < 20)).astype(int)
        o_mask_low = (o_solution <= 1).astype(int)

        model.set_variable("o", o_solution)
        model.set_variable("high", o_mask_high)
        model.set_variable("mid", o_mask_mid)
        model.set_variable("low", o_mask_low)

        model.add_initialized_data("Mvegf", [basal_rate])
        model.add_initialized_data("six", [6])
        model.add_initialized_data("five", [5])
        model.add_initialized_data("one", [1])
        model.add_initialized_data("twenty", [20])
        model.add_initialized_data("nineteen", [19])
        model.add_initialized_data("three", [3])

        high_string = "Mvegf"
        Ovt1 = model.add_source_term(self.mim, f"{high_string}*high.Test_vegf")

        mid_string = "Mvegf*(one+five*pow((twenty-o)/nineteen,three))"
        Ovt2 = model.add_source_term(self.mim, f"{mid_string}*mid.Test_vegf")

        low_string = "six*Mvegf"
        Ovt3 = model.add_source_term(self.mim, f"{low_string}*low.Test_vegf")

        model.disable_variable("o")
        model.disable_variable("high")
        model.disable_variable("mid")
        model.disable_variable("low")
        model.assembly("build_rhs")
        Ovt = model.rhs()

        return Ovt

    def _build_vegf_bc_robin(self, tissue_boundaries, cylinder_test):
        beta_vt = 0
        far_field_vegf = 0
        # Establish the FEM model, and assign variables to it
        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("vegf", self.vegf_element)

        model.add_initialized_data("beta_vt", [beta_vt])
        model.add_initialized_data("cvt", [far_field_vegf])

        for boundary in tissue_boundaries:
            model.add_source_term(self.mim, "-beta_vt*cvt.Test_vegf", boundary)
            model.add_linear_term(self.mim, "beta_vt*vegf.Test_vegf", boundary)

        model.assembly()
        LHS = model.tangent_matrix()
        RHS = model.rhs()

        return LHS, RHS


    

    def _build_final_MAT(self, Mat3D, Mat1D, Bvv, Bvt, Btv, Btt, verbose=False):
        # Get sizes necessary for matrix arrangement
        tissue_size = Mat3D.size()
        Btt_size = Btt.size()

        vessel_size = Mat1D.size()
        Bvv_size = Bvv.size()
        
        Tt = tissue_size[0]
        Ut = tissue_size[0] - Btt_size[0]
        #Pt = Btt_size[0]

        Tv = vessel_size[0]
        Uv = vessel_size[0] - Bvv_size[0]
        #Pv = Bvv_size[0]

        FinalMat = gf.Spmat('empty',Tt+Tv, Tt+Tv)

        # Assign 3D contributions to the matrix
        FinalMat.add(range(0,Tt),range(0,Tt),Mat3D)
        # Assign 1D contributions to the matrix
        FinalMat.add(range(Tt,Tt+Tv),range(Tt,Tt+Tv),Mat1D)
        # Assign 1D-3D exchange contributions to the matrix
        FinalMat.add(range(Tt+Uv,Tt+Tv),range(Tt+Uv,Tt+Tv),Bvv)
        FinalMat.add(range(Ut,Tt),range(Ut,Tt),Btt)
        FinalMat.add(range(Tt+Uv,Tt+Tv),range(Ut,Tt),-Bvt)
        FinalMat.add(range(Ut,Tt),range(Tt+Uv,Tt+Tv),-Btv)

        if verbose:
            self.logger.log("########################################################")
            self.logger.log("1D exchange matrix for pressure:")
            self.logger.log(Bvv.full())
            self.logger.log("########################################################")

        return FinalMat

    def _build_final_VEC(self, Vec3D, Vec1D, Bvv, Btv, verbose=False):
        # construct the final vector from the velocity boundary conditions and
        # the oncotic contributions to the 1D-3D exchange

        # Get sizes necessary for matrix arrangement
        Tt = Vec3D.size
        Ut = Vec3D.size - Btv.size()[0]
        Pt = Btv.size()[0]

        Tv = Vec1D.size
        Uv = Vec1D.size - Bvv.size()[0]
        Pv = Bvv.size()[0]

        # define constants
        delta_pi = self.oncotic_gradient * 133.32
        sigma  = 0.95

        pi_coef = sigma*delta_pi

        pi_vec = np.full(Pv,pi_coef)

        aux_tissue_vec = Btv.mult(pi_vec)
        aux_vessel_vec = Bvv.mult(pi_vec)

        FinalVec = np.empty(Tt+Tv)
        FinalVec[:Tt] = Vec3D
        FinalVec[Ut:Tt] += -aux_tissue_vec
        FinalVec[Tt:Tt+Tv] = Vec1D
        FinalVec[Tt+Uv:Tt+Tv] += aux_vessel_vec

        if verbose:
            self.logger.log("########################################################")
            self.logger.log("1D oncotic bc vector:")
            self.logger.log(aux_vessel_vec)
            self.logger.log("########################################################")

        return FinalVec

    def _build_final_oxygen_MAT(self, Mat3D, Mat1D, Bvv, Bvt, Btv, Btt, verbose=False):
        # Get sizes necessary for matrix arrangement
        tissue_size = Mat3D.size()
        vessel_size = Mat1D.size()
        
        Tt = tissue_size[0]
        Tv = vessel_size[0]

        FinalMat = gf.Spmat('empty',Tt+Tv, Tt+Tv)

        # Assign 3D contributions to the matrix
        FinalMat.add(range(0,Tt),range(0,Tt),Mat3D)
        # Assign 1D contributions to the matrix
        FinalMat.add(range(Tt,Tt+Tv),range(Tt,Tt+Tv),Mat1D)
        # Assign 1D-3D exchange contributions to the matrix
        FinalMat.add(range(Tt,Tt+Tv),range(Tt,Tt+Tv),Bvv)
        FinalMat.add(range(0,Tt),range(0,Tt),Btt)
        FinalMat.add(range(Tt,Tt+Tv),range(0,Tt),-Bvt)
        FinalMat.add(range(0,Tt),range(Tt,Tt+Tv),-Btv)

        if verbose:
            self.logger.log("########################################################")
            self.logger.log("1D exchange matrix for oxygen:")
            self.logger.log(Bvv.full())
            self.logger.log("########################################################")

        return FinalMat

    def _build_final_oxygen_VEC(self, Vec3D, Vec1D):
        # construct the final vector from the velocity boundary conditions and
        # the oncotic contributions to the 1D-3D exchange

        # Get sizes necessary for matrix arrangement
        Tt = Vec3D.size
        Tv = Vec1D.size

        FinalVec = np.empty(Tt+Tv)
        FinalVec[:Tt] = Vec3D
        FinalVec[Tt:Tt+Tv] = Vec1D

        return FinalVec
        
    def solve(self, FinalMat, FinalVec, ptfem, utfem, pvfem, uvfem_dict, save_string = None, iteration = 0, save=True, verbose = False):
        if verbose:
            self.logger.log("Beginning Solve of Haemodynamic System")

        x = gf.linsolve_mumps(FinalMat,FinalVec)

        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("ut", utfem)
        model.add_fem_variable("pt", ptfem)

        model.set_variable("ut",x[:utfem.nbdof()])
        model.set_variable("pt",x[utfem.nbdof():utfem.nbdof()+ptfem.nbdof()])

        ut_data = model.variable("ut")
        pt_data = model.variable("pt")

        offset = 0
        uv_data = {}
        for keys in uvfem_dict:
            uvfem = uvfem_dict[keys]
            string = f"uv{keys}"
            uvdofs = uvfem.nbdof()
            model.add_fem_variable(string, uvfem)
            model.set_variable(string,x[utfem.nbdof()+ptfem.nbdof()+offset:utfem.nbdof()+ptfem.nbdof()+offset+uvdofs])
            offset += uvdofs

            uv_data.update({int(keys):model.variable(string)})
            last_key = keys

        model.add_fem_variable("pv", pvfem)
        model.set_variable("pv",x[utfem.nbdof()+ptfem.nbdof()+offset:])

        pv_data = model.variable("pv")

        if save:
            if save_string == None:
                raise ValueError("If you are saving you must enter a save string specifying the target folder")

            iter_string = f"{iteration}"
            utfem.export_to_vtk(save_string+"/getfem_full_tissue"+iter_string+".vtk",utfem, model.variable("ut"), "Velocity Tissue",ptfem, model.variable("pt"), "Pressure Tissue")

            for keys in uvfem_dict:
                uvfem = uvfem_dict[keys]
                string = f"uv{keys}"
                uvfem.export_to_vtk(save_string+"/getfem_full_"+string+"_branch"+iter_string+".vtk",uvfem, model.variable(string), "Velocity Vessel")
            
            pvfem.export_to_vtk(save_string+"/getfem_full_vessel_pressure"+iter_string+".vtk",pvfem, model.variable("pv"), "Pressure Vessel")

        if verbose:
            self.logger.log("Solve Complete")

        return ut_data, pt_data, uv_data, pv_data

    def oxygen_solve(self, FinalMat,FinalVec,otfem,ovfem, save_string = None, iteration = 0, save=True, verbose = False):
        if verbose:
            self.logger.log("Beginning Solve of oxygen System")

        x = gf.linsolve_mumps(FinalMat,FinalVec)

        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("ot", otfem)
        model.add_fem_variable("ov", ovfem)

        model.set_variable("ot",x[:otfem.nbdof()])
        model.set_variable("ov",x[otfem.nbdof():otfem.nbdof()+ovfem.nbdof()])

        ot_data = model.variable("ot")
        ov_data = model.variable("ov")

        if save:
            if save_string == None:
                raise ValueError("If you are saving you must enter a save string specifying the target folder")

            iter_string = f"{iteration}"
            otfem.export_to_vtk(save_string+"/oxygen_tissue"+iter_string+".vtk",otfem, model.variable("ot"), "Tissue Oxygen")
            ovfem.export_to_vtk(save_string+"/oxygen_vessel"+iter_string+".vtk",ovfem, model.variable("ov"), "Vessel Oxygen")

        if verbose:
            self.logger.log("Solve Complete")

        return ot_data, ov_data

    def save_haemodynamic(self,save_string,run_string,utfem,utx,ptfem,ptx,uvfem_dict,uvx,pvfem,pvx,hvfem_dict,hx,iteration=None):
        if not iteration is None:
            run_string = f"{run_string}_haemodynamic_{iteration}"

        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("ut", utfem)
        model.add_fem_variable("pt", ptfem)

        model.set_variable("ut",utx)
        model.set_variable("pt",ptx)

        for keys in uvfem_dict:
            uvfem = uvfem_dict[keys]
            string = f"uv{keys}"
            model.add_fem_variable(string, uvfem)
            model.set_variable(string,uvx[keys])

        model.add_fem_variable("pv", pvfem)
        model.set_variable("pv",pvx)

        for keys in hvfem_dict:
            hvfem = hvfem_dict[keys]
            string = f"hv{keys}"
            model.add_fem_variable(string, hvfem)
            model.set_variable(string,hx[keys])

        utfem.export_to_vtk(save_string+"/getfem_full_tissu_e"+run_string+".vtk",utfem, model.variable("ut"), "Velocity Tissue",ptfem, model.variable("pt"), "Pressure Tissue")

        for keys in uvfem_dict:
            uvfem = uvfem_dict[keys]
            hvfem = hvfem_dict[keys]
            string = f"{keys}"
            string1 = f"uv{keys}"
            string2 = f"hv{keys}"
            uvfem.export_to_vtk(save_string+"/velocity_and_haematocrit_branch_"+string+"_"+run_string+".vtk",uvfem, model.variable(string1), "Velocity Vessel",hvfem, model.variable(string2), "Haematocrit Vessel")
        
        pvfem.export_to_vtk(save_string+"/full_vessel_pressure_and_oxygen_"+run_string+".vtk",pvfem, model.variable("pv"), "Pressure Vessel")

    def save_oxygen(self,save_string,run_string,utfem,utx,ptfem,ptx,uvfem_dict,uvx,pvfem,pvx,hvfem_dict,hx,otfem,otx,ovfem,ovx,iteration=None):
        if not iteration is None:
            run_string = f"{run_string}_{iteration}"

        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("ut", utfem)
        model.add_fem_variable("pt", ptfem)

        model.set_variable("ut",utx)
        model.set_variable("pt",ptx)

        for keys in uvfem_dict:
            uvfem = uvfem_dict[keys]
            string = f"uv{keys}"
            model.add_fem_variable(string, uvfem)
            model.set_variable(string,uvx[keys])

        model.add_fem_variable("pv", pvfem)
        model.set_variable("pv",pvx)

        for keys in hvfem_dict:
            hvfem = hvfem_dict[keys]
            string = f"hv{keys}"
            model.add_fem_variable(string, hvfem)
            model.set_variable(string,hx[keys])

        model.add_fem_variable("ot", otfem)
        model.add_fem_variable("ov", ovfem)

        model.set_variable("ot",otx)
        model.set_variable("ov",ovx)

        utfem.export_to_vtk(save_string+"/getfem_full_tissue_"+run_string+".vtk",utfem, model.variable("ut"), "Velocity Tissue",ptfem, model.variable("pt"), "Pressure Tissue",otfem, model.variable("ot"), "Oxygen Tissue")

        for keys in uvfem_dict:
            uvfem = uvfem_dict[keys]
            hvfem = hvfem_dict[keys]
            string = f"{keys}"
            string1 = f"uv{keys}"
            string2 = f"hv{keys}"
            uvfem.export_to_vtk(save_string+"/velocity_and_haematocrit_branch_"+string+"_"+run_string+".vtk",uvfem, model.variable(string1), "Velocity Vessel",hvfem, model.variable(string2), "Haematocrit Vessel")
        
        pvfem.export_to_vtk(save_string+"/full_vessel_pressure_and_oxygen_"+run_string+".vtk",pvfem, model.variable("pv"), "Pressure Vessel",ovfem, model.variable("ov"), "Oxygen Vessel")

    def save_vegf(self,save_string,run_string,utfem,utx,ptfem,ptx,uvfem_dict,uvx,pvfem,pvx,hvfem_dict,hx,otfem,otx,ovfem,ovx,vtfem,vtx,iteration=None):
        if not iteration is None:
            run_string = f"{run_string}_{iteration}"

        model=gf.Model('real') # real or complex space.
        model.add_fem_variable("ut", utfem)
        model.add_fem_variable("pt", ptfem)

        model.set_variable("ut",utx)
        model.set_variable("pt",ptx)

        for keys in uvfem_dict:
            uvfem = uvfem_dict[keys]
            string = f"uv{keys}"
            model.add_fem_variable(string, uvfem)
            model.set_variable(string,uvx[keys])

        model.add_fem_variable("pv", pvfem)
        model.set_variable("pv",pvx)

        for keys in hvfem_dict:
            hvfem = hvfem_dict[keys]
            string = f"hv{keys}"
            model.add_fem_variable(string, hvfem)
            model.set_variable(string,hx[keys])

        model.add_fem_variable("ot", otfem)
        model.add_fem_variable("ov", ovfem)

        model.set_variable("ot",otx)
        model.set_variable("ov",ovx)

        model.add_fem_variable("vt", vtfem)

        model.set_variable("vt",vtx)

        utfem.export_to_vtk(save_string+"/getfem_full_tissue_"+run_string+".vtk",\
            utfem,model.variable("ut"),"Velocity Tissue", ptfem,model.variable("pt"),"Pressure Tissue",\
                otfem,model.variable("ot"),"Oxygen Tissue", vtfem,model.variable("vt"),"VEGF Tissue")

        for keys in uvfem_dict:
            uvfem = uvfem_dict[keys]
            hvfem = hvfem_dict[keys]
            string = f"{keys}"
            string1 = f"uv{keys}"
            string2 = f"hv{keys}"
            uvfem.export_to_vtk(save_string+"/velocity_and_haematocrit_branch_"+string+"_"+run_string+".vtk",\
                uvfem, model.variable(string1), "Velocity Vessel",hvfem, model.variable(string2), "Haematocrit Vessel")
        
        pvfem.export_to_vtk(save_string+"/full_vessel_pressure_and_oxygen_"+run_string+".vtk",\
            pvfem, model.variable("pv"), "Pressure Vessel",ovfem, model.variable("ov"), "Oxygen Vessel")


    def __str__(self):
      return f"""
        3D Settings:
          Distant Pressure (mmHg): {self.distant_pressure}
          Boundary Conductivity: {self.boundary_conductivity}
          Tissue Hydraulic Conductivity: {self.tissue_hydraulic_conductivity}
          Interstitial Viscosity: {self.interstitial_viscosity}
          Wall Hydraulic Conductivity: {self.wall_hydraulic_conductivity}
          Oncotic Gradient: {self.oncotic_gradient}
      """  





        






