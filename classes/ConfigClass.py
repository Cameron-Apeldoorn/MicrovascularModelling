from pathlib import Path
import json

class Config:
    """
    A class used to handle the the configuration setup and conglomorate filepaths.

    ----------
    Class Attributes
    ----------
    None
    
    ----------
    Instance Attributes
    ----------
    node_list_path : string
        A string indicating the filepath to the list containing all node information

    segment_list_path : string
        A string indicating the filepath to the list containing all segment information

    junction_list_path : string
        A string indicating the filepath to the list containing all junction information 

    matrix_A_path : string
        A string indicating the filepath to the submatricies A
    
    vector_b_path : string
        A string indicating the filepath to the subvectors b

    vector_x_path : string
        A string indicating the filepath to the subvectors x

    age_to_load : int
        An integer indicating the desired generation of vascular tree to load.

    ----------
    Class Methods
    ----------  
    None

    ----------
    Instance Methods
    ----------  
    load_config(filename)
        Returns a class instance from file

    set_age_to_load(int)
        Sets age_to_load to the desired value

    parse_run()
        Returns the run parameters associated with the config file

    return_filepath(string, aged = False)
        Returns the filepath associated with the input string, if aged = True, returns a numbered filepath.
        Valid strings are: 'node', 'segment', 'junction', 'mat_A', 'vec_b', 'vec_x'

    """

    def __init__(self, config):
        self.config_access = config
        self.node_list_path = config["PATH"]["NODE_LIST_PATH"]
        self.segment_list_path = config["PATH"]["SEGMENT_LIST_PATH"]
        self.junction_list_path = config["PATH"]["JUNCTION_LIST_PATH"]
        self.matrix_A_path = config["PATH"]["MATRIX_A_PATH"]
        self.vector_b_path = config["PATH"]["VECTOR_B_PATH"]
        self.vector_x_path = config["PATH"]["VECTOR_X_PATH"]
        self.age_to_load = config["AGE"]["LAST_AGE"]
        self.test_name = "_" + config["RUN_PARAMETERS"]["test_name"]
        

    @classmethod
    def load_config(cls, filepath):
        path = Path(filepath)
        with open(path, "r") as f:
            settings = json.load(f)
            return cls(settings)

    def set_age_to_load(self, age):
        if type(age) == int:
            self.age_to_load = age
        else:
            raise ValueError("Input 'age' must be an integer.")

    def parse_run(self):
        if self.config_access["RUN_PARAMETERS"]["cylinder_test"] == 1:
            cylinder_test = True
        else:
            cylinder_test = False

        if self.config_access["RUN_PARAMETERS"]["predefined_mesh"] == 1:
            new_mesh = False
            mesh_path = self.config_access["RUN_PARAMETERS"]["mesh_path"] 
        else:
            new_mesh = True
            mesh_path = self.config_access["RUN_PARAMETERS"]["mesh_path"]

        output_path = self.return_filepath("output")
        test_name = self.test_name

        return cylinder_test, new_mesh, mesh_path, str(output_path), test_name

    def return_filepath(self, type, aged=False):
        if aged:
            iteration_string = "_" + str(self.age_to_load)
        else:
            iteration_string = ''

        if type == "node":
            filepath = self.node_list_path + iteration_string + ".json"
            return Path(filepath)
        elif type == "segment":
            filepath = self.segment_list_path + iteration_string + ".json"
            return Path(filepath)
        elif type == "junction":
            filepath = self.junction_list_path + iteration_string + ".json"
            return Path(filepath)
        elif type == "mat_A":
            filepath = self.matrix_A_path + iteration_string + ".dat"
            return Path(filepath)
        elif type == "vec_b":
            filepath = self.vector_b_path + iteration_string + ".dat"
            return Path(filepath)
        elif type == "vec_x":
            filepath = self.vector_x_path + iteration_string + ".dat"
            return Path(filepath)
        elif type == "output":
            filepath = self.config_access["RUN_PARAMETERS"]["output_path"]
            return Path(filepath)
        else:
            raise ValueError("Input 'type' must be one of the following strings: 'node', 'segment', 'junction', 'mat_A', 'vec_b', 'vec_x', 'output'.")

    def __str__(self):
      return f"""
        Paths:
          Node: {self.return_filepath('node')}
          Segment: {self.return_filepath('segment')}
          Junction: {self.return_filepath('junction')}
          Fencis: {self.return_filepath('fenics')}
          Matrix A: {self.return_filepath('mat_A')}
          Vector b: {self.return_filepath('vec_b')}
          Vector x: {self.return_filepath('vec_x')}
        Age: {self.age_to_load}
      """  
