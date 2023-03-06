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

    fenics_config_path : string
        A string indicating the filepath to the configuration settings for the FenicsHandlerClass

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

    return_filepath(string, aged = False)
        Returns the filepath associated with the input string, if aged = True, returns a numbered filepath.
        Valid strings are: 'node', 'segment', 'junction', 'fenics', 'mat_A', 'vec_b', 'vec_x'

    """

    def __init__(self, config):
        self.config = config
        self.node_list_path = config["PATH"]["NODE_LIST_PATH"]
        self.segment_list_path = config["PATH"]["SEGMENT_LIST_PATH"]
        self.junction_list_path = config["PATH"]["JUNCTION_LIST_PATH"]
        self.fenics_config_path = config["PATH"]["FENICS_CONFIG_PATH"]
        self.matrix_A_path = config["PATH"]["MATRIX_A_PATH"]
        self.vector_b_path = config["PATH"]["VECTOR_B_PATH"]
        self.vector_x_path = config["PATH"]["VECTOR_X_PATH"]
        self.age_to_load = config["AGE"]["LAST_AGE"]
        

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
        elif type == "fenics":
            filepath = self.fenics_config_path + ".json"
            return Path(filepath)
        elif type == "fenics3D":
            filepath = self.fenics_config_path + "_3D" + ".json"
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
        else:
            raise ValueError("Input 'type' must be one of the following strings: 'node', 'segment', 'junction', 'fenics', 'mat_A', 'vec_b', 'vec_x'.")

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
