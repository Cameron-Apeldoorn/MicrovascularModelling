from pathlib import Path
import json
import sys
import os
import logging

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
        self.mesh_path = config["PATH"]["MESH_PATH"]
        self.age_to_load = config["AGE"]["LAST_AGE"]
        self.test_name = config["RUN_PARAMETERS"]["test_name"]

        filepath = self.return_filepath("output")
        run_name = Path(self.test_name)
        log_str = "log.log"
        filepath = Path.joinpath(filepath,run_name)
        filepath = Path.joinpath(filepath,log_str)

        log_dir = os.path.dirname(filepath)
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        self.logger = Logger(filepath)

        self.initial_geo = True
        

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

    def toggle_initial_geo(self):
        self.initial_geo = not self.initial_geo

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
            mesh_path = self.return_filepath("mesh")

        output_path = self.return_filepath("output")
        test_name = self.test_name

        return cylinder_test, new_mesh, str(mesh_path), str(output_path), test_name

    def return_filepath(self, type, aged=False):
        if aged:
            iteration_string = "_" + str(self.age_to_load)
        else:
            iteration_string = ''

        if type == "node":
            filepath = Path(self.node_list_path)
            if self.initial_geo == True:
                run_name = Path(self.config_access["RUN_PARAMETERS"]["initial_geometry"])
            else:
                run_name = Path(self.test_name)
            file = Path("Nodes.json")
            filepath = Path.joinpath(filepath,run_name,file)
            log_dir = os.path.dirname(filepath)
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
            return filepath
        elif type == "segment":
            filepath = Path(self.segment_list_path)
            if self.initial_geo == True:
                run_name = Path(self.config_access["RUN_PARAMETERS"]["initial_geometry"])
            else:
                run_name = Path(self.test_name)
            file = Path("Segments.json")
            filepath = Path.joinpath(filepath,run_name,file)
            log_dir = os.path.dirname(filepath)
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
            return filepath
        elif type == "junction":
            filepath = Path(self.junction_list_path)
            if self.initial_geo == True:
                run_name = Path(self.config_access["RUN_PARAMETERS"]["initial_geometry"])
            else:
                run_name = Path(self.test_name)
            file = Path("Junctions.json")
            filepath = Path.joinpath(filepath,run_name,file)
            log_dir = os.path.dirname(filepath)
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
            return filepath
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
        elif type == "mesh":
            filepath = self.mesh_path + "/" + self.test_name + ".msh"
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

class Logger:
    def __init__(self, log_file_path='my_log_file.log'):
        self.log_file_path = log_file_path
        self.logger = self.setup_logger()

    def setup_logger(self):
        # Create a logger with a unique name
        logger = logging.getLogger('log')
        logger.setLevel(logging.DEBUG)

        # Create a file handler if the log file doesn't exist
        if not os.path.exists(self.log_file_path):
            with open(self.log_file_path, 'w'):
                pass

        # Create a formatter
        formatter = logging.Formatter('%(message)s')  # Removed %(asctime)s - %(levelname)s

        # Create a file handler
        file_handler = logging.FileHandler(self.log_file_path,'w')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)

        # Add the file handler to the logger
        logger.addHandler(file_handler)

        # Redirect stdout to the log file handler's stream
        sys.stdout = file_handler.stream

        return logger

    def log(self, message):
        # Log the message
        self.logger.info(message)
