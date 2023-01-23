import yaml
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

    return_filepath(string)
        Returns the filepath associated with the input string (Used for initialisation)

    return_aged_filepath(string)
        Returns the aged filepath assocaited with the input string (used for saving and loading progress)
    """

    def __init__(self, settings):
        self.settings = settings
        

    @classmethod
    def read_file(cls, filepath):
        with open(filepath, "r") as f:
            settings = yaml.safe_load(f)
            return cls(settings)