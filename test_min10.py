import json

def generate_config_files(min_x, max_x, num_x_values, min_steepness, max_steepness, num_steepness_values):
    configs = []

    # Generate x values
    x_values = [min_x + (max_x - min_x) * i / (num_x_values - 1) for i in range(num_x_values)]

    # Generate steepness values
    steepness_values = [min_steepness + (max_steepness - min_steepness) * i / (num_steepness_values - 1) for i in range(num_steepness_values)]

    # Generate configurations
    for x in x_values:
        for steepness in steepness_values:
            test_name = f"Test_x_{x}_Steepness_{steepness}"
            config = {
                "test_name": test_name,
                "x_position": x,
                "steepness_value": steepness
            }
            configs.append(config)

    return configs

def save_configs_to_files(configs):
    for i, config in enumerate(configs):
        with open(f"config_{i}.json", "w") as file:
            json.dump(config, file, indent=4)

# Example usage
min_x = 0
max_x = 5
num_x_values = 50
min_steepness = 1
max_steepness = 10
num_steepness_values = 10

configs = generate_config_files(min_x, max_x, num_x_values, min_steepness, max_steepness, num_steepness_values)
save_configs_to_files(configs)