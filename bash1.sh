#!/bin/bash

# Read run settings from a file
# This should be the path the folder that contains microvascular modelling code
folder_path="/hpc/cape764/Git-for-project/MicrovascularModelling"
run_file="/run_settings.txt"  # Replace with the actual path to your configuration file
run_file_path=$folder_path$run_file
echo $run_file_path
source "$run_file_path"
# This settings file contains information like:
# 1)    The maximum number of instances to run (cpu limited)
# 2)    The path to the python file that will be run
# 3)    The names of the config files passed as arguments to the python file. 

# Get the total number of cases from the config files passed as arguments
num_cases="${#sub_config_files[@]}"
cd $folder_path

output_dir="$folder_path/outputs"
mkdir -p "$output_dir"  # Create the outputs directory if it doesn't exist

# Run the process level instances in parallel
for ((i=0; i<$num_cases; i++)); do
    sub_config_file="${sub_config_files[$i]}"
    log_file="$sub_config_file.log"
    instance_dir="$output_dir/${sub_config_file%.*}"  # Create a folder for each instance
    echo "The sub-config file is: $sub_config_file"
    echo "Creating output directory: $instance_dir"
    mkdir -p "$instance_dir"  # Create the instance's output directory if it doesn't exist
    echo "Moving to the check for maximum instances"

    # Check if the number of running instances is equal to or greater than the maximum allowed
    while [[ $(pgrep -c -f "$folder_path$program_name") -ge $max_instances ]]; do
        var = $(pgrep -c -f "$folder_path$program_name")
        echo "Check returned $var"
        echo "Sleeping for 5 seconds"
        sleep 5  # Wait for 5 seconds before checking again
    done
  
    echo "Check passed"
    # Start a new instance using setsid
    setsid python "$program_name" "$sub_config_file" > "$instance_dir/$log_file" 2>&1 &

    echo "Started instance $((i+1)) with config file: $sub_config_file"
done

echo "All instances started"


