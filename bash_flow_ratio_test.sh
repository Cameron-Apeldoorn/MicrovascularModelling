#!/bin/bash

# Read run settings from a file
# This should be the path the folder that contains microvascular modelling code
folder_path="/hpc/cape764/Git-for-project/MicrovascularModelling"
run_file="/run_settings.txt"  # Replace with the actual path to your configuration file
run_file_path=$folder_path$run_file

# This settings file contains information like:
# 1)    The maximum number of instances to run (cpu limited)
# 2)    The path to the python file that will be run
# 3)    The names of the config files passed as arguments to the python file. 

# Get the total number of cases from the config files passed as arguments

ratio_values=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2.0)
num_tests="${#ratio_values[@]}"
cd $folder_path

# Run the process level instances in parallel
for ((j=0; j<$num_tests; j++)); do
    ratio="${ratio_values[$j]}"
    instance_dir="./outputs/FLOW_VOLUME_TEST/ratio_$ratio"
    mkdir -p "$instance_dir"  # Create the outputs directory if it doesn't exist
    log_file="ratio_$ratio.log"
    # Start a new instance using setsid
    setsid python -m scripts.flow_volume_ratio_test "$ratio" > "$instance_dir/$log_file" 2>&1 &
    echo "Started instance $((j+1)) with ratio: $ratio"
    sleep 5
done

echo "All instances started"


