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
num_tests=500
j_values=(9 54 499 464 335 366 364 235 383)
cd $folder_path

output_dir="$folder_path/outputs"
mkdir -p "$output_dir"  # Create the outputs directory if it doesn't exist

LOCK_FILE="instance_lock.txt"
# Function to create lock file if it doesn't exist
function create_lock_file {
    : > "$LOCK_FILE"  # Truncate the lock file to create a new, clean lock file
}

# Function to count the number of lines (instances) in the lock file
function count_instances {
    if [ -f "$LOCK_FILE" ]; then
        lines=$(wc -l < "$LOCK_FILE")
        # Remove leading/trailing whitespace
        lines=$(echo "$lines" | tr -d '[:space:]')
        echo "$lines"
    else
        echo 0  # Return 0 if the lock file doesn't exist
    fi
}

# Create lock file 
create_lock_file


# Run the process level instances in parallel
for ((i=0; i<$num_cases; i++)); do
    # for ((j=110; j<$num_tests; j++)); do
    for j in "${j_values[@]}"; do
        sub_config_file="${sub_config_files[$i]}"
        log_file="$sub_config_file.log"
        instance_dir="$output_dir/${sub_config_file%.*}"  # Create a folder for each instance
        echo "The sub-config file is: $sub_config_file"
        echo "The test-config file is: config_$j"
        echo "Creating output directory: $instance_dir"
        mkdir -p "$instance_dir"  # Create the instance's output directory if it doesn't exist
        echo "Moving to the check for maximum instances"
        # Check if the number of running instances is equal to or greater than the maximum allowed
        current_instances=$(count_instances)
        echo "Currently $current_instances of $max_instances"
        start_time=$(date +%s)
        current_time=$(date +"%Y-%m-%d %H:%M:%S")
        echo "Started Waiting at : $current_time"
        while [ "$current_instances" -ge "$max_instances" ]; do
            sleep 5  # Wait for 5 seconds before checking again
            current_instances=$(count_instances)
        done
        end_time=$(date +%s)
        total_time_slept=$((end_time - start_time))
        echo "Check passed after waiting $total_time_slept seconds"

        # Start a new instance using setsid
        setsid python "$program_name" "$sub_config_file" $j > "$instance_dir/$log_file" 2>&1 &

        echo "Started instance $((j+1)) with config file: $sub_config_file"
        sleep 5
    done
done

echo "All instances started"


