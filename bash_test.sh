# Start a new instance using setsid
num_cases=5
for ((i=0; i<$num_cases; i++)); do
    # If it's not the last iteration, wait for the process to finish and update sub_config_file for the next iteration
    if [ $i -lt $((num_cases-1)) ]; then
        wait
        # Assuming the result file is generated in the same directory as the script
        sub_config_file="result_age_${i}_$sub_config_file"
    fi
    setsid python "$program_name" "$i"