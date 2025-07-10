import csv
import matplotlib.pyplot as plt
import os
from os.path import join as os_path_join
from classes.ConfigClass import Config

ratio = 0.3
growth_cases = [5+20*i for i in range(24)]
modes = ["gauss","uniform"]
config_file = "single_growth"
config_string = "./config/Cases/"+ config_file +".json"
config = Config.load_config(config_string)

for growth_case in growth_cases:
    for mode in modes:
        # Step 1: Load the data from a CSV file

        config.set_growth_case(growth_case)
        config.test_name = f"ratio_{ratio}"

        config.config_access["RUN_PARAMETERS"]["output_path"] = "./outputs/MULTISAMPLE_TEST"
        _, _, _, output_path, test_name = config.parse_run() # type: ignore
        filepath = os_path_join(output_path,test_name)
        case = config.growth_case # type: ignore

        file_path = "./"+filepath+"/statistic_results/"+f"case_{case}/"
        csv_filename = file_path+"collated_vessel_data_"+mode+".csv"

        domain_subdomain_to_radii = {}
        if not os.path.exists(csv_filename):  # Check if the file exists before opening
            config.logger.log(f"File not found: {csv_filename}")
            continue  # Skip to the next iteration
        
        try:
            with open(csv_filename, "r") as file:
                # Process the file (e.g., read contents)
                config.logger.log(f"Processing {csv_filename}")
                reader = csv.reader(file)
                header = next(reader)  # Skip the header row (if present)

                for row in reader:
                    domain, subdomain, radius = int(row[0]), int(row[1]), float(row[3])  # Convert domain and subdomain to int
                    label = f"{domain}:{subdomain}"  # Create the label as domain_number:subdomain_number
                    if label not in domain_subdomain_to_radii:
                        domain_subdomain_to_radii[label] = []
                    domain_subdomain_to_radii[label].append(radius)

        except FileNotFoundError:  # Just in case os.path.exists fails in rare conditions
            config.logger.log(f"File not found: {csv_filename}")
            continue
            
        # Step 2: Add the combined series
        combined_radii = [radius for radii_list in domain_subdomain_to_radii.values() for radius in radii_list]
        domain_subdomain_to_radii["Combined"] = combined_radii  # Use "Combined" as the label

        # Step 3: Sort the labels numerically (with "Combined" last)
        sorted_labels = sorted(
            [label for label in domain_subdomain_to_radii.keys() if label != "Combined"],
            key=lambda x: (int(x.split(":")[0]), int(x.split(":")[1]))
        ) + ["Combined"]  # Place "Combined" at the end
        sorted_radii = [domain_subdomain_to_radii[label] for label in sorted_labels]

        # Step 4: Create the boxplot
        plt.figure(figsize=(14, 8))
        plt.boxplot(sorted_radii, labels=sorted_labels, patch_artist=True, boxprops=dict(facecolor='lightblue'))

        # Customize the plot
        plt.title("Box and Whisker Plot of Segment Radii by Domain and Network", fontsize=16)
        plt.xlabel("Domain:Network", fontsize=14)
        plt.ylabel("Radius", fontsize=14)
        plt.xticks(rotation=45, ha='right')  # Rotate labels for better readability
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        # Step 5: Save the plot to a file
        output_file = file_path+"boxplot_with_combined_and_subdomains_"+mode+".png"  # Replace with your desired output path
        plt.tight_layout()
        plt.savefig(output_file, dpi=300)

        print(f"Boxplot saved as {output_file}")
        plt.close()