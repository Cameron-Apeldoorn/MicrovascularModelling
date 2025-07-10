import csv
from collections import defaultdict
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np

def main():
    # Step 1: Load the data from a CSV file
    file_path = "Cortical_ordered.csv"  # Replace with your actual CSV file path
    domain_subdomain_to_radii = {}

    # # Read the CSV file
    # with open(file_path, mode='r') as file:
    #     reader = csv.reader(file)
    #     header = next(reader)  # Skip the header row (if present)

    #     for row in reader:
    #         domain, subdomain, radius = int(row[0]), int(row[1]), float(row[3])  # Convert domain and subdomain to int
    #         label = f"{domain}:{subdomain}"  # Create the label as domain_number:subdomain_number
    #         if label not in domain_subdomain_to_radii:
    #             domain_subdomain_to_radii[label] = []
    #         domain_subdomain_to_radii[label].append(radius)

    # # Step 2: Add the combined series
    # combined_radii = [radius for radii_list in domain_subdomain_to_radii.values() for radius in radii_list]
    # domain_subdomain_to_radii["Combined"] = combined_radii  # Use "Combined" as the label

    # # Step 3: Sort the labels numerically (with "Combined" last)
    # sorted_labels = sorted(
    #     [label for label in domain_subdomain_to_radii.keys() if label != "Combined"],
    #     key=lambda x: (int(x.split(":")[0]), int(x.split(":")[1]))
    # ) + ["Combined"]  # Place "Combined" at the end
    # sorted_radii = [domain_subdomain_to_radii[label] for label in sorted_labels]

    # # Step 4: Create the boxplot
    # plt.figure(figsize=(14, 8))
    # plt.boxplot(sorted_radii, labels=sorted_labels, patch_artist=True, boxprops=dict(facecolor='lightblue'))

    # # Customize the plot
    # plt.title("Box and Whisker Plot of Segment Radii by Domain and Subdomain", fontsize=16)
    # plt.xlabel("Domain:Subdomain", fontsize=14)
    # plt.ylabel("Radius", fontsize=14)
    # plt.xticks(rotation=45, ha='right')  # Rotate labels for better readability
    # plt.grid(axis='y', linestyle='--', alpha=0.7)

    # # Step 5: Save the plot to a file
    # output_file = "boxplot_with_combined_and_subdomains.png"  # Replace with your desired output path
    # plt.tight_layout()
    # plt.savefig(output_file, dpi=300)

    # print(f"Boxplot saved as {output_file}")

    def read_in_vivo_csv(csv_filename):
        in_vivo_data = defaultdict(lambda: defaultdict(dict))
        with open(csv_filename, mode="r", newline="") as file:
            reader = csv.DictReader(file)
            last_stack = 0
            vessel_id = -1
            for row in reader:
                # Convert keys to int
                stack = int(row["Stack"])
                network_id = int(row["sub_domain"])

                # Convert values to float
                vessel_radius = float(row["Radius"])*1e-6
                vessel_length = float(row["Length"])*1e-6
                    
                if stack == last_stack:
                    vessel_id += 1
                else:
                    vessel_id = 0
                    last_stack = deepcopy(stack)

                # Assign to nested dictionary
                in_vivo_data[stack][network_id][vessel_id] = (vessel_radius, vessel_length)
        # config.logger.log(f"Read File: {csv_filename}")
        return in_vivo_data

    def compute_stack_stats_and_save(in_vivo_data, csv_out):
        # Prepare CSV writer
        fieldnames = [
            "Stack", "vessel_count",
            "radius_lower", "radius_median", "radius_upper",
            "length_lower", "length_median", "length_upper"
        ]
        with open(csv_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            # Compute per-stack
            for stack, nets in in_vivo_data.items():
                all_radii  = []
                all_lengths = []
                for net in nets.values():
                    for r, L in net.values():
                        all_radii.append(r)
                        all_lengths.append(L)

                vessel_count = len(all_radii)
                r_q = np.quantile(all_radii,  [0.25, 0.5, 0.75])
                L_q = np.quantile(all_lengths, [0.25, 0.5, 0.75])

                writer.writerow({
                    "Stack":           stack,
                    "vessel_count":    vessel_count,
                    "radius_lower":    r_q[0],
                    "radius_median":   r_q[1],
                    "radius_upper":    r_q[2],
                    "length_lower":    L_q[0],
                    "length_median":   L_q[1],
                    "length_upper":    L_q[2],
                })

    def plot_stacked_histogram(in_vivo_data, what="length", bins=30):
        """
        what: "length" or "radius"
        """
        # 1) Gather per‐stack lists
        data_per_stack = []
        stack_labels   = []
        for stack, nets in sorted(in_vivo_data.items()):
            vals = []
            for net in nets.values():
                for r, L in net.values():
                    vals.append(L if what=="length" else r)
            data_per_stack.append(vals)
            stack_labels.append(f"Stack {stack}")

        # 2) Color‐map: one distinct color per stack
        n = len(data_per_stack)
        cmap   = plt.cm.get_cmap("tab20", n)
        colors = [cmap(i) for i in range(n)]

        # 3) Plot
        plt.figure(figsize=(8, 5))
        plt.hist(
            data_per_stack,
            bins=bins,
            stacked=True,
            color=colors,
            label=stack_labels,
            edgecolor="black",
            linewidth=0.2,
        )
        unit = "m"
        plt.xlabel(f"{what.capitalize()} ({unit})")
        plt.ylabel("Count")
        plt.title(f"Stacked Histogram of all vessel {what}s")
        plt.legend(loc="upper right", ncol=2, fontsize="small")
        plt.tight_layout()
        plt.show()

    in_vivo_data = read_in_vivo_csv(file_path)
    compute_stack_stats_and_save(in_vivo_data,"Cortical_processed.csv")
    







if __name__ == "__main__":
    main()