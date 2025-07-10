import numpy as np
import os
import matplotlib.pyplot as plt

def main():
    # x_min = 0.5
    # x_max = 4.2
    # x = np.linspace(0.5,x_max,100)
    # y_min = 0.66666666666666666667
    # y_max = 1.5
    # p = 0.6

    # log_min = np.log10(x_min)
    # log_max = np.log10(x_max)
    # log_x = np.log10(x)
    # normalized = (log_x - log_min) / (log_max - log_min)
    # y = y_min + (y_max - y_min) * (normalized)

    # # Plotting
    # plt.figure(figsize=(8, 5))
    # plt.plot(x, y, label='Ratio update factor', color='blue', linewidth=2)

    # # Axis labels and limits
    # plt.xlabel('VEGF Concentration', fontsize=12)
    # plt.ylabel('Ratio update factor', fontsize=12)
    # # plt.xlim(x_min, x_max)
    # # plt.ylim(min(pressure_drop_mmHg), max(pressure_drop_mmHg))

    # # Grid and legend
    # plt.grid(True, linestyle='--', alpha=0.6)
    # plt.legend()
    # plt.tight_layout()

    # # Show plot
    # output_dir = "./diagrams/temp"
    # os.makedirs(output_dir, exist_ok=True)
    # file_name = f"metabolic_feedback_ratio_update.png"
    # save_path = os.path.join(output_dir, file_name)
    # plt.savefig(save_path)
    # print(f"Saving Figure to {save_path}")
    # plt.close()

    def pries_viscosity(haematocrit_discharge, radius, temperature=37):
        #basic establishing coefficients
        H = haematocrit_discharge
        diameter = 2 * radius
        #chain of viscosity calculations
        viscosity_water_0 = 1.808 #centipoise viscosity at 0 degrees celcius
        viscosity_ref = 1.8*viscosity_water_0/(1+0.0337*temperature+0.00022*temperature*temperature) #reference viscosity adjusting from water to blood
        #viscosity_nominal = viscosity_ref*(6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645))) #value of a nominal viscosity with H=0.45
        viscosity_nominal_ref = (6*np.exp(-0.085*diameter)+3.2-2.44*np.exp(-0.06*np.power(diameter, 0.645)))
        C11 = (0.8+np.exp(-0.075*diameter)) #C is a diameter dependent parameter
        C12 = (-1+1/(1+np.power(diameter, 12)*1e-11))
        C1 = C11*C12
        C2 = 1/(1+np.power(diameter, 12)*1e-11)
        C = C1 + C2
        
        #V1 = (viscosity_nominal/viscosity_ref)-1
        V1 = (viscosity_nominal_ref)-1
        # self.logger.log(f"H: {H}, C: {C}")
        V2_top = np.power(1-H,C)-1
        V2_bot = np.power(1-0.45,C)-1
        V2 = (V2_top)/(V2_bot)
        V3 = np.power((diameter/(diameter-1.1)),2)
        
        relative_viscosity = ((1+V1*V2*V3)*V3)
        viscosity_vessel = viscosity_ref*relative_viscosity

        return viscosity_vessel

    haematocrit_range = np.linspace(0.2,0.8,101)
    diameter_range = np.linspace(5,15,101)

    # Create mesh for plotting (H on one axis, D on the other)
    D_grid, H_grid = np.meshgrid(diameter_range, haematocrit_range, indexing='ij')

    # Compute Z-values
    Z = np.zeros_like(D_grid)
    for i in range(D_grid.shape[0]):
        for j in range(D_grid.shape[1]):
            Z[i, j] = pries_viscosity(H_grid[i, j], D_grid[i, j] / 2) * 1e-3

    # Plot
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=15)

    surf = ax.plot_surface(
        D_grid, H_grid, Z,
        cmap='viridis',
        edgecolor='k',
        alpha=0.85
    )

    ax.set_ylabel('Discharge Haematocrit (%)')
    ax.set_xlabel('Diameter (μm)')
    ax.set_zlabel('Viscosity (Pa s)')
    fig.colorbar(surf, shrink=0.5, aspect=10)

    plt.tight_layout()
    output_dir = "./diagrams/temp"
    os.makedirs(output_dir, exist_ok=True)
    file_name = f"Viscosity Profile.png"
    save_path = os.path.join(output_dir, file_name)
    plt.savefig(save_path)
    print(f"Saving Figure to {save_path}")
    plt.close()

if __name__ == "__main__":
    main()