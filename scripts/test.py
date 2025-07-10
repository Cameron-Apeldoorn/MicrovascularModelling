import numpy as np
import matplotlib.pyplot as plt
from os.path import join as os_path_join

def main():
    def calculate_radius_change_resist_force_tapered(vessel_radius:float, base_radius:float, k_x:float= 0.05) ->float:
            """
            Calculate the radius change resistance force pulling towards a standard base vessel radius
            This force only ever acts to oppose other changes. 

            :param vessel_radius: The radius of the vessel being considered
            :param base_radius: The base radius value for vessels
            :param k_x: The spring constant associated with the resisting force.
            :return: The radius change resulting from resisting radius change.    
            """ 
            x = base_radius - vessel_radius
            # Apply exponential decay to the resistance force for larger x values
            # Decay factor set such that resistance drops to 30% at abs(x) = 6e-6 
            decay_factor = 200000
            decay = np.exp(decay_factor * abs(x)) if x < 0 else 1
            delta_r_res = k_x * x * decay
            return delta_r_res

    def calculate_radius_change_force_for_wss(mean_wss:float, vessel_radius:float, k_down:float, k_up:float, lower_bound:float=0.6, upper_bound:float=4, wss_base:float=1, delta_t:float=5e-7)->float:
        """
        Calculate the radius change that would result from the wss the vessel is exposed to

        :param mean_wss: The current wss value in the system.
        :param vessel_radius: The radius of the vessel being considered
        :param k_down: A static rate controlling parameter for shrinkage.
        :param k_up: A static rate controlling parameter for growth.
        :param lower_bound: The lower bound for wss below which shrinkage occurs.
        :param lower_bound: The upper bound for wss above which growth occurs.
        :param wss_base: The base wss that we are trying to correct towards.
        :param delta_t: A step size controlling parameter.
        :return: The radius change resulting from wss.    
        """
        if mean_wss <= lower_bound:
            r_wss_scale = - (k_down * delta_t * (mean_wss - wss_base) + vessel_radius) / vessel_radius
            delta_r_wss = k_down * delta_t * (mean_wss - wss_base)

        elif mean_wss >= upper_bound:
            r_wss_scale = (k_up * delta_t * (mean_wss - wss_base) + vessel_radius) / vessel_radius
            delta_r_wss = k_up * delta_t * (mean_wss - wss_base)

        else:
            delta_r_wss = 0
        
        return delta_r_wss

    base_r = 3e-6
    test_r = np.linspace(base_r,3*base_r, 200)
    k_x = [i*0.003 for i in range(1,11)]
    k_up = 0.25

    growth_dict = {}
    for k in k_x:
        test_growth = [calculate_radius_change_force_for_wss(3.,r,1.,k_up,0.75,1.,1.,2e-7) for r in test_r]
        test_res = [calculate_radius_change_resist_force_tapered(r,base_r,k) for r in test_r]
        res_growth = np.array(test_growth)+np.array(test_res)
        growth_dict[k] = [max(r_g,0) for r_g in res_growth]

    plt.figure(figsize=(16, 12))
    num_strategies = len(k_x)
    cmap = plt.get_cmap('viridis')  # Or 'plasma', 'cividis', 'tab20', etc.
    colors = cmap(np.linspace(0, 1, num_strategies))
    for i,k in enumerate(k_x):    
        plt.plot(test_r, growth_dict[k], marker='o',label=f"k_up={k}", color=colors[i])
    plt.title(f"Example Resistance Curve")
    plt.xlabel("Vessel Radius")
    plt.ylabel("Radius Change Resistance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    output_dir = "./diagrams"
    file_name = f"Example_Resistance_Curve.png"
    save_path = os_path_join(output_dir, file_name)
    plt.savefig(save_path)
    plt.close()

    print(f"Graph saved to {save_path}")
    
if __name__ == "__main__":
    main()