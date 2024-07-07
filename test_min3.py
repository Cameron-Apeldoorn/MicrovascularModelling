from pathlib import Path
import os
import json
import numpy as np

type = 1
path = Path(f"./config/growth_types/growth_type_base.json")

with open(path, "r") as f:
    growth_params = json.load(f)

attractor_source = np.linspace(1e-15,1e-13,5)
attractor_diffusion = np.linspace(1e-10,1e-8,5)
attractor_decay = np.linspace(6e-3,6e-1,5)
inhibition_radius = np.linspace(70e-6,110e-6,5)

for i in range(5):
    growth_params["GROWTH_PARAMETERS"]["attractor_source"] = attractor_source[i]
    for j in range(5):
        growth_params["GROWTH_PARAMETERS"]["attractor_diffusion"] = attractor_diffusion[j]
        for k in range(5):
            growth_params["GROWTH_PARAMETERS"]["attractor_decay"] = attractor_decay[k]
            for l in range(5):
                growth_params["GROWTH_PARAMETERS"]["inhibition_radius"] = inhibition_radius[l]
                with open(path, "w") as f:
                    path = Path(f"./config/growth_types/growth_type_{type}.json")
                    json.dump(growth_params, f)
                    type += 1

                