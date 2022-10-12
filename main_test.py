import numpy as np
from geometry import geometry

node1 = np.array([0,0,0])
node2 = np.array([1,1,1])


length = geometry.segment_length(node1,node2)

print(length)