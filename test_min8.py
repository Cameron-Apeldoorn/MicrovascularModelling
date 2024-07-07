import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# Function to read memory usage data from the file
def read_memory_data():
    while True:
        # Read memory usage data from the file
        data = np.loadtxt('memory_usage.txt')
        yield data

# Function to update the plot
def update(data):
    time = np.arange(0, len(data)/5, 0.2)
    line.set_data(time, data)
    ax.relim()
    ax.autoscale_view()
    return line,

# Start the animation
fig, ax = plt.subplots()
line, = ax.plot([], [], label='Memory Usage (%)')
ax.set_xlabel('Time (seconds)')
ax.set_ylabel('Memory Usage (%)')
ax.set_ylim(0,50)
ax.set_title('Real-Time Memory Usage')

# Animation settings
ani = FuncAnimation(fig, update, frames=read_memory_data, interval=1000, blit=True)
plt.legend()
plt.show()