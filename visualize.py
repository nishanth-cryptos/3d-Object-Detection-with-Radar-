import numpy as np  # type: ignore
import matplotlib.pyplot as plt  # type: ignore

# Simulated radar detections

ranges = np.random.uniform(2, 100, 500)

angles = np.random.uniform(-np.pi/3, np.pi/3, 500)

velocity = np.random.uniform(-20, 20, 500)

# Convert polar to cartesian

x = ranges * np.cos(angles)
y = ranges * np.sin(angles)

plt.figure(figsize=(10,10))

scatter = plt.scatter(
    x,
    y,
    c=velocity,
    cmap='jet',
    s=10
    
)

plt.colorbar(scatter, label='Velocity')

plt.title("Radar Point Cloud")
5
plt.xlabel("X")
plt.ylabel("Y")

plt.grid(True)

plt.axis("equal")

plt.show()