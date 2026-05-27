import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ================================
# Fire distribution bet. city and forest by Rothermel
# 1. Grid Settings
# ================================
nx, ny = 50, 50
grid = np.zeros((nx, ny), dtype=int)  # 0=unburned, 1=burning, 2=burned

# Forest (top half) / City (bottom half)
forest_mask = np.zeros_like(grid, dtype=bool)
forest_mask[:nx//2, :] = True
city_mask = ~forest_mask

# Fuel load & moisture
fuel = np.zeros_like(grid, dtype=float)
fuel[forest_mask] = 1.0   # full fuel in forest
fuel[city_mask] = 0.3     # lower fuel in city

moisture = np.ones_like(grid, dtype=float)
moisture[forest_mask] = np.random.uniform(0.1, 0.3, size=np.sum(forest_mask))  # dry forest
moisture[city_mask] = np.random.uniform(0.2, 0.5, size=np.sum(city_mask))      # city

# Add some building blocks/roads in city
for _ in range(20):
    x, y = np.random.randint(nx//2, nx), np.random.randint(0, ny)
    fuel[x, y] = 0.0  # non-flammable

# ================================
# 2. Fire Spread Parameters
# ================================
ROS_forest_base = 0.8  # base rate of spread forest
ROS_city_base = 0.2    # base rate of spread city
wind_dirs = [(1,0), (-1,0), (0,1), (0,-1)]
wind_strength_base = 0.2

temperature = 30  # °C
humidity = 40     # %

# Ignite forest
ignite_x, ignite_y = nx//4, ny//2
grid[ignite_x, ignite_y] = 1

# Store snapshots & burned area
snapshots = [grid.copy()]
burned_forest = []
burned_city = []

# ================================
# 3. Simulation Loop
# ================================
timesteps = 50
for t in range(timesteps):
    new_grid = grid.copy()
    
    # Random wind each step
    wind_dir = wind_dirs[np.random.randint(0,4)]
    wind_strength = wind_strength_base + np.random.uniform(-0.05,0.05)
    
    for i in range(nx):
        for j in range(ny):
            if grid[i, j] == 1:
                new_grid[i, j] = 2  # burned out
                
                # Spread to neighbors
                for di in [-1,0,1]:
                    for dj in [-1,0,1]:
                        ni, nj = i+di, j+dj
                        if 0 <= ni < nx and 0 <= nj < ny and grid[ni,nj] == 0 and fuel[ni,nj] > 0:
                            # Base ROS
                            ROS = ROS_forest_base if forest_mask[ni,nj] else ROS_city_base
                            # Fuel factor
                            fuel_factor = fuel[ni,nj]
                            # Moisture factor
                            moisture_factor = max(0.1, 1 - moisture[ni,nj])
                            # Temperature & humidity
                            env_factor = 1 + 0.01*(temperature-20) - 0.005*humidity
                            # Wind effect
                            wind_factor = wind_strength if (di,dj) == wind_dir else 0
                            # Spread probability
                            p = ROS * fuel_factor * moisture_factor * env_factor + wind_factor
                            p = min(p, 1.0)
                            
                            if np.random.rand() < p:
                                new_grid[ni, nj] = 1
    grid = new_grid.copy()
    snapshots.append(grid.copy())
    
    # Track burned fraction
    burned_forest.append(np.sum((grid==2) & forest_mask) / np.sum(forest_mask))
    burned_city.append(np.sum((grid==2) & city_mask) / np.sum(city_mask))

# ================================
# 4. Animation MP4
# ================================
fig, ax = plt.subplots(figsize=(6,6))
cmap = plt.cm.get_cmap('hot', 3)  # 3 discrete colors: unburned, burning, burned
im = ax.imshow(snapshots[0], cmap=cmap, vmin=0, vmax=2)
ax.set_title("Forest-City Fire Simulation (Rothermel)")

def animate(i):
    im.set_data(snapshots[i])
    ax.set_title(f"Time Step {i}")
    return [im]

anim = FuncAnimation(fig, animate, frames=len(snapshots), interval=200)
writer = FFMpegWriter(fps=5)
anim.save("fire_simulation_rothermel.mp4", writer=writer)
plt.close()
print("✓ Saved MP4 animation: fire_simulation_rothermel.mp4")

# ================================
# 5. Burned area comparison graph
# ================================
plt.figure(figsize=(8,5))
plt.plot(range(timesteps), burned_forest, color='green', label='Forest')
plt.plot(range(timesteps), burned_city, color='red', label='City')
plt.xlabel("Time Step")
plt.ylabel("Fraction of Area Burned")
plt.title("Burned Area: Forest vs City (Rothermel-inspired)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("fire_burned_forest_city_rothermel.jpeg", dpi=150)
plt.show()
print("✓ Saved JPEG: fire_burned_forest_city_rothermel.jpeg")
