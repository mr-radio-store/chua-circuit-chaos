import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ================================#
# Dust particle simulation city vs rural by Lagrangian Particle Models
# 1. Settings
# ================================
np.random.seed(42)

num_particles = 1000
num_months = 12
dt = 3600  # 1 hour timestep
domain_size = np.array([1000, 1000, 200])  # meters

# Turbulence intensity (m/s)
turbulence_city = 3.0  # increased
turbulence_rural = 1.0

# Gravity
g = 9.81  # m/s^2

# Particle positions [x, y, z]
pos_city = np.random.rand(num_particles,3) * domain_size
pos_rural = np.random.rand(num_particles,3) * domain_size

# Velocities
vel_city = np.zeros_like(pos_city)
vel_rural = np.zeros_like(pos_rural)

# Monthly concentrations
concentration_city = []
concentration_rural = []

# ================================
# 2. Obstacles (buildings/trees)
# ================================
# For simplicity, obstacles are cuboids, defined by [x_min, x_max, y_min, y_max, z_max]
city_buildings = [
    [200, 300, 200, 300, 150],
    [500, 600, 400, 500, 180],
    [700, 800, 100, 200, 120]
]

rural_trees = [
    [150, 170, 150, 170, 20],
    [400, 420, 400, 420, 25],
    [600, 620, 200, 220, 30]
]

# ================================
# 3. Update function
# ================================
def apply_obstacles(pos, vel, obstacles):
    """Simple collision: if inside obstacle, bounce back"""
    for obs in obstacles:
        x_min, x_max, y_min, y_max, z_max = obs
        inside = (pos[:,0]>=x_min) & (pos[:,0]<=x_max) & \
                 (pos[:,1]>=y_min) & (pos[:,1]<=y_max) & \
                 (pos[:,2]<=z_max)
        vel[inside] *= -0.5  # bounce back with energy loss
    return pos, vel

def update(pos, vel, turbulence, obstacles):
    # Random turbulent fluctuation
    turb = np.random.randn(*pos.shape) * turbulence
    # Random wind gust per timestep
    wind_mean = np.array([2.0, 0.0, 0.0])
    gust = np.random.randn(3) * 1.0  # wind variation
    wind = wind_mean + gust
    # Simple drag toward wind
    drag = (wind - vel) * 0.1
    gravity_force = np.array([0,0,-g*0.01])
    vel += drag + gravity_force + turb*0.01
    pos += vel * dt * 0.001  # scale for hourly timestep

    # Obstacles
    pos, vel = apply_obstacles(pos, vel, obstacles)

    # Keep particles in domain
    pos[:,0] = np.clip(pos[:,0],0,domain_size[0])
    pos[:,1] = np.clip(pos[:,1],0,domain_size[1])
    pos[:,2] = np.clip(pos[:,2],0,domain_size[2])
    return pos, vel

# ================================
# 4. Simulation loop
# ================================
frames = []
for month in range(num_months):
    for step in range(30):  # approx 30 hours per month
        pos_city, vel_city = update(pos_city, vel_city, turbulence_city, city_buildings)
        pos_rural, vel_rural = update(pos_rural, vel_rural, turbulence_rural, rural_trees)
    # Monthly average height as proxy for concentration
    concentration_city.append(np.mean(pos_city[:,2]))
    concentration_rural.append(np.mean(pos_rural[:,2]))
    frames.append((pos_city.copy(), pos_rural.copy()))

# ================================
# 5. Animation
# ================================
fig = plt.figure(figsize=(12,6))
ax = fig.add_subplot(121, projection='3d')
ax2 = fig.add_subplot(122, projection='3d')

def animate(i):
    ax.clear()
    ax2.clear()
    ax.set_title(f"City Dust Month {i+1}")
    ax2.set_title(f"Rural Dust Month {i+1}")
    ax.scatter(frames[i][0][:,0], frames[i][0][:,1], frames[i][0][:,2], c='red', s=2)
    ax2.scatter(frames[i][1][:,0], frames[i][1][:,1], frames[i][1][:,2], c='green', s=2)
    ax.set_xlim(0, domain_size[0]); ax.set_ylim(0, domain_size[1]); ax.set_zlim(0, domain_size[2])
    ax2.set_xlim(0, domain_size[0]); ax2.set_ylim(0, domain_size[1]); ax2.set_zlim(0, domain_size[2])

anim = FuncAnimation(fig, animate, frames=num_months, interval=1000)
writer = FFMpegWriter(fps=1)
anim.save("dust_comparison_realistic.mp4", writer=writer)

# ================================
# 6. Plot concentration over months
# ================================
plt.figure()
plt.plot(range(1,num_months+1), concentration_city, 'r-o', label='City')
plt.plot(range(1,num_months+1), concentration_rural, 'g-o', label='Rural')
plt.xlabel("Month")
plt.ylabel("Avg Height / Proxy Concentration")
plt.title("City vs Rural Dust Particle Trend")
plt.legend()
plt.savefig("dust_concentration_realistic.jpeg", dpi=150)
plt.show()
