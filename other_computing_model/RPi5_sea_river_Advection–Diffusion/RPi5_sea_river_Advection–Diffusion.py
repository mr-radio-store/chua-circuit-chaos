import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ================================
# sea vs river mix under Advection–Diffusion Equation
# 1. Settings
# ================================
length = 1000          # domain length in meters
dx = 10                # spatial step
nx = int(length/dx)
dt = 3600              # 1 hour timestep
total_days = 30        # simulate 30 days
nt = int(total_days*24) # total timesteps

U = 0.5                # river flow velocity (m/s)
K = 0.1                # diffusion coefficient (m^2/s)

# Salinity array (PSU): 0 = freshwater, 35 = sea water
C = np.zeros(nx)
C[:5] = 0
C[5:] = 35

# Save snapshots and metrics
snapshots = []
freshwater_fraction = []

# Stability warning
if dt > dx**2 / (2*K):
    print("Warning: dt may be too large for stability. Reduce dt or increase dx.")

# ================================
# 2. Simulation loop
# ================================
for n in range(nt):
    C_new = C.copy()
    for i in range(1, nx-1):
        # Advection and diffusion
        adv = -U * (C[i] - C[i-1]) / dx
        diff = K * (C[i+1] - 2*C[i] + C[i-1]) / dx**2

        # ================================
        # Add extra noise for realism
        # ================================
        # Rainfall pulse (random increase of freshwater)
        rain = 0
        if np.random.rand() < 0.001:  # rare rainfall event
            rain = -np.random.rand()*5  # reduces salinity locally
        
        # Soil/runoff variability (small random effect on diffusion)
        soil_noise = np.random.randn()*0.02
        
        # Fish or boat turbulence (small random mixing)
        bio_turbulence = np.random.randn()*0.05

        C_new[i] = C[i] + dt * (adv + diff) + rain + soil_noise + bio_turbulence
    
    # Boundary conditions
    C_new[0] = 0       # river inflow
    C_new[-1] = 35     # open sea
    # Clip to realistic salinity
    C_new = np.clip(C_new, 0, 35)
    C = C_new.copy()
    
    # Save snapshot every 6 hours for animation
    if n % 6 == 0:
        snapshots.append(C.copy())
    
    # Track average freshwater fraction (0-1)
    freshwater_fraction.append(np.mean(1 - C/35))

# ================================
# 3. Animation (MP4)
# ================================
fig, ax = plt.subplots(figsize=(8,5))
x = np.linspace(0, length, nx)
line, = ax.plot(x, snapshots[0], color='blue')
ax.set_ylim(0, 35)
ax.set_xlabel("Distance from River Mouth (m)")
ax.set_ylabel("Salinity (PSU)")
ax.set_title("River-Sea Mixing Over Time (with noise)")

def animate(i):
    line.set_ydata(snapshots[i])
    ax.set_title(f"River-Sea Mixing: Hour {i*6}")
    return line,

anim = FuncAnimation(fig, animate, frames=len(snapshots), interval=200)
writer = FFMpegWriter(fps=5)
anim.save("river_sea_mixing_noise.mp4", writer=writer)
plt.close()

# ================================
# 4. Plot freshwater fraction over time
# ================================
plt.figure(figsize=(8,5))
time_hours = np.arange(len(freshwater_fraction))
plt.plot(time_hours/24, freshwater_fraction, color='green')
plt.xlabel("Time (days)")
plt.ylabel("Average Freshwater Fraction")
plt.title("Freshwater Fraction Over Time (with noise)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("freshwater_fraction_noise.jpeg", dpi=150)
plt.show()
