import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ==============================
# Generate a random gap bet. EM and magnet by 
# dynamic core levitation model 
# SIMULATION PARAMETERS
# ==============================
T = 10.0               # total time [s]
dt = 0.001             # time step [s]
n_steps = int(T/dt)

m = 0.4                # mass [kg]
g = 9.81               # gravity [m/s^2]

# Electromagnet parameters
k_em_nom = 0.05        # nominal EM constant
I_min = 0.5            # min current [A]
I_max = 3.0            # max current [A]

# Permanent Magnet N45 approximation
k_pm = 0.02            # repulsive force constant

# Gap limits
gap_min = 0.001        # 0.1 cm
gap_max = 0.10         # 10 cm

# Noise parameters
temp_fluctuation = 0.005   # EM reduction per temperature effect
wind_fluctuation = 0.005   # EM reduction per wind gust effect

# ==============================
# INITIAL CONDITIONS
# ==============================
x = np.zeros(n_steps)
v = np.zeros(n_steps)
x[0] = 0.05            # initial gap [m]
v[0] = 0.0

time = np.linspace(0, T, n_steps)
# EM current fluctuation (sine wave)
I = I_min + (I_max-I_min)*0.5*(1 + np.sin(2*np.pi*0.5*time))

# Random environmental disturbances
np.random.seed(42)
temp_noise = temp_fluctuation * np.random.randn(n_steps)       # temperature effect
wind_noise = wind_fluctuation * np.random.randn(n_steps)       # wind effect
env_noise = temp_noise + wind_noise                             # total environmental effect

# ==============================
# SIMULATION LOOP
# ==============================
for i in range(n_steps-1):
    # Effective EM constant with noise
    k_em = k_em_nom * (1 - env_noise[i])
    
    # Forces
    F_em = k_em * I[i]**2 / x[i]**2
    F_pm = k_pm / x[i]**2
    F_net = m*g - F_em - F_pm
    
    # Acceleration & integration
    a = F_net / m
    v[i+1] = v[i] + a*dt
    x[i+1] = x[i] + v[i+1]*dt
    
    # Enforce physical limits
    if x[i+1] < gap_min:
        x[i+1] = gap_min
        v[i+1] = 0.0
    if x[i+1] > gap_max:
        x[i+1] = gap_max
        v[i+1] = 0.0

# ==============================
# SAVE DASHBOARD IMAGE
# ==============================
plt.figure(figsize=(10,5))
plt.plot(time, x*1000, label="Gap [mm]")
plt.plot(time, I*2, '--', label="EM Current x2 [A]")
plt.xlabel("Time [s]")
plt.ylabel("Gap [mm]")
plt.title("Maglev Gap + EM Current + Environmental Noise")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("gap_dashboard_with_noise.jpg")
plt.close()
print("✓ Dashboard JPEG saved")

# ==============================
# CREATE ANIMATION VIDEO
# ==============================
fig, ax = plt.subplots(figsize=(10,5))
ax.set_xlim(0, T)
ax.set_ylim(0, np.max(x)*1000*1.1)
ax.set_xlabel("Time [s]")
ax.set_ylabel("Gap [mm]")
ax.set_title("Dynamic Gap Simulation with Noise")
line_gap, = ax.plot([], [], 'b-', label="Gap [mm]")
line_curr, = ax.plot([], [], 'r--', label="EM Current x2 [A]")
ax.legend()
ax.grid(True)

def init():
    line_gap.set_data([], [])
    line_curr.set_data([], [])
    return line_gap, line_curr

def update(frame):
    line_gap.set_data(time[:frame], x[:frame]*1000)
    line_curr.set_data(time[:frame], I[:frame]*2)
    return line_gap, line_curr

anim = FuncAnimation(fig, update, frames=range(0, n_steps, 5),
                     init_func=init, blit=True)

writer = FFMpegWriter(fps=30, metadata={'artist':'Maglev Sim'}, bitrate=1800)
anim.save("gap_simulation_with_noise.mp4", writer=writer)
plt.close()
print("✓ MP4 video saved")
