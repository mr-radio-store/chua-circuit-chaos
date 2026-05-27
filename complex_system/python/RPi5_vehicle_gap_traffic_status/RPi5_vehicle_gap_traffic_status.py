import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ============================================================
# Vehicle gap on traffic jam effect
# 1. SETTINGS
# ============================================================

np.random.seed(42)
OUTPUT_PREFIX = "traffic_realistic_sim"

# Simulation parameters
N_CARS = 50           # number of vehicles
ROAD_LENGTH = 800     # meters
TIME_STEPS = 150
DT = 0.5              # time step in seconds

# Vehicle dynamics
MAX_SPEED = 33        # m/s (~120 km/h)
MIN_SPEED = 0         # m/s
ACCEL = 2.5           # max acceleration m/s^2
DECEL = 5.0           # max deceleration m/s^2
SAFE_GAP_BASE = 5     # base safe gap in meters

# Environmental noises
BASE_NOISE = 0.3      # basic speed fluctuation
SLIPPERY_ROAD = 1.0   # extra deceleration probability
HEAVY_STORM = 0.5     # max speed reduction
ROUGH_ROAD = 0.3      # lateral fluctuation
ZIGZAG_ROAD = 0.5     # lateral zigzag offset

# Driver aggression factor (0.5 calm, 1.5 aggressive)
aggression = np.random.uniform(0.8, 1.5, N_CARS)

# ============================================================
# 2. INITIALIZE VEHICLES
# ============================================================

positions = np.linspace(0, ROAD_LENGTH - ROAD_LENGTH/N_CARS, N_CARS)
speeds = np.random.uniform(20, 25, N_CARS)  # initial speeds
y_positions = np.zeros((TIME_STEPS, N_CARS))  # lateral offset
history = []
speed_history = []

# ============================================================
# 3. SIMULATION LOOP
# ============================================================

for t in range(TIME_STEPS):
    new_positions = positions.copy()
    new_speeds = speeds.copy()
    
    for i in range(N_CARS):
        # Car in front (periodic boundary)
        j = (i + 1) % N_CARS
        gap = positions[j] - positions[i]
        if gap <= 0:
            gap += ROAD_LENGTH

        # Aggression adjusts safe gap
        safe_gap = SAFE_GAP_BASE / aggression[i]

        # Environment noise
        env_noise = np.random.normal(0, BASE_NOISE)
        if np.random.rand() < 0.15:  # slippery patch probability
            env_noise -= np.random.normal(0, SLIPPERY_ROAD)
        if np.random.rand() < 0.1:  # storm probability
            max_speed_env = MAX_SPEED * (1 - HEAVY_STORM)
        else:
            max_speed_env = MAX_SPEED

        # Car-following model
        desired_speed = min(max_speed_env, gap - safe_gap)
        accel = ACCEL * aggression[i] * (desired_speed - speeds[i]) / MAX_SPEED
        accel = np.clip(accel, -DECEL, ACCEL)

        # Rough road / random fluctuation
        accel += np.random.normal(0, ROUGH_ROAD)

        # Update speed and position
        new_speeds[i] = speeds[i] + accel * DT + env_noise
        new_speeds[i] = np.clip(new_speeds[i], MIN_SPEED, max_speed_env)
        new_positions[i] = (positions[i] + new_speeds[i] * DT) % ROAD_LENGTH

        # Lateral zigzag
        y_positions[t, i] = np.random.normal(0, ZIGZAG_ROAD)

    positions = new_positions
    speeds = new_speeds
    history.append(positions.copy())
    speed_history.append(speeds.copy())

history = np.array(history)
speed_history = np.array(speed_history)

# ============================================================
# 4. SAVE TRACKING DATA
# ============================================================

df = pd.DataFrame(history, columns=[f"V{i+1}" for i in range(N_CARS)])
df.to_csv(f"{OUTPUT_PREFIX}_tracking.csv", index=False)

# ============================================================
# 5. ANIMATION WITH LABELS
# ============================================================

fig, ax = plt.subplots(figsize=(14,3))
ax.set_xlim(0, ROAD_LENGTH)
ax.set_ylim(-3, 3)
ax.set_xlabel("Road position (m)")
ax.set_ylabel("Lateral offset (m)")
ax.set_title("Realistic Traffic Simulation")

scat = ax.scatter([], [], s=80, c='blue')
labels = [ax.text(0,0,"", fontsize=7, ha="center") for _ in range(N_CARS)]

def init():
    scat.set_offsets(np.empty((0,2)))
    for label in labels:
        label.set_text("")
    return [scat] + labels

def update(frame):
    pos_frame = history[frame]
    y_frame = y_positions[frame]
    
    scat.set_offsets(np.column_stack((pos_frame, y_frame)))
    
    for i, label in enumerate(labels):
        label.set_position((pos_frame[i], y_frame[i]+0.2))
        label.set_text(f"V{i+1}")  # Only car number
    
    ax.set_title(f"Time step {frame}")
    return [scat] + labels

ani = FuncAnimation(fig, update, frames=TIME_STEPS, init_func=init, blit=True)

writer = FFMpegWriter(fps=6, bitrate=1800)
ani.save(f"{OUTPUT_PREFIX}_simulation.mp4", writer=writer)
plt.close()

print("Realistic competitive traffic simulation completed.")
print(f"Saved files: {OUTPUT_PREFIX}_tracking.csv and {OUTPUT_PREFIX}_simulation.mp4")
