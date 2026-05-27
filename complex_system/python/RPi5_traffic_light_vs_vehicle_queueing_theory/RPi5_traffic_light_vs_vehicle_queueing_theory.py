# =====================================================
# SMART TRAFFIC LIGHT SIMULATION (MOVEMENT-AWARE, FAST) by Queueing Theory (Foundational & Simple)
# Vehicles + Pedestrians + MP4 + JPEG
# Raspberry Pi 5 friendly
# =====================================================

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import os

# =====================================================
# 1. VEHICLE DEFINITIONS
# =====================================================
VEHICLES = {
    "bicycle":   {"ecu": 0.3, "speed": 4.0,  "len": 1.8},
    "motorbike": {"ecu": 0.5, "speed": 6.0,  "len": 2.0},
    "car":       {"ecu": 1.0, "speed": 10.0, "len": 4.5},
    "van":       {"ecu": 1.5, "speed": 9.0,  "len": 6.0},
    "bus":       {"ecu": 2.0, "speed": 7.0,  "len": 10.0},
    "truck":     {"ecu": 2.5, "speed": 6.0,  "len": 12.0}
}

DIRECTIONS = ["N", "S", "E", "W"]

# =====================================================
# 2. QUEUES + MOVEMENT STATE
# =====================================================
queues = {d: {v: 0 for v in VEHICLES} for d in DIRECTIONS}

movement = {
    d: {"front_pos": 0.0, "queue_len": 0.0}
    for d in DIRECTIONS
}

# =====================================================
# 3. PARAMETERS
# =====================================================
dt = 1.0
gap = 2.0
alpha = 0.08
SIM_TIME = 10   # <10s for fast simulation

CYCLE_TIME = 6   # short cycle for demo
GREEN_TIME = {"NS": 3, "EW": 3}

ARRIVAL_RATE = {
    "bicycle": 0.10, "motorbike": 0.15, "car": 0.20,
    "van": 0.05, "bus": 0.02, "truck": 0.03
}

PEDESTRIAN_RATE = 0.25
PED_BLOCK_TIME = (1, 2)
PED_SPEED_FACTOR = 0.6
pedestrian_block = {"NS": 0, "EW": 0}

# =====================================================
# 4. CORE FUNCTIONS
# =====================================================
def total_ecu(queue):
    return sum(queue[v] * VEHICLES[v]["ecu"] for v in queue)

def avg_vehicle_length(queue):
    n = sum(queue.values())
    if n == 0: return 0
    return sum(queue[v] * VEHICLES[v]["len"] for v in queue) / n

def effective_speed(queue, ped_factor):
    ecu = total_ecu(queue)
    v_free = np.mean([VEHICLES[v]["speed"] for v in VEHICLES])
    return v_free * np.exp(-alpha * ecu) * ped_factor

def light_phase(t):
    return "NS" if (t % CYCLE_TIME) < GREEN_TIME["NS"] else "EW"

# =====================================================
# 5. ARRIVALS
# =====================================================
def vehicle_arrivals(direction):
    state = movement[direction]
    queue = queues[direction]
    for v in queue:
        n = np.random.poisson(ARRIVAL_RATE[v])
        queue[v] += n
        state["queue_len"] += n * (VEHICLES[v]["len"] + gap)
    state["front_pos"] = state["queue_len"]

def pedestrian_arrivals():
    if np.random.rand() < PEDESTRIAN_RATE:
        axis = np.random.choice(["NS", "EW"])
        pedestrian_block[axis] = np.random.randint(*PED_BLOCK_TIME)

# =====================================================
# 6. MOVEMENT SERVICE
# =====================================================
def move_vehicles(direction, axis):
    queue = queues[direction]
    state = movement[direction]
    if sum(queue.values()) == 0: return
    ped_factor = PED_SPEED_FACTOR if pedestrian_block[axis] > 0 else 1.0
    v = effective_speed(queue, ped_factor)
    dx = v * dt
    state["front_pos"] -= dx
    while state["front_pos"] <= 0 and sum(queue.values()) > 0:
        for vtype in queue:
            if queue[vtype] > 0:
                queue[vtype] -= 1
                state["queue_len"] -= (VEHICLES[vtype]["len"] + gap)
                break
        state["front_pos"] += avg_vehicle_length(queue) + gap

# =====================================================
# 7. DATA STORAGE
# =====================================================
history = {d: [] for d in DIRECTIONS}

# =====================================================
# 8. MAIN LOOP
# =====================================================
for t in range(SIM_TIME):
    for d in DIRECTIONS:
        vehicle_arrivals(d)
    pedestrian_arrivals()
    phase = light_phase(t)
    if phase == "NS":
        move_vehicles("N", "NS")
        move_vehicles("S", "NS")
    else:
        move_vehicles("E", "EW")
        move_vehicles("W", "EW")
    for axis in pedestrian_block:
        pedestrian_block[axis] = max(0, pedestrian_block[axis] - 1)
    for d in DIRECTIONS:
        history[d].append(total_ecu(queues[d]))

# =====================================================
# 9. SAVE JPEG + MP4
# =====================================================
os.makedirs("frames", exist_ok=True)
fig, ax = plt.subplots(figsize=(6,4))
max_ecu = max(max(v) for v in history.values()) + 5

def update(frame):
    ax.clear()
    ax.bar(["North","South","East","West"],
           [history["N"][frame], history["S"][frame],
            history["E"][frame], history["W"][frame]],
           color=['blue','green','red','orange'])
    ax.set_ylim(0, max_ecu)
    ax.set_ylabel("Queue Length (ECU)")
    ax.set_title(f"Traffic Simulation t={frame}s")
    plt.savefig(f"frames/frame_{frame:04d}.jpg", dpi=150)

ani = FuncAnimation(fig, update, frames=SIM_TIME, interval=500)
ani.save("traffic_simulation_fast.mp4", writer=FFMpegWriter(fps=2))
plt.close()

print("✔ Fast movement-aware simulation complete")
print("✔ JPEG frames saved in ./frames/")
print("✔ MP4 saved as traffic_simulation_fast.mp4")
