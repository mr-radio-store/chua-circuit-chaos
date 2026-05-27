import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ============================================================
# Antena Detection with Genetics Algorithm
# 1. GLOBAL SETTINGS
# ============================================================

np.random.seed(42)
OUTPUT_PREFIX = "ga_antenna_realistic"

# ============================================================
# 2. GA PARAMETERS
# ============================================================

POP_SIZE = 30
GENERATIONS = 60
MUTATION_RATE = 0.12
CROSSOVER_RATE = 0.8
ELITE_RATIO = 0.4

# ============================================================
# 3. ANTENNA DESIGN & PHYSICAL PARAMETERS
# ============================================================

# Geometry bounds (meters)
L_MIN, L_MAX = 0.01, 0.06
W_MIN, W_MAX = 0.01, 0.06

# Target operating frequency (GHz)
F_TARGET = 2.4   # WiFi / ISM band

# Speed of light
C = 3e8

# ============================================================
# 4. REALISTIC SURROGATE FITNESS FUNCTION
# ============================================================

def antenna_fitness(L, W):
    """
    Realistic surrogate antenna model
    approximating EM behavior.
    """

    # --- Resonant frequency approximation ---
    f_res = C / (2 * L) / 1e9  # GHz (half-wave patch approx)
    freq_error = abs(f_res - F_TARGET)

    # --- Gain model ---
    gain = np.exp(-freq_error**2 / 0.5)

    # --- Bandwidth approximation ---
    bandwidth = 0.1 + 0.4 * W / L   # wider antennas → wider BW

    # --- Radiation efficiency ---
    efficiency = np.exp(-((L - 0.03)**2 + (W - 0.04)**2) / 0.0004)

    # --- Size penalty (compact designs preferred) ---
    size_penalty = 0.2 * (L * W)

    # --- Manufacturing / measurement noise ---
    noise = np.random.normal(0, 0.02)

    # --- Combined scalar fitness ---
    fitness = (
        1.5 * gain +
        0.8 * bandwidth +
        1.2 * efficiency -
        2.0 * freq_error -
        size_penalty +
        noise
    )

    return fitness

# ============================================================
# 5. GENETIC OPERATORS
# ============================================================

def initialize_population():
    return np.column_stack((
        np.random.uniform(L_MIN, L_MAX, POP_SIZE),
        np.random.uniform(W_MIN, W_MAX, POP_SIZE)
    ))

def selection(population, fitness):
    elite_count = int(POP_SIZE * ELITE_RATIO)
    return population[np.argsort(fitness)[-elite_count:]]

def crossover(p1, p2):
    if np.random.rand() < CROSSOVER_RATE:
        alpha = np.random.rand()
        return alpha * p1 + (1 - alpha) * p2
    return p1.copy()

def mutation(ind):
    if np.random.rand() < MUTATION_RATE:
        ind += np.random.normal(0, 0.003, size=2)
    ind[0] = np.clip(ind[0], L_MIN, L_MAX)
    ind[1] = np.clip(ind[1], W_MIN, W_MAX)
    return ind

# ============================================================
# 6. MAIN GA LOOP
# ============================================================

population = initialize_population()
history = []

for gen in range(GENERATIONS):
    fitness = np.array([antenna_fitness(L, W) for L, W in population])
    best_idx = np.argmax(fitness)

    history.append({
        "generation": gen,
        "best_fitness": fitness[best_idx],
        "best_L": population[best_idx][0],
        "best_W": population[best_idx][1]
    })

    selected = selection(population, fitness)
    new_population = []

    while len(new_population) < POP_SIZE:
        p1, p2 = selected[np.random.randint(len(selected), size=2)]
        child = mutation(crossover(p1, p2))
        new_population.append(child)

    population = np.array(new_population)

df = pd.DataFrame(history)
df.to_csv(f"{OUTPUT_PREFIX}_tracking.csv", index=False)

# ============================================================
# 7. STATIC FIGURES
# ============================================================

plt.figure(figsize=(7,4))
plt.plot(df["generation"], df["best_fitness"])
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.title("GA Antenna Optimization (Realistic Surrogate)")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{OUTPUT_PREFIX}_fitness.jpeg", dpi=300)
plt.close()

plt.figure(figsize=(6,5))
plt.scatter(df["best_L"], df["best_W"], c=df["generation"], cmap="viridis")
plt.colorbar(label="Generation")
plt.xlabel("Length L (m)")
plt.ylabel("Width W (m)")
plt.title("Antenna Design Evolution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_PREFIX}_design_evolution.jpeg", dpi=300)
plt.close()

# ============================================================
# 8. SIMULATION ANIMATION (MP4)
# ============================================================

fig, ax = plt.subplots(figsize=(6,5))
ax.set_xlim(L_MIN, L_MAX)
ax.set_ylim(W_MIN, W_MAX)
ax.set_xlabel("Length L (m)")
ax.set_ylabel("Width W (m)")
ax.set_title("GA Antenna Optimization Simulation")

scatter = ax.scatter([], [], c=[], cmap="viridis",
                     vmin=0, vmax=GENERATIONS)

def init():
    scatter.set_offsets(np.empty((0,2)))
    return scatter,

def update(frame):
    sub = df.iloc[:frame+1]
    scatter.set_offsets(np.column_stack((sub["best_L"], sub["best_W"])))
    scatter.set_array(sub["generation"])
    ax.set_title(f"Generation {frame}")
    return scatter,

ani = FuncAnimation(fig, update, frames=GENERATIONS, blit=True)

writer = FFMpegWriter(fps=6, bitrate=1800)
ani.save(f"{OUTPUT_PREFIX}_simulation.mp4", writer=writer)
plt.close()

print("Realistic GA simulation completed.")
