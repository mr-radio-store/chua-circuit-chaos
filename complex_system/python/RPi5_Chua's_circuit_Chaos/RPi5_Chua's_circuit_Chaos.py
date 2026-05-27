import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ===============================
# Chua's Circuit by Chaos Theory
# 1. Base Parameters
# ===============================
alpha_base = 15.6
beta_base = 28
m0_base = -1.143
m1_base = -0.714

dt = 0.01
steps = 50000

# ===============================
# 2. Noise Settings
# ===============================
process_noise_strength = 0.02
measurement_noise_strength = 0.01
drift_strength = 0.00001     # slow thermal drift
noise_bandwidth = 0.05       # low-pass filtering factor

np.random.seed(42)

# ===============================
# 3. Colored Noise Generator
# ===============================
class ColoredNoise:
    def __init__(self, dim, bandwidth):
        self.state = np.zeros(dim)
        self.bandwidth = bandwidth

    def sample(self):
        white = np.random.randn(len(self.state))
        self.state = (1 - self.bandwidth) * self.state + self.bandwidth * white
        return self.state

noise_gen = ColoredNoise(3, noise_bandwidth)

# ===============================
# 4. Nonlinear Function
# ===============================
def f(x, m0, m1):
    return m1*x + 0.5*(m0-m1)*(np.abs(x+1)-np.abs(x-1))

# ===============================
# 5. Chua System (Realistic Version)
# ===============================
def chua(state, alpha, beta, m0, m1):

    x, y, z = state

    dx = alpha*(y - x - f(x, m0, m1))
    dy = x - y + z
    dz = -beta*y

    # Process colored noise (scaled correctly)
    process_noise = process_noise_strength * np.sqrt(dt) * noise_gen.sample()

    return np.array([dx, dy, dz]) + process_noise

# ===============================
# 6. RK4 Integrator
# ===============================
def rk4_step(state, dt, alpha, beta, m0, m1):
    k1 = chua(state, alpha, beta, m0, m1)
    k2 = chua(state + 0.5*dt*k1, alpha, beta, m0, m1)
    k3 = chua(state + 0.5*dt*k2, alpha, beta, m0, m1)
    k4 = chua(state + dt*k3, alpha, beta, m0, m1)
    return state + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

# ===============================
# 7. Simulation with Drift
# ===============================
state = np.array([0.1, 0.0, 0.0])
trajectory = np.zeros((steps, 3))

alpha = alpha_base
beta = beta_base
m0 = m0_base
m1 = m1_base

for i in range(steps):

    # Slow parameter drift (temperature variation)
    alpha += drift_strength * np.random.randn()
    beta += drift_strength * np.random.randn()

    state = rk4_step(state, dt, alpha, beta, m0, m1)
    trajectory[i] = state

# ===============================
# 8. Measurement Noise (ADC effect)
# ===============================
measured_trajectory = trajectory + \
    measurement_noise_strength * np.random.randn(*trajectory.shape)

# ===============================
# 9. Animation
# ===============================
fig, ax = plt.subplots()
ax.set_title("Chua Circuit - Realistic Simulation")
ax.set_xlabel("x (measured)")
ax.set_ylabel("y (measured)")
ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)

line, = ax.plot([], [], lw=0.7)

def update(frame):
    line.set_data(measured_trajectory[:frame, 0],
                  measured_trajectory[:frame, 1])
    return line,

ani = FuncAnimation(
    fig,
    update,
    frames=range(0, steps, 10),
    interval=1,
    blit=True
)

# ===============================
# 10. Save MP4
# ===============================
writer = FFMpegWriter(fps=60)
ani.save("chua_realistic.mp4", writer=writer)

# ===============================
# 11. Save Snapshot
# ===============================
plt.figure()
plt.plot(measured_trajectory[:,0],
         measured_trajectory[:,1], linewidth=0.7)
plt.title("Chua Realistic Attractor")
plt.xlabel("x")
plt.ylabel("y")
plt.savefig("chua_realistic.jpg", dpi=300)

plt.show()

print("Realistic simulation complete.")
