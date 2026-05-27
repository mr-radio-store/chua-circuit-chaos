import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from datetime import datetime
import json

# ==============================
# SIMULATION PARAMETERS (EXAMPLE)
# ==============================
T = 10.0
dt = 0.05
n_steps = int(T/dt)
n_wheels = 4
detach_wheel = 2
detach_time = 3.0
detach_duration = 1.5
em_force_magnitude = 500.0
gap_height = 0.05
body_mass = 400.0
wheel_mass = 40.0
motor_torque_max = 500.0
motor_power_max = 80000.0
road_roughness_level = 0.02
road_wavelengths = [1.0, 2.0, 5.0]
wheel_radius = 0.3
gear_ratio = 10

# ==============================
# DUMMY ROAD FUNCTION
# ==============================
def road_height(x, wheel_index, t):
    return 0.01*np.sin(2*np.pi*(x/5.0)) + 0.005*np.sin(2*np.pi*t/3.0)

# ==============================
# DATA LOGGER CLASS
# ==============================
class DataLogger:
    def __init__(self, n_steps, n_wheels):
        self.n_wheels = n_wheels
        self.time = np.linspace(0, T, n_steps)
        self.body_x = np.linspace(0, 50, n_steps)
        self.body_z = 0.5 + 0.01*np.sin(2*np.pi*self.time/T)
        self.body_vx = np.gradient(self.body_x, dt)
        self.body_vz = np.gradient(self.body_z, dt)
        self.body_ax = np.gradient(self.body_vx, dt)
        self.body_az = np.gradient(self.body_vz, dt)
        self.body_pitch = 0.05*np.sin(2*np.pi*self.time/T)

        self.motor_torque = 200 + 50*np.sin(2*np.pi*self.time/T)
        self.motor_power = self.motor_torque * self.body_vx
        self.motor_speed = 1000 + 100*np.sin(2*np.pi*self.time/T)
        self.motor_efficiency = 0.9*np.ones(n_steps)
        self.throttle_position = 0.5*np.ones(n_steps)
        self.energy_consumed = np.cumsum(self.motor_power)*dt

        self.road_bumpiness = 0.01*np.random.randn(n_steps)
        self.ride_comfort = 0.5*np.abs(np.random.randn(n_steps))

        self.em_force = np.random.rand(n_steps, n_wheels)*em_force_magnitude
        self.magnetic_gap = 0.05 + 0.01*np.random.rand(n_steps, n_wheels)
        self.detachment_state = np.zeros((n_steps, n_wheels), dtype=bool)
        self.detachment_state[int(detach_time/dt):int((detach_time+detach_duration)/dt), detach_wheel] = True

        self.kinetic_energy = 0.5*body_mass*self.body_vx**2
        self.potential_energy = body_mass*9.81*self.body_z
        self.total_energy = self.kinetic_energy + self.potential_energy

        self.wheel_x = self.body_x[:, None] + 0.5*np.random.randn(n_steps, n_wheels)
        self.wheel_z = self.body_z[:, None] - 0.2 + 0.01*np.random.randn(n_steps, n_wheels)
        self.wheel_vx = np.gradient(self.wheel_x, dt, axis=0)
        self.wheel_vz = np.gradient(self.wheel_z, dt, axis=0)
        self.wheel_omega = np.gradient(self.wheel_vx, dt, axis=0)/wheel_radius
        self.tire_force = np.random.rand(n_steps, n_wheels)*1000
        self.wheel_slip = np.random.rand(n_steps, n_wheels)*0.05
        self.road_height = self.wheel_z + 0.01*np.random.randn(n_steps, n_wheels)

# ==============================
# INITIALIZE DATA LOGGER
# ==============================
data_logger = DataLogger(n_steps, n_wheels)

# ==============================
# EXPORT DATA FUNCTION
# ==============================
def export_comprehensive_data(data_logger, filename="maglev_simulation_data.csv"):
    data_dict = {
        'time_s': data_logger.time,
        'body_x_m': data_logger.body_x,
        'body_z_m': data_logger.body_z,
        'body_vx_m_s': data_logger.body_vx,
        'body_vz_m_s': data_logger.body_vz,
        'body_ax_m_s2': data_logger.body_ax,
        'body_az_m_s2': data_logger.body_az,
        'body_pitch_rad': data_logger.body_pitch,
        'motor_torque_Nm': data_logger.motor_torque,
        'motor_power_W': data_logger.motor_power,
        'motor_speed_RPM': data_logger.motor_speed,
        'motor_efficiency': data_logger.motor_efficiency,
        'throttle_position_%': data_logger.throttle_position,
        'energy_consumed_J': data_logger.energy_consumed,
        'road_bumpiness_m': data_logger.road_bumpiness,
        'ride_comfort_m_s2': data_logger.ride_comfort,
        'em_force_avg_N': np.mean(data_logger.em_force, axis=1),
        'em_force_wheel3_N': data_logger.em_force[:, detach_wheel],
        'magnetic_gap_avg_m': np.mean(data_logger.magnetic_gap, axis=1),
        'magnetic_gap_wheel3_m': data_logger.magnetic_gap[:, detach_wheel],
        'wheel3_detached': data_logger.detachment_state[:, detach_wheel].astype(int),
        'kinetic_energy_J': data_logger.kinetic_energy,
        'potential_energy_J': data_logger.potential_energy,
        'total_energy_J': data_logger.total_energy,
        'wheel_x_avg_m': np.mean(data_logger.wheel_x, axis=1),
        'wheel_z_avg_m': np.mean(data_logger.wheel_z, axis=1),
        'wheel_vx_avg_m_s': np.mean(data_logger.wheel_vx, axis=1),
        'wheel_vz_avg_m_s': np.mean(data_logger.wheel_vz, axis=1),
        'wheel_omega_avg_rad_s': np.mean(data_logger.wheel_omega, axis=1),
        'tire_force_avg_N': np.mean(data_logger.tire_force, axis=1),
        'wheel_slip_avg': np.mean(data_logger.wheel_slip, axis=1)
    }
    for w in range(data_logger.n_wheels):
        data_dict[f'wheel{w+1}_x_m'] = data_logger.wheel_x[:, w]
        data_dict[f'wheel{w+1}_z_m'] = data_logger.wheel_z[:, w]
        data_dict[f'wheel{w+1}_road_height_m'] = data_logger.road_height[:, w]
        data_dict[f'wheel{w+1}_tire_force_N'] = data_logger.tire_force[:, w]
        data_dict[f'wheel{w+1}_wheel_slip'] = data_logger.wheel_slip[:, w]
        data_dict[f'wheel{w+1}_detached'] = data_logger.detachment_state[:, w].astype(int)

    df = pd.DataFrame(data_dict)
    df.to_csv(filename, index=False, float_format='%.6f')
    print(f"✓ Data saved to {filename}")
    return df

# ==============================
# ANIMATION VIDEO FUNCTION
# ==============================
def create_animation_video(data_logger, filename="maglev_simulation_video.mp4"):
    fig, ax = plt.subplots(figsize=(10,5))
    line, = ax.plot([], [], 'bo-')
    ax.set_xlim(0, np.max(data_logger.body_x)+1)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('z [m]')
    ax.set_title('Maglev Simulation')

    def init():
        line.set_data([], [])
        return line,

    def update(frame):
        line.set_data(data_logger.body_x[:frame], data_logger.body_z[:frame])
        return line,

    anim = FuncAnimation(fig, update, frames=range(0, n_steps, 2),
                         init_func=init, blit=True)

    try:
        writer = FFMpegWriter(fps=30, metadata={'artist':'Maglev Sim'}, bitrate=1800)
        anim.save(filename, writer=writer)
        print(f"✓ Video saved as {filename}")
    except Exception as e:
        print(f"✗ Could not save MP4 video: {e}")
        plt.show()
    plt.close(fig)
    return anim

# ==============================
# DASHBOARD PLOT FUNCTION
# ==============================
def create_dashboard_plot(data_logger, filename="maglev_dashboard.jpg"):
    plt.figure(figsize=(12,6))
    plt.plot(data_logger.time, data_logger.body_z, 'b-', label='Body z [m]')
    plt.plot(data_logger.time, data_logger.wheel_z[:, detach_wheel], 'r--', label=f'Wheel {detach_wheel+1} z [m]')
    plt.xlabel('Time [s]')
    plt.ylabel('z [m]')
    plt.title('Maglev Dashboard')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"✓ Dashboard saved as {filename}")

# ==============================
# MAIN EXECUTION
# ==============================
if __name__ == "__main__":
    csv_file = "maglev_comprehensive_data.csv"
    df = export_comprehensive_data(data_logger, csv_file)

    video_file = "maglev_simulation_video.mp4"
    anim = create_animation_video(data_logger, video_file)

    dashboard_file = "maglev_dashboard.jpg"
    create_dashboard_plot(data_logger, dashboard_file)

    metadata = {
        'simulation_name': 'Hybrid Maglev with EM Detachment',
        'timestamp': datetime.now().isoformat(),
        'n_wheels': n_wheels,
        'detach_wheel': detach_wheel+1,
        'detach_time_s': detach_time,
        'detach_duration_s': detach_duration
    }
    with open('simulation_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    print("✓ Metadata saved")
    print("\nSIMULATION COMPLETE!")