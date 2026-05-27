import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.axes_grid1 import make_axes_locatable

# =====================================
# Climate Changed impact on Cambodia region's temperature by GCM
# 1. Model Configuration
# =====================================

nx, ny = 20, 20
nz = 5

start_year = 2026
end_year = 2100
years = end_year - start_year + 1  # 75 years

months_per_year = 12
dt = 0.1

# Physical parameters
diffusion = 0.08
lambda_feedback = 0.5
season_amp = 2.0
wind_strength = 0.15
moisture_cooling = 0.12
noise_amplitude = 0.03

ocean_coupling = 0.04
vertical_coupling = 0.08

# CO2 parameters
CO2_ref = 280
CO2_initial = 420
CO2_growth_rate_year = 2.0          # ppm per year
climate_sensitivity = 3.0

# =====================================
# 2. Initialization
# =====================================

T = np.ones((nz, nx, ny)) * 28.0

# Storage for results
surface_history = []        # Will store all monthly 2D fields
annual_avg_history = []     # Will store annual averages
monthly_avg_history = []     # Will store monthly averages for analysis

wind_x_base = np.random.uniform(-0.5, 0.5, (nx, ny))
wind_y_base = np.random.uniform(-0.5, 0.5, (nx, ny))
moisture_map = np.random.uniform(0.3, 1.0, (nx, ny))
co2_map = np.random.uniform(0.9, 1.1, (nx, ny))

solar_base = 1.0

# =====================================
# 3. Numerical Operators
# =====================================

def laplacian(Z):
    return (
        np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
        np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) -
        4 * Z
    )

def gradient_x(Z):
    return (np.roll(Z, -1, axis=1) - np.roll(Z, 1, axis=1)) / 2

def gradient_y(Z):
    return (np.roll(Z, -1, axis=0) - np.roll(Z, 1, axis=0)) / 2

# =====================================
# 4. Time Integration
# =====================================

print("Running simulation...")
total_months = years * months_per_year

for year_index in range(years):

    current_year = start_year + year_index

    solar_factor = solar_base + 0.05*np.sin(2*np.pi*year_index/11)

    wind_x = wind_x_base * (1 + 0.1*np.sin(2*np.pi*year_index/5))
    wind_y = wind_y_base * (1 + 0.1*np.cos(2*np.pi*year_index/5))
    
    year_monthly_temps = []

    for month in range(months_per_year):

        total_year_fraction = year_index + month/months_per_year

        # --- CO2 forcing ---
        CO2_current = CO2_initial + CO2_growth_rate_year * total_year_fraction
        F_co2 = climate_sensitivity * np.log2(CO2_current / CO2_ref)
        F_co2_map = F_co2 * co2_map

        # --- Seasonal forcing ---
        seasonal = season_amp * np.sin(2*np.pi*month/months_per_year) * solar_factor

        # --- Surface layer dynamics ---
        diffusion_term = diffusion * laplacian(T[0])
        advect_x = wind_x * gradient_x(T[0])
        advect_y = wind_y * gradient_y(T[0])
        wind_term = -wind_strength * (advect_x + advect_y)

        water_cooling = -moisture_cooling * moisture_map * (T[0] - 28.0)
        feedback_cooling = -lambda_feedback * (T[0] - 28.0)

        vertical_term = vertical_coupling * (T[1] - T[0])
        ocean_term = -ocean_coupling * (T[0] - T[3])

        noise = noise_amplitude * np.random.randn(nx, ny)

        dT0 = (F_co2_map + seasonal + diffusion_term + wind_term +
               water_cooling + feedback_cooling +
               vertical_term + ocean_term + noise)

        T[0] += dT0 * dt

        # --- Upper atmosphere layers ---
        for l in range(1, 3):
            T[l] += vertical_coupling * (T[l-1] - T[l]) * dt

        # --- Ocean layers ---
        T[3] += ocean_coupling * (T[0] - T[3]) * dt
        T[4] += ocean_coupling * (T[3] - T[4]) * dt

        # Store results
        surface_history.append(T[0].copy())
        year_monthly_temps.append(np.mean(T[0]))
        monthly_avg_history.append(np.mean(T[0]))

    # Store annual average
    annual_avg_history.append(np.mean(year_monthly_temps))
    
    if year_index % 10 == 0:
        print(f"Year {current_year}: Global avg temp = {annual_avg_history[-1]:.2f}°C")

# =====================================
# 5. Create Simulation Figures
# =====================================

print("\nCreating figures...")

# Figure 1: Temperature Evolution Maps (Decadal Snapshots)
fig1, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

snapshots = [0, 120, 240, 360, 480, 600, 720, 840]  # Every 10 years
snapshot_years = [2026, 2036, 2046, 2056, 2066, 2076, 2086, 2096]

for i, (frame, year) in enumerate(zip(snapshots, snapshot_years)):
    im = axes[i].imshow(surface_history[frame], origin='lower', 
                        cmap='RdYlBu_r', vmin=24, vmax=34)
    axes[i].set_title(f'{year}')
    axes[i].set_xlabel('Longitude grid')
    axes[i].set_ylabel('Latitude grid')
    
    # Add colorbar for each subplot
    divider = make_axes_locatable(axes[i])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    plt.colorbar(im, cax=cax, label='°C')

plt.suptitle('Cambodia Surface Temperature Evolution (Decadal Snapshots)', fontsize=14)
plt.tight_layout()
plt.savefig('temperature_evolution_decadal.png', dpi=150, bbox_inches='tight')
plt.show()

# Figure 2: Time Series Analysis
fig2, axes = plt.subplots(3, 1, figsize=(12, 10))

# Plot 1: Annual average temperature trend
years_range = list(range(start_year, end_year+1))
axes[0].plot(years_range, annual_avg_history, 'b-', linewidth=2, label='Annual Avg')
axes[0].fill_between(years_range, 
                     np.array(annual_avg_history) - 0.5, 
                     np.array(annual_avg_history) + 0.5, 
                     alpha=0.2, color='blue', label='±0.5°C range')
axes[0].set_xlabel('Year')
axes[0].set_ylabel('Temperature (°C)')
axes[0].set_title('Annual Average Surface Temperature Trend')
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# Add trend line
z = np.polyfit(years_range, annual_avg_history, 1)
p = np.poly1d(z)
axes[0].plot(years_range, p(years_range), "r--", alpha=0.8, 
            label=f'Trend: {z[0]:.2f}°C/decade')
axes[0].legend()

# Plot 2: Monthly temperatures with seasonal cycle
months_range = np.arange(len(monthly_avg_history)) / 12 + 2026
axes[1].plot(months_range, monthly_avg_history, 'g-', linewidth=0.5, alpha=0.7)
axes[1].set_xlabel('Year')
axes[1].set_ylabel('Temperature (°C)')
axes[1].set_title('Monthly Average Temperatures (Showing Seasonal Cycle)')
axes[1].grid(True, alpha=0.3)

# Plot 3: CO2 concentration over time
co2_values = [CO2_initial + CO2_growth_rate_year * (y - start_year) for y in years_range]
axes[2].plot(years_range, co2_values, 'r-', linewidth=2)
axes[2].set_xlabel('Year')
axes[2].set_ylabel('CO2 Concentration (ppm)')
axes[2].set_title('Atmospheric CO2 Concentration')
axes[2].grid(True, alpha=0.3)
axes[2].axhline(y=CO2_ref, color='k', linestyle='--', alpha=0.5, label='Pre-industrial (280 ppm)')
axes[2].legend()

plt.tight_layout()
plt.savefig('temperature_timeseries.png', dpi=150, bbox_inches='tight')
plt.show()

# Figure 3: Spatial Distribution Statistics
fig3, axes = plt.subplots(1, 3, figsize=(15, 5))

# Initial temperature distribution
im1 = axes[0].imshow(surface_history[0], origin='lower', cmap='RdYlBu_r', vmin=24, vmax=34)
axes[0].set_title(f'Initial Temperature Distribution ({start_year})')
plt.colorbar(im1, ax=axes[0], label='°C')

# Final temperature distribution
im2 = axes[1].imshow(surface_history[-1], origin='lower', cmap='RdYlBu_r', vmin=24, vmax=34)
axes[1].set_title(f'Final Temperature Distribution ({end_year})')
plt.colorbar(im2, ax=axes[1], label='°C')

# Temperature change
temp_change = np.array(surface_history[-1]) - np.array(surface_history[0])
im3 = axes[2].imshow(temp_change, origin='lower', cmap='RdBu', vmin=-2, vmax=6)
axes[2].set_title(f'Temperature Change ({end_year}-{start_year})')
plt.colorbar(im3, ax=axes[2], label='°C change')

plt.tight_layout()
plt.savefig('temperature_change_map.png', dpi=150, bbox_inches='tight')
plt.show()

# =====================================
# 6. Create Animation (First Year Only)
# =====================================

print("Creating animation...")

# Create animation for the first year (first 12 frames)
fig_anim, ax_anim = plt.subplots(figsize=(8, 6))
im_anim = ax_anim.imshow(surface_history[0], origin='lower', 
                         cmap='RdYlBu_r', vmin=24, vmax=34)
plt.colorbar(im_anim, ax=ax_anim, label="Temperature (°C)")

def update(frame):
    im_anim.set_array(surface_history[frame])
    month_num = frame % 12 + 1
    year = start_year + frame // 12
    ax_anim.set_title(f'Cambodia Surface Temperature\n{year}-{month_num:02d}')
    return [im_anim]

# Animate first year only
ani = FuncAnimation(fig_anim, update, frames=range(12), interval=500, blit=True)
writer = FFMpegWriter(fps=2, metadata=dict(artist='Climate Model'))
ani.save("cambodia_first_year_animation.mp4", writer=writer)
plt.close()

# =====================================
# 7. Print Results Summary
# =====================================

print("\n" + "="*50)
print("SIMULATION RESULTS SUMMARY")
print("="*50)
print(f"Initial temperature (2026): {annual_avg_history[0]:.2f}°C")
print(f"Final temperature (2100): {annual_avg_history[-1]:.2f}°C")
print(f"Total warming: {annual_avg_history[-1] - annual_avg_history[0]:.2f}°C")
print(f"Warming rate: {(annual_avg_history[-1] - annual_avg_history[0])/(end_year-start_year):.3f}°C/year")
print(f"Maximum temperature reached: {np.max(monthly_avg_history):.2f}°C")
print(f"Minimum temperature reached: {np.min(monthly_avg_history):.2f}°C")
print(f"Final CO2 concentration: {CO2_initial + CO2_growth_rate_year*years:.0f} ppm")
print("="*50)

# Display warming statistics by decade
print("\nDecadal Average Temperatures:")
for i, year in enumerate(range(start_year, end_year+1, 10)):
    if i < len(annual_avg_history):
        print(f"{year}s: {annual_avg_history[i*10]:.2f}°C")