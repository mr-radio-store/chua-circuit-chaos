#include <iostream>
#include <cmath>
#include <fstream>
#include <random>
#include <vector>
#include <array>
#include <eigen3/Eigen/Dense>  // For matrix operations

// Under water nativation with Mv˙+C(v)v+D(v)v+g(η)=τ -DOF Rigid Body Dynamics

//=============================================================================
// PHYSICAL CONSTANTS
//=============================================================================
const double RHO_WATER = 1025.0;        // kg/m³ - Seawater density
const double GRAVITY = 9.81;             // m/s²
const double ATMOSPHERIC_PRESSURE = 101325.0; // Pa

//=============================================================================
// VEHICLE PARAMETERS - BlueROV2 Heavy Configuration
//=============================================================================
struct VehicleParams {
    // Mass properties
    double mass = 11.5;                   // kg - dry mass
    double volume = 0.0115;                // m³ - displaced volume
    Eigen::Vector3d center_of_gravity{0.0, 0.0, 0.02};    // COG in body frame
    Eigen::Vector3d center_of_buoyancy{0.0, 0.0, 0.0};    // COB in body frame
    
    // Inertia tensor (kg·m²)
    Eigen::Matrix3d inertia;
    
    // Thruster configuration (8 thrusters for BlueROV2 Heavy)
    struct Thruster {
        Eigen::Vector3d position;          // Position in body frame
        Eigen::Vector3d direction;         // Thrust direction unit vector
        double max_force = 50.0;           // N - maximum thrust
        double time_constant = 0.1;         // s - motor response time
        double current_thrust = 0.0;
    };
    std::vector<Thruster> thrusters;
    
    // Hydrodynamic coefficients
    double added_mass_surge = 5.5;          // kg
    double added_mass_sway = 12.5;           // kg  
    double added_mass_heave = 14.5;          // kg
    double added_mass_roll = 0.3;            // kg·m²
    double added_mass_pitch = 0.8;           // kg·m²
    double added_mass_yaw = 1.2;              // kg·m²
    
    // Drag coefficients (linear and quadratic)
    double linear_drag_surge = 4.5;           // N/(m/s)
    double linear_drag_sway = 9.8;            // N/(m/s)
    double linear_drag_heave = 12.0;          // N/(m/s)
    double quadratic_drag_surge = 250.0;      // N/(m/s)²
    double quadratic_drag_sway = 400.0;       // N/(m/s)²
    double quadratic_drag_heave = 550.0;      // N/(m/s)²
    
    VehicleParams() {
        // Initialize inertia tensor (approximate as solid ellipsoid)
        double a = 0.3, b = 0.2, c = 0.15;    // Semi-axes in meters
        inertia = Eigen::Matrix3d::Zero();
        inertia(0,0) = mass * (b*b + c*c) / 5;  // Ixx
        inertia(1,1) = mass * (a*a + c*c) / 5;  // Iyy
        inertia(2,2) = mass * (a*a + b*b) / 5;  // Izz
        
        // Configure 8 thrusters (vectored configuration)
        thrusters = {
            // Forward port
            {{0.2, -0.15, 0.05}, {0.707, -0.707, 0.0}, 50.0},
            // Forward starboard
            {{0.2, 0.15, 0.05}, {0.707, 0.707, 0.0}, 50.0},
            // Aft port
            {{-0.2, -0.15, 0.05}, {-0.707, -0.707, 0.0}, 50.0},
            // Aft starboard
            {{-0.2, 0.15, 0.05}, {-0.707, 0.707, 0.0}, 50.0},
            // Vertical port forward
            {{0.15, -0.1, 0.1}, {0.0, 0.0, 1.0}, 50.0},
            // Vertical port aft
            {{-0.15, -0.1, 0.1}, {0.0, 0.0, 1.0}, 50.0},
            // Vertical starboard forward
            {{0.15, 0.1, 0.1}, {0.0, 0.0, 1.0}, 50.0},
            // Vertical starboard aft
            {{-0.15, 0.1, 0.1}, {0.0, 0.0, 1.0}, 50.0}
        };
    }
};

//=============================================================================
// ENVIRONMENTAL MODELS
//=============================================================================

// Ocean current model (3D, time-varying)
class OceanCurrentModel {
private:
    struct CurrentComponent {
        double magnitude;
        Eigen::Vector3d direction;
        double frequency;
        double phase;
    };
    std::vector<CurrentComponent> components;
    double time;
    
public:
    OceanCurrentModel() : time(0.0) {
        // Multi-scale current model
        components = {
            {0.3, {1.0, 0.2, 0.0}, 0.01, 0.0},    // Tidal current
            {0.1, {0.3, 1.0, 0.0}, 0.05, 1.2},    // Wind-driven
            {0.05, {0.0, 0.0, 1.0}, 0.1, 2.5},     // Vertical mixing
            {0.2, {0.8, 0.6, 0.1}, 0.001, 3.1}     // Large-scale circulation
        };
    }
    
    Eigen::Vector3d getCurrent(const Eigen::Vector3d& position, double t) {
        time = t;
        Eigen::Vector3d current(0,0,0);
        
        for (const auto& comp : components) {
            // Add depth-dependent attenuation
            double depth_factor = std::exp(-std::abs(position.z()) / 50.0);
            double time_factor = std::sin(comp.frequency * time + comp.phase);
            current += depth_factor * comp.magnitude * time_factor * comp.direction;
        }
        
        return current;
    }
};

// Wave model (JONSWAP spectrum based)
class WaveModel {
private:
    double significant_height;
    double peak_period;
    double mean_direction;
    std::vector<double> frequency_components;
    std::vector<double> amplitudes;
    std::vector<double> phases;
    std::default_random_engine gen;
    
public:
    WaveModel(double hs = 0.5, double tp = 4.0, double dir = 45.0) 
        : significant_height(hs), peak_period(tp), mean_direction(dir) {
        
        // Generate JONSWAP spectrum
        std::uniform_real_distribution<double> phase_dist(0.0, 2*M_PI);
        int num_components = 50;
        
        double omega_p = 2*M_PI / peak_period;
        double alpha = 0.0081;  // Phillips constant
        double gamma = 3.3;      // Peak enhancement factor
        
        for (int i = 1; i <= num_components; ++i) {
            double omega = i * 0.1;  // Frequency range
            double sigma = (omega <= omega_p) ? 0.07 : 0.09;
            
            // JONSWAP spectrum
            double S = alpha * GRAVITY * GRAVITY / (omega*omega*omega*omega*omega) 
                      * std::exp(-1.25 * std::pow(omega_p/omega, 4))
                      * std::pow(gamma, std::exp(-(omega-omega_p)*(omega-omega_p)/(2*sigma*sigma*omega_p*omega_p)));
            
            frequency_components.push_back(omega);
            amplitudes.push_back(std::sqrt(2 * S * 0.1));  // Increment
            phases.push_back(phase_dist(gen));
        }
    }
    
    Eigen::Vector3d getWaveVelocity(const Eigen::Vector3d& position, double time) {
        Eigen::Vector3d velocity(0,0,0);
        
        for (size_t i = 0; i < frequency_components.size(); ++i) {
            double omega = frequency_components[i];
            double amplitude = amplitudes[i];
            double phase = phases[i];
            
            // Wave number from dispersion relation
            double k = omega*omega / GRAVITY;
            
            // Depth attenuation
            double depth_att = 1.0 / std::cosh(k * std::abs(position.z()));
            
            // Orbital velocity components
            double u = amplitude * omega * depth_att 
                      * std::cos(omega * time - k * position.x() + phase);
            double w = amplitude * omega * depth_att 
                      * std::sin(omega * time - k * position.x() + phase);
            
            velocity.x() += u * std::cos(mean_direction * M_PI/180.0);
            velocity.y() += u * std::sin(mean_direction * M_PI/180.0);
            velocity.z() += w;
        }
        
        return velocity;
    }
};

// Turbulence model (Kolmogorov spectrum based)
class TurbulenceModel {
private:
    std::default_random_engine gen;
    std::normal_distribution<double> noise;
    double integral_scale;
    std::array<Eigen::Vector3d, 10> past_turbulence;
    std::array<double, 10> past_times;
    int index;
    
public:
    TurbulenceModel(double intensity = 0.1) 
        : noise(0.0, intensity), integral_scale(10.0), index(0) {}
    
    Eigen::Vector3d getTurbulence(const Eigen::Vector3d& position, double time) {
        // Correlated turbulence using AR(1) process
        Eigen::Vector3d turbulence(0,0,0);
        
        // Spatial correlation
        for (int i = 0; i < 10; ++i) {
            if (past_times[i] > 0) {
                double dt = time - past_times[i];
                double spatial_corr = std::exp(-position.norm() / integral_scale);
                double temporal_corr = std::exp(-dt / 5.0);
                turbulence += spatial_corr * temporal_corr * past_turbulence[i];
            }
        }
        
        // Add new random component
        Eigen::Vector3d new_noise(noise(gen), noise(gen), noise(gen));
        
        // Turbulence anisotropy (stronger horizontal)
        new_noise.z() *= 0.3;
        
        turbulence += new_noise;
        
        // Update history
        past_turbulence[index] = new_noise;
        past_times[index] = time;
        index = (index + 1) % 10;
        
        return turbulence;
    }
};

//=============================================================================
// SENSOR MODELS
//=============================================================================

class SensorSuite {
private:
    std::default_random_engine gen;
    
public:
    struct DVLMeasurement {
        Eigen::Vector3d velocity;
        double altitude;
        bool valid;
        double timestamp;
    };
    
    struct IMUMeasurement {
        Eigen::Vector3d acceleration;
        Eigen::Vector3d angular_velocity;
        Eigen::Vector3d magnetic_field;
        double timestamp;
    };
    
    struct DepthMeasurement {
        double depth;
        double pressure;
        double temperature;
        double timestamp;
    };
    
    DVLMeasurement simulateDVL(const Eigen::Vector3d& velocity, 
                               const Eigen::Vector3d& position,
                               double time) {
        DVLMeasurement meas;
        
        // Add measurement noise
        std::normal_distribution<double> vel_noise(0.0, 0.01);  // 1 cm/s noise
        std::normal_distribution<double> alt_noise(0.0, 0.05);  // 5 cm noise
        
        meas.velocity = velocity + Eigen::Vector3d(vel_noise(gen), vel_noise(gen), vel_noise(gen));
        meas.altitude = std::abs(position.z()) + alt_noise(gen);
        
        // Beam loss in certain conditions
        meas.valid = (std::abs(position.z()) < 100.0) && (std::abs(velocity.norm()) < 5.0);
        meas.timestamp = time;
        
        return meas;
    }
    
    IMUMeasurement simulateIMU(const Eigen::Vector3d& acceleration,
                               const Eigen::Vector3d& angular_velocity,
                               double time) {
        IMUMeasurement meas;
        
        // IMU noise models (from ADIS16488 datasheet)
        std::normal_distribution<double> accel_noise(0.0, 0.001);  // 1 mg
        std::normal_distribution<double> gyro_noise(0.0, 0.0001);  // 0.01 deg/s
        std::normal_distribution<double> mag_noise(0.0, 0.0005);   // 5 mGauss
        
        // Add bias instability (random walk)
        static Eigen::Vector3d accel_bias(0,0,0);
        static Eigen::Vector3d gyro_bias(0,0,0);
        
        std::normal_distribution<double> bias_walk(0.0, 0.00001);
        accel_bias += Eigen::Vector3d(bias_walk(gen), bias_walk(gen), bias_walk(gen));
        gyro_bias += Eigen::Vector3d(bias_walk(gen), bias_walk(gen), bias_walk(gen));
        
        meas.acceleration = acceleration + accel_bias + 
                           Eigen::Vector3d(accel_noise(gen), accel_noise(gen), accel_noise(gen));
        meas.angular_velocity = angular_velocity + gyro_bias +
                               Eigen::Vector3d(gyro_noise(gen), gyro_noise(gen), gyro_noise(gen));
        
        // Simple magnetic field model (inclination/dip)
        double mag_strength = 0.5;  // Gauss
        double inclination = 60.0 * M_PI/180.0;  // 60 degrees dip
        meas.magnetic_field = Eigen::Vector3d(mag_strength * cos(inclination), 0, mag_strength * sin(inclination));
        
        meas.timestamp = time;
        
        return meas;
    }
    
    DepthMeasurement simulateDepth(double depth, double time) {
        DepthMeasurement meas;
        
        std::normal_distribution<double> depth_noise(0.0, 0.05);  // 5 cm noise
        std::normal_distribution<double> temp_noise(0.0, 0.1);    // 0.1°C noise
        
        meas.depth = depth + depth_noise(gen);
        meas.pressure = ATMOSPHERIC_PRESSURE + RHO_WATER * GRAVITY * meas.depth;
        meas.temperature = 15.0 - 0.1 * meas.depth + temp_noise(gen);  // Thermocline
        meas.timestamp = time;
        
        return meas;
    }
};

//=============================================================================
// CONTROL SYSTEM
//=============================================================================

class AdaptiveController {
private:
    // PID gains with anti-windup
    struct PIDController {
        double Kp, Ki, Kd;
        double integral = 0.0;
        double prev_error = 0.0;
        double integral_limit = 10.0;
        double output_limit = 50.0;
        double alpha = 0.1;  // Low-pass filter coefficient
        
        double update(double error, double dt) {
            // Filtered derivative
            double derivative = (error - prev_error) / dt;
            derivative = alpha * derivative + (1-alpha) * prev_error;  // Low-pass filter
            
            // Integral with anti-windup
            integral += error * dt;
            integral = std::clamp(integral, -integral_limit, integral_limit);
            
            // PID output
            double output = Kp * error + Ki * integral + Kd * derivative;
            
            // Clamp output
            output = std::clamp(output, -output_limit, output_limit);
            
            prev_error = error;
            return output;
        }
        
        void reset() {
            integral = 0.0;
            prev_error = 0.0;
        }
    };
    
    std::array<PIDController, 6> controllers;  // [surge, sway, heave, roll, pitch, yaw]
    Eigen::VectorXd target_pose;  // [x, y, z, roll, pitch, yaw]
    double last_update_time;
    
public:
    AdaptiveController() : target_pose(6), last_update_time(0.0) {
        // Initialize PID gains
        controllers[0] = {50.0, 5.0, 10.0};  // Surge
        controllers[1] = {50.0, 5.0, 10.0};  // Sway
        controllers[2] = {80.0, 8.0, 15.0};  // Heave
        controllers[3] = {20.0, 2.0, 5.0};   // Roll
        controllers[4] = {20.0, 2.0, 5.0};   // Pitch
        controllers[5] = {30.0, 3.0, 8.0};   // Yaw
    }
    
    Eigen::VectorXd computeControl(const Eigen::VectorXd& current_pose,
                                   const Eigen::VectorXd& current_velocity,
                                   double time) {
        double dt = time - last_update_time;
        if (dt <= 0) dt = 0.01;
        
        // Compute errors
        Eigen::VectorXd errors = target_pose - current_pose;
        
        // Normalize angular errors to [-pi, pi]
        for (int i = 3; i < 6; ++i) {
            errors(i) = std::atan2(std::sin(errors(i)), std::cos(errors(i)));
        }
        
        // Compute control forces/torques
        Eigen::VectorXd control(6);
        for (int i = 0; i < 6; ++i) {
            control(i) = controllers[i].update(errors(i), dt);
        }
        
        // Add feedforward based on velocity
        control.head(3) += 20.0 * current_velocity.head(3);  // Damping compensation
        
        last_update_time = time;
        return control;
    }
    
    void setTarget(const Eigen::VectorXd& target) {
        target_pose = target;
        for (auto& controller : controllers) {
            controller.reset();
        }
    }
};

//=============================================================================
// MAIN SIMULATION
//=============================================================================

int main() {
    // Initialize output files
    std::ofstream truth_file("truth_trajectory.csv");
    std::ofstream estimated_file("estimated_trajectory.csv");
    std::ofstream sensor_file("sensor_data.csv");
    
    truth_file << "time,x,y,z,roll,pitch,yaw,u,v,w,p,q,r\n";
    estimated_file << "time,x,y,z,roll,pitch,yaw\n";
    sensor_file << "time,depth,temperature,dvl_altitude\n";
    
    // Vehicle and environment models
    VehicleParams vehicle;
    OceanCurrentModel ocean_current;
    WaveModel waves(0.5, 4.0, 45.0);
    TurbulenceModel turbulence(0.05);
    SensorSuite sensors;
    AdaptiveController controller;
    
    // Random number generation
    std::random_device rd;
    std::default_random_engine gen(rd());
    
    // State variables (6-DOF)
    Eigen::VectorXd pose(6);      // [x, y, z, roll, pitch, yaw]
    Eigen::VectorXd velocity(6);  // [u, v, w, p, q, r] in body frame
    Eigen::VectorXd acceleration(6);
    
    // Initial conditions
    pose << 0.0, 0.0, -5.0, 0.0, 0.0, 0.0;
    velocity.setZero();
    acceleration.setZero();
    
    // Target waypoints
    std::vector<Eigen::VectorXd> waypoints = {
        (Eigen::VectorXd(6) << 10.0, 0.0, -10.0, 0.0, 0.0, 0.0).finished(),
        (Eigen::VectorXd(6) << 20.0, 10.0, -15.0, 0.0, 0.0, 1.57).finished(),
        (Eigen::VectorXd(6) << 30.0, 20.0, -20.0, 0.0, 0.0, 3.14).finished(),
        (Eigen::VectorXd(6) << 40.0, 30.0, -25.0, 0.0, 0.0, 4.71).finished()
    };
    
    size_t current_waypoint = 0;
    controller.setTarget(waypoints[current_waypoint]);
    
    // Simulation parameters
    double sim_time = 0.0;
    double sim_duration = 300.0;  // 5 minutes
    double dt = 0.01;  // 100 Hz control loop
    
    // Mass matrix (M = rigid body mass + added mass)
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(6, 6);
    M(0,0) = vehicle.mass + vehicle.added_mass_surge;
    M(1,1) = vehicle.mass + vehicle.added_mass_sway;
    M(2,2) = vehicle.mass + vehicle.added_mass_heave;
    M(3,3) = vehicle.inertia(0,0) + vehicle.added_mass_roll;
    M(4,4) = vehicle.inertia(1,1) + vehicle.added_mass_pitch;
    M(5,5) = vehicle.inertia(2,2) + vehicle.added_mass_yaw;
    
    // Coriolis and centripetal matrix placeholder
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(6, 6);
    
    // Damping matrix (linear + quadratic)
    Eigen::MatrixXd D_linear = Eigen::MatrixXd::Zero(6, 6);
    D_linear(0,0) = vehicle.linear_drag_surge;
    D_linear(1,1) = vehicle.linear_drag_sway;
    D_linear(2,2) = vehicle.linear_drag_heave;
    
    Eigen::MatrixXd D_quadratic = Eigen::MatrixXd::Zero(6, 6);
    D_quadratic(0,0) = vehicle.quadratic_drag_surge;
    D_quadratic(1,1) = vehicle.quadratic_drag_sway;
    D_quadratic(2,2) = vehicle.quadratic_drag_heave;
    
    // Main simulation loop
    std::cout << "Starting 6-DOF underwater vehicle simulation...\n";
    
    for (int step = 0; sim_time < sim_duration; ++step) {
        
        //---------------------------------------------------------------------
        // ENVIRONMENTAL FORCES
        //---------------------------------------------------------------------
        
        // Get ocean current at vehicle position
        Eigen::Vector3d position(pose(0), pose(1), pose(2));
        Eigen::Vector3d current_velocity = ocean_current.getCurrent(position, sim_time);
        
        // Get wave-induced velocity
        Eigen::Vector3d wave_velocity = waves.getWaveVelocity(position, sim_time);
        
        // Get turbulence
        Eigen::Vector3d turbulent_velocity = turbulence.getTurbulence(position, sim_time);
        
        // Combine environmental velocities
        Eigen::Vector3d env_velocity = current_velocity + wave_velocity + turbulent_velocity;
        
        // Relative velocity (vehicle through water)
        Eigen::Vector3d relative_velocity = velocity.head(3) - env_velocity;
        
        //---------------------------------------------------------------------
        // RESTORING FORCES (Buoyancy and Gravity)
        //---------------------------------------------------------------------
        
        double buoyancy_force = RHO_WATER * GRAVITY * vehicle.volume;
        double weight = vehicle.mass * GRAVITY;
        double net_buoyancy = buoyancy_force - weight;
        
        // Rotation matrix from body to inertial
        double roll = pose(3), pitch = pose(4), yaw = pose(5);
        Eigen::Matrix3d R;
        R = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())
          * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY())
          * Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
        
        // Restoring forces in body frame
        Eigen::VectorXd g(6);
        g.head(3) = R.transpose() * Eigen::Vector3d(0, 0, -net_buoyancy);
        
        // Restoring moments (due to COG/COB offset)
        Eigen::Vector3d cog = vehicle.center_of_gravity;
        Eigen::Vector3d cob = vehicle.center_of_buoyancy;
        Eigen::Vector3d r_cog_cob = cog - cob;
        
        Eigen::Vector3d buoyancy_vector = R.transpose() * Eigen::Vector3d(0, 0, buoyancy_force);
        Eigen::Vector3d weight_vector = R.transpose() * Eigen::Vector3d(0, 0, -weight);
        
        g.tail(3) = r_cog_cob.cross(buoyancy_vector);  // Moments from COB offset
        
        //---------------------------------------------------------------------
        // CONTROL FORCES
        //---------------------------------------------------------------------
        
        // Get control commands from adaptive controller
        Eigen::VectorXd control_effort = controller.computeControl(pose, velocity, sim_time);
        
        // Distribute to thrusters (simplified pseudo-inverse)
        Eigen::VectorXd thruster_forces(vehicle.thrusters.size());
        
        // Build thrust configuration matrix
        Eigen::MatrixXd T(6, vehicle.thrusters.size());
        for (size_t i = 0; i < vehicle.thrusters.size(); ++i) {
            const auto& thruster = vehicle.thrusters[i];
            T.block<3,1>(0,i) = thruster.direction;
            T.block<3,1>(3,i) = thruster.position.cross(thruster.direction);
        }
        
        // Solve for thruster forces (minimum norm solution)
        thruster_forces = T.transpose() * (T * T.transpose()).inverse() * control_effort;
        
        // Apply thruster dynamics and limits
        for (size_t i = 0; i < vehicle.thrusters.size(); ++i) {
            // First-order lag
            double target_force = thruster_forces(i);
            double& current_force = vehicle.thrusters[i].current_thrust;
            
            double error = target_force - current_force;
            current_force += error * dt / vehicle.thrusters[i].time_constant;
            
            // Saturate
            current_force = std::clamp(current_force, 
                                      -vehicle.thrusters[i].max_force, 
                                       vehicle.thrusters[i].max_force);
            
            thruster_forces(i) = current_force;
        }
        
        // Total control forces
        Eigen::VectorXd tau = T * thruster_forces;
        
        //---------------------------------------------------------------------
        // DAMPING FORCES
        //---------------------------------------------------------------------
        
        Eigen::VectorXd damping(6);
        damping.head(3) = -D_linear.topLeftCorner(3,3) * velocity.head(3)
                          - D_quadratic.topLeftCorner(3,3) * velocity.head(3).cwiseAbs().cwiseProduct(velocity.head(3));
        
        // Simplified rotational damping
        damping.tail(3) = -0.1 * velocity.tail(3) - 0.5 * velocity.tail(3).cwiseAbs().cwiseProduct(velocity.tail(3));
        
        //---------------------------------------------------------------------
        // EQUATIONS OF MOTION
        //---------------------------------------------------------------------
        
        // Solve for acceleration: M * a = tau + g + damping - C * v
        // (Coriolis term C*v is simplified here)
        Eigen::VectorXd net_forces = tau + g + damping;
        
        // Account for Coriolis (simplified - ignoring for now)
        
        // Compute acceleration
        acceleration = M.inverse() * net_forces;
        
        // Integrate acceleration to get velocity
        velocity += acceleration * dt;
        
        // Transform body velocity to inertial velocity
        Eigen::Vector3d inertial_velocity = R * velocity.head(3);
        
        // Update position
        pose(0) += inertial_velocity.x() * dt;
        pose(1) += inertial_velocity.y() * dt;
        pose(2) += inertial_velocity.z() * dt;
        
        // Update orientation (using quaternions would be better)
        pose(3) += velocity(3) * dt;  // roll
        pose(4) += velocity(4) * dt;  // pitch
        pose(5) += velocity(5) * dt;  // yaw
        
        // Normalize angles
        for (int i = 3; i < 6; ++i) {
            pose(i) = std::atan2(std::sin(pose(i)), std::cos(pose(i)));
        }
        
        //---------------------------------------------------------------------
        // SENSOR SIMULATION
        //---------------------------------------------------------------------
        
        // Simulate sensors
        auto dvl_meas = sensors.simulateDVL(velocity.head(3), position, sim_time);
        auto imu_meas = sensors.simulateIMU(acceleration.head(3), velocity.tail(3), sim_time);
        auto depth_meas = sensors.simulateDepth(pose(2), sim_time);
        
        // Simple state estimation (would use Kalman filter in reality)
        Eigen::VectorXd estimated_pose = pose;  // Perfect knowledge for now
        
        //---------------------------------------------------------------------
        // WAYPOINT MANAGEMENT
        //---------------------------------------------------------------------
        
        // Check if reached current waypoint
        Eigen::VectorXd error_to_target = waypoints[current_waypoint] - pose;
        for (int i = 3; i < 6; ++i) {
            error_to_target(i) = std::atan2(std::sin(error_to_target(i)), 
                                           std::cos(error_to_target(i)));
        }
        
        if (error_to_target.head(3).norm() < 1.0 && 
            std::abs(error_to_target(5)) < 0.1) {  // 1m and 5 deg tolerance
            current_waypoint = (current_waypoint + 1) % waypoints.size();
            controller.setTarget(waypoints[current_waypoint]);
            std::cout << "Reached waypoint " << current_waypoint 
                     << " at time " << sim_time << "s\n";
        }
        
        //---------------------------------------------------------------------
        // LOGGING
        //---------------------------------------------------------------------
        
        // Log truth data
        truth_file << sim_time;
        for (int i = 0; i < 6; ++i) truth_file << "," << pose(i);
        for (int i = 0; i < 6; ++i) truth_file << "," << velocity(i);
        truth_file << "\n";
        
        // Log estimated data
        estimated_file << sim_time;
        for (int i = 0; i < 6; ++i) estimated_file << "," << estimated_pose(i);
        estimated_file << "\n";
        
        // Log sensor data
        sensor_file << sim_time << "," 
                   << depth_meas.depth << ","
                   << depth_meas.temperature << ","
                   << dvl_meas.altitude << "\n";
        
        // Progress update
        if (step % 1000 == 0) {
            std::cout << "Time: " << sim_time << "s, Position: (" 
                     << pose(0) << ", " << pose(1) << ", " << pose(2) << ")m\n";
        }
        
        sim_time += dt;
    }
    
    truth_file.close();
    estimated_file.close();
    sensor_file.close();
    
    std::cout << "\nSimulation complete!\n";
    std::cout << "Output files generated:\n";
    std::cout << "  - truth_trajectory.csv (ground truth)\n";
    std::cout << "  - estimated_trajectory.csv (estimated state)\n";
    std::cout << "  - sensor_data.csv (sensor measurements)\n";
    
    return 0;
}