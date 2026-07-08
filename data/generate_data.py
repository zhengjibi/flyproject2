"""
GP-based trajectory generation + simplified quadrotor dynamics + domain randomization.

Matches the paper's data synthesis pipeline (Section IV-E):
1. GP-sampled smooth reference trajectories (periodic + RBF kernels)
2. Inverse dynamics to compute motor thrusts from desired motion
3. Forward simulation with Euler integration
4. Domain randomization over mass, inertia, drag, motor params
"""

import numpy as np
from scipy.linalg import cholesky, expm
from scipy.spatial.transform import Rotation as R


# ============================
# GP Trajectory Sampling
# ============================

def rbf_kernel(t1, t2, length_scale=2.0, variance=1.0):
    """Radial Basis Function (squared exponential) kernel."""
    dist_sq = (t1 - t2) ** 2
    return variance * np.exp(-0.5 * dist_sq / (length_scale ** 2))


def periodic_kernel(t1, t2, period=5.0, length_scale=1.0, variance=1.0):
    """Periodic kernel for smooth repeating patterns."""
    dist = np.abs(t1 - t2)
    sin_term = np.sin(np.pi * dist / period) ** 2
    return variance * np.exp(-2.0 * sin_term / (length_scale ** 2))


def sample_gp_trajectory(t, kernel_func, num_samples=1, jitter=1e-6):
    """Sample smooth trajectories from a GP prior."""
    n = len(t)
    K = kernel_func(t[:, None], t[None, :])
    K += jitter * np.eye(n)
    L = cholesky(K, lower=True)
    samples = L @ np.random.randn(n, num_samples)
    return samples


def generate_reference_trajectory(duration=10.0, dt=0.05, seed=None):
    """
    Generate a smooth 3D reference trajectory via GP sampling.
    Uses mixture of RBF kernels at different scales + periodic kernel.
    Returns position (N,3) and yaw (N,).
    """
    if seed is not None:
        np.random.seed(seed)

    n_steps = int(duration / dt)
    t = np.linspace(0, duration, n_steps)

    # Multi-scale kernel: fast + slow variations
    def combined_kernel(t1, t2):
        return (
            rbf_kernel(t1, t2, length_scale=5.0, variance=16.0)   # slow global motion
            + rbf_kernel(t1, t2, length_scale=1.5, variance=4.0)  # medium-scale
            + rbf_kernel(t1, t2, length_scale=0.5, variance=0.25) # fast local variations
            + periodic_kernel(t1, t2, period=np.random.uniform(2, 8),
                              length_scale=np.random.uniform(0.5, 2.0),
                              variance=np.random.uniform(1, 9))     # periodic patterns
        )

    # Sample x, y independently; z is clipped to positive
    x = sample_gp_trajectory(t, combined_kernel, num_samples=1).flatten()
    y = sample_gp_trajectory(t, combined_kernel, num_samples=1).flatten()
    z_raw = sample_gp_trajectory(t, combined_kernel, num_samples=1).flatten()
    z = np.abs(z_raw) * 0.5 + 2.0   # keep z positive, around 2-5m

    # Scale to reasonable ranges
    x *= np.random.uniform(0.5, 2.0)
    y *= np.random.uniform(0.5, 2.0)

    # Yaw: smooth variation
    yaw = sample_gp_trajectory(
        t,
        lambda t1, t2: rbf_kernel(t1, t2, length_scale=3.0, variance=4.0),
        num_samples=1
    ).flatten()
    yaw *= 0.5  # moderate yaw variation

    pos = np.stack([x, y, z], axis=1)  # (N, 3)
    return pos, yaw, t


def compute_derivatives(traj, dt):
    """Compute velocity and acceleration via central differences."""
    vel = np.gradient(traj, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    return vel, acc


# ============================
# Quadrotor Inverse Dynamics
# ============================

def compute_motor_forces_from_desired(total_thrust, torque, l, k_m):
    """
    Convert desired total thrust and body torque to 4 individual motor forces.
    X-configuration mixing matrix inverse.

    Mixing matrix (X-config):
      T   = f1 + f2 + f3 + f4
      τ_x = l/√2 * (f1 - f2 - f3 + f4)
      τ_y = l/√2 * (f1 + f2 - f3 - f4)
      τ_z = k_m * (f1 - f2 + f3 - f4)
    """
    # Inverse mixing matrix
    inv_mix = np.array([
        [0.25,  np.sqrt(2) / (4 * l),  np.sqrt(2) / (4 * l),  0.25 / k_m],
        [0.25, -np.sqrt(2) / (4 * l),  np.sqrt(2) / (4 * l), -0.25 / k_m],
        [0.25, -np.sqrt(2) / (4 * l), -np.sqrt(2) / (4 * l),  0.25 / k_m],
        [0.25,  np.sqrt(2) / (4 * l), -np.sqrt(2) / (4 * l), -0.25 / k_m],
    ])

    desired = np.array([total_thrust, torque[0], torque[1], torque[2]])
    motor_forces = inv_mix @ desired
    return np.clip(motor_forces, 0.0, None)  # forces must be non-negative


def quadrotor_inverse_dynamics(pos_des, vel_des, acc_des, yaw_des, params):
    """
    Compute motor forces using inverse dynamics from a desired trajectory.

    Args:
        pos_des, vel_des, acc_des: desired position/velocity/acceleration (N,3)
        yaw_des: desired yaw angle (N,)
        params: dict with 'mass', 'J', 'l', 'k_m', 'g'

    Returns:
        motor_forces: (N, 4) individual motor thrusts
        attitude_euler: (N, 3) roll, pitch, yaw
        body_rates: (N, 3) angular velocity in body frame
    """
    m, J, l, k_m, g = params['mass'], params['J'], params['l'], params['k_m'], params['g']
    N = len(pos_des)

    motor_forces = np.zeros((N, 4))
    attitude_euler = np.zeros((N, 3))
    body_rates = np.zeros((N, 3))

    for i in range(N):
        # Desired total force in world frame: F = m*(a + g*e3)
        gravity_vec = np.array([0.0, 0.0, g])
        F_des = m * (acc_des[i] + gravity_vec)

        # Thrust direction = body z-axis
        F_norm = np.linalg.norm(F_des)
        if F_norm < 1e-6:
            z_B = np.array([0.0, 0.0, 1.0])
            thrust = 0.0
        else:
            z_B = F_des / F_norm
            thrust = F_norm

        # Body x-axis from yaw: project world x onto plane perpendicular to z_B
        x_C = np.array([np.cos(yaw_des[i]), np.sin(yaw_des[i]), 0.0])
        y_B = np.cross(z_B, x_C)
        y_norm = np.linalg.norm(y_B)
        if y_norm < 1e-6:
            y_B = np.array([0.0, 1.0, 0.0])
        else:
            y_B /= y_norm
        x_B = np.cross(y_B, z_B)

        R_mat = np.column_stack([x_B, y_B, z_B])
        r = R.from_matrix(R_mat)
        attitude_euler[i] = r.as_euler('xyz', degrees=False)

        # Approximate body rates from rotation matrix derivative
        if i > 0:
            R_prev = R.from_euler('xyz', attitude_euler[i - 1]).as_matrix()
            R_dot = (R_mat - R_prev) / (1.0 / 20.0)  # dt = 0.05s
            omega_skew = R_mat.T @ R_dot
            body_rates[i] = np.array([
                omega_skew[2, 1],
                omega_skew[0, 2],
                omega_skew[1, 0]
            ])

        # Compute desired torque for angular acceleration
        if i > 0 and i < N - 1:
            ang_acc = np.gradient(body_rates, 1.0 / 20.0, axis=0)[i]
        else:
            ang_acc = np.zeros(3)
        omega = body_rates[i]
        tau = J @ ang_acc + np.cross(omega, J @ omega)

        # Clamp thrust and torque to prevent numerical blowup
        thrust = np.clip(thrust, 0.0, m * g * 5.0)
        tau = np.clip(tau, -3.0, 3.0)
        motor_forces[i] = compute_motor_forces_from_desired(thrust, tau, l, k_m)

    # Clamp all motor forces
    hover_per_motor = params['mass'] * params['g'] / 4.0
    motor_forces = np.clip(motor_forces, 0.0, hover_per_motor * 4.0)

    return motor_forces, attitude_euler, body_rates


# ============================
# Forward Simulation (with noise & domain randomization)
# ============================

def simulate_quadrotor(motor_forces, params, dt=0.05):
    """
    Forward-simulate quadrotor dynamics given motor forces.
    Uses simple Euler integration with robust numeric handling.
    """
    m, J, l, k_m, g = params['mass'], params['J'], params['l'], params['k_m'], params['g']
    N = motor_forces.shape[0]
    J_inv = np.linalg.inv(J)

    # State: [px, py, pz, vx, vy, vz, roll, pitch, yaw]
    state = np.zeros((N, 9))

    # Initial condition
    pos = np.array([0.0, 0.0, 2.0])
    vel = np.array([0.0, 0.0, 0.0])
    euler = np.array([0.0, 0.0, 0.0])
    omega = np.array([0.0, 0.0, 0.0])

    # Hover thrust per motor for clamping
    hover_per_motor = m * g / 4.0
    f_min = 0.0
    f_max = hover_per_motor * 4.0  # max 4x hover per motor

    for i in range(N):
        # Clamp motor forces to prevent explosion
        f = np.clip(motor_forces[i], f_min, f_max)
        total_thrust = np.sum(f)

        # Torque in body frame (X-configuration)
        tau = np.array([
            l / np.sqrt(2) * (f[0] - f[1] - f[2] + f[3]),
            l / np.sqrt(2) * (f[0] + f[1] - f[2] - f[3]),
            k_m * (f[0] - f[1] + f[2] - f[3])
        ])
        # Clamp torque
        tau = np.clip(tau, -2.0, 2.0)

        # Store state
        euler_clamped = np.clip(euler, -np.pi / 2, np.pi / 2)
        state[i] = np.concatenate([pos, vel, euler_clamped])

        # Rotation matrix from euler angles
        R_mat = R.from_euler('xyz', euler).as_matrix()

        # Translational dynamics: m*a = R*[0,0,T] - m*g*e3
        thrust_world = R_mat @ np.array([0.0, 0.0, total_thrust])
        acc = (thrust_world - np.array([0.0, 0.0, m * g])) / m
        # Clamp acceleration
        acc = np.clip(acc, -30.0, 30.0)

        # Rotational dynamics: ω̇ = J⁻¹(τ - ω×Jω)
        # Simplified: ignore gyroscopic term for stability
        ang_acc = J_inv @ tau
        ang_acc = np.clip(ang_acc, -50.0, 50.0)

        # Euler integration (velocity-position, then omega-euler)
        vel = vel + acc * dt
        vel = np.clip(vel, -20.0, 20.0)
        pos = pos + vel * dt

        omega = omega + ang_acc * dt
        omega = np.clip(omega, -10.0, 10.0)

        # Update euler angles via small-angle approximation (stable)
        # φ̇ ≈ ω_x + ω_y*sin(φ)*tan(θ) + ω_z*cos(φ)*tan(θ)
        # For small angles: φ̇ ≈ ω
        euler = euler + omega * dt

    return state


def skew_symmetric(v):
    """Convert 3-vector to skew-symmetric matrix."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0]
    ])


# ============================
# Domain Randomization
# ============================

def sample_randomized_params(nominal, delta_fraction=None):
    """
    Sample randomized quadrotor parameters around nominal.
    Matches paper Table I randomization ranges.
    """
    if delta_fraction is None:
        delta_fraction = {
            'mass': 0.50,       # ±50%
            'inertia': 0.30,    # ±30%
            'k_m': 0.50,        # ±50%
            'drag': 0.50,       # drag scaling
            'motor_tau': 0.50,  # motor time constant range
        }

    params = {}

    # Mass: ±50% around nominal
    params['mass'] = nominal['mass'] * (1.0 + np.random.uniform(
        -delta_fraction['mass'], delta_fraction['mass']))

    # Inertia: ±30% around nominal
    scale_J = 1.0 + np.random.uniform(
        -delta_fraction['inertia'], delta_fraction['inertia'])
    params['J'] = nominal['J'] * scale_J

    # Motor time constant: [0.01, 0.1] s
    params['motor_tau'] = np.random.uniform(0.01, 0.1)

    # Drag coefficients: [0.1, 0.5]
    drag_scale = np.random.uniform(0.1, 0.5)
    params['D'] = np.diag([drag_scale, drag_scale, drag_scale * 0.5])

    # Torque coefficient: ±50%
    params['k_m'] = nominal['k_m'] * (1.0 + np.random.uniform(
        -delta_fraction['k_m'], delta_fraction['k_m']))

    # Arm length and gravity stay constant
    params['l'] = nominal['l']
    params['g'] = nominal['g']

    return params


# ============================
# Main Dataset Generation
# ============================

def generate_trajectory(duration=10.0, dt=0.05, params=None, seed=None):
    """
    Generate a single state-action trajectory.

    Returns:
        states: (N, 9)  [x, y, z, vx, vy, vz, roll, pitch, yaw]
        actions: (N, 4) [f1, f2, f3, f4]
    """
    if seed is not None:
        np.random.seed(seed)

    if params is None:
        params = {
            'mass': 1.3,
            'J': np.diag([0.02, 0.02, 0.03]),
            'l': 0.2,
            'k_m': 0.05,
            'g': 9.81,
            'D': np.diag([0.3, 0.3, 0.15]),
        }

    # 1. Generate reference trajectory
    pos_ref, yaw_ref, t = generate_reference_trajectory(duration, dt, seed=seed)

    # 2. Compute derivatives
    vel_ref, acc_ref = compute_derivatives(pos_ref, dt)

    # 3. Inverse dynamics → motor forces
    motor_forces, _, _ = quadrotor_inverse_dynamics(
        pos_ref, vel_ref, acc_ref, yaw_ref, params)

    # Add small noise to motor forces for diversity
    motor_forces += np.random.randn(*motor_forces.shape) * 0.05 * np.mean(motor_forces)
    motor_forces = np.clip(motor_forces, 0.0, None)

    # 4. Forward simulate to get realistic states
    states = simulate_quadrotor(motor_forces, params, dt)

    # 5. Add observation noise (simulating state estimation error)
    states += np.random.randn(*states.shape) * np.array(
        [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.005, 0.005, 0.01])

    return states.astype(np.float32), motor_forces.astype(np.float32)


def generate_dataset(num_trajectories=500, num_domains=50, duration=10.0, dt=0.05):
    """
    Generate full dataset with domain randomization.

    Args:
        num_trajectories: total number of trajectories
        num_domains: number of randomized domains (paper uses 500)
        duration: trajectory duration in seconds (paper uses 10s)
        dt: timestep in seconds (paper uses 0.05s for 20Hz)

    Returns:
        states_all: (num_trajectories, steps, 9)
        actions_all: (num_trajectories, steps, 4)
    """
    nominal_params = {
        'mass': 1.3,
        'J': np.diag([0.02, 0.02, 0.03]),
        'l': 0.2,
        'k_m': 0.05,
        'g': 9.81,
    }

    n_steps = int(duration / dt)

    states_all = np.zeros((num_trajectories, n_steps, 9), dtype=np.float32)
    actions_all = np.zeros((num_trajectories, n_steps, 4), dtype=np.float32)

    # Generate domain parameters (each domain = one set of randomized params)
    domain_params = []
    for d in range(num_domains):
        domain_params.append(sample_randomized_params(nominal_params))

    print(f"Generating {num_trajectories} trajectories across {num_domains} domains...")

    for i in range(num_trajectories):
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{num_trajectories}...")

        # Assign domain (cycling through domains)
        params = domain_params[i % num_domains]

        states, actions = generate_trajectory(
            duration=duration, dt=dt, params=params, seed=i)

        states_all[i] = states
        actions_all[i] = actions

    print("Done!")
    return states_all, actions_all


# ============================
# Utility: combine into single array
# ============================

def stack_state_action(states, actions):
    """Stack states (N,T,9) and actions (N,T,4) into (N,T,13)."""
    return np.concatenate([states, actions], axis=2)


# ============================
# Main
# ============================

if __name__ == "__main__":
    np.random.seed(42)

    print("=" * 50)
    print("SkyJEPA Dataset Generation")
    print("=" * 50)

    num_traj = 2000
    num_domains = 100

    states, actions = generate_dataset(
        num_trajectories=num_traj,
        num_domains=num_domains,
        duration=10.0,
        dt=0.05,
    )

    # Save
    data_combined = stack_state_action(states, actions)
    np.save("data/trajectory.npy", data_combined)
    print(f"\nSaved: data/trajectory.npy  shape={data_combined.shape}")
    print(f"  {num_traj} trajectories, {data_combined.shape[1]} steps each")
    print(f"  Each step: 9D state + 4D action = 13D")
