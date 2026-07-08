"""
GP轨迹采样 + 简化四旋翼动力学 + 域随机化，生成训练数据。
"""

import numpy as np
from scipy.linalg import cholesky, expm
from scipy.spatial.transform import Rotation as R


# GP 轨迹采样

def rbf_kernel(t1, t2, length_scale=2.0, variance=1.0):
    """RBF（平方指数）核函数。"""
    dist_sq = (t1 - t2) ** 2
    return variance * np.exp(-0.5 * dist_sq / (length_scale ** 2))


def periodic_kernel(t1, t2, period=5.0, length_scale=1.0, variance=1.0):
    """周期核函数，用于生成平滑重复模式。"""
    dist = np.abs(t1 - t2)
    sin_term = np.sin(np.pi * dist / period) ** 2
    return variance * np.exp(-2.0 * sin_term / (length_scale ** 2))


def sample_gp_trajectory(t, kernel_func, num_samples=1, jitter=1e-6):
    """从 GP 先验中采样平滑轨迹。"""
    n = len(t)
    K = kernel_func(t[:, None], t[None, :])
    K += jitter * np.eye(n)
    L = cholesky(K, lower=True)
    samples = L @ np.random.randn(n, num_samples)
    return samples


def generate_reference_trajectory(duration=10.0, dt=0.05, seed=None):
    """通过 GP 采样生成平滑 3D 参考轨迹，返回位置 (N,3) 和偏航角 (N,)。"""
    if seed is not None:
        np.random.seed(seed)

    n_steps = int(duration / dt)
    t = np.linspace(0, duration, n_steps)

    # 多尺度核：快变化 + 慢变化
    def combined_kernel(t1, t2):
        return (
            rbf_kernel(t1, t2, length_scale=5.0, variance=16.0)   # 慢速全局运动
            + rbf_kernel(t1, t2, length_scale=1.5, variance=4.0)  # 中等尺度
            + rbf_kernel(t1, t2, length_scale=0.5, variance=0.25) # 快速局部变化
            + periodic_kernel(t1, t2, period=np.random.uniform(2, 8),
                              length_scale=np.random.uniform(0.5, 2.0),
                              variance=np.random.uniform(1, 9))     # 周期模式
        )

    # x, y 独立采样；z 限制为正
    x = sample_gp_trajectory(t, combined_kernel, num_samples=1).flatten()
    y = sample_gp_trajectory(t, combined_kernel, num_samples=1).flatten()
    z_raw = sample_gp_trajectory(t, combined_kernel, num_samples=1).flatten()
    z = np.abs(z_raw) * 0.5 + 2.0   # z 保持 2-5m 范围

    # 缩放到合理范围
    x *= np.random.uniform(0.5, 2.0)
    y *= np.random.uniform(0.5, 2.0)

    # 偏航角平滑变化
    yaw = sample_gp_trajectory(
        t,
        lambda t1, t2: rbf_kernel(t1, t2, length_scale=3.0, variance=4.0),
        num_samples=1
    ).flatten()
    yaw *= 0.5

    pos = np.stack([x, y, z], axis=1)  # (N, 3)
    return pos, yaw, t


def compute_derivatives(traj, dt):
    """中心差分计算速度和加速度。"""
    vel = np.gradient(traj, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    return vel, acc


# 四旋翼逆动力学

def compute_motor_forces_from_desired(total_thrust, torque, l, k_m):
    """将目标总推力和机体扭矩转换为四个电机的力，X 构型混合矩阵求逆。"""
    # 逆混合矩阵（X 构型）
    inv_mix = np.array([
        [0.25,  np.sqrt(2) / (4 * l),  np.sqrt(2) / (4 * l),  0.25 / k_m],
        [0.25, -np.sqrt(2) / (4 * l),  np.sqrt(2) / (4 * l), -0.25 / k_m],
        [0.25, -np.sqrt(2) / (4 * l), -np.sqrt(2) / (4 * l),  0.25 / k_m],
        [0.25,  np.sqrt(2) / (4 * l), -np.sqrt(2) / (4 * l), -0.25 / k_m],
    ])

    desired = np.array([total_thrust, torque[0], torque[1], torque[2]])
    motor_forces = inv_mix @ desired
    return np.clip(motor_forces, 0.0, None)


def quadrotor_inverse_dynamics(pos_des, vel_des, acc_des, yaw_des, params):
    """逆动力学：从期望轨迹计算各电机推力。"""
    m, J, l, k_m, g = params['mass'], params['J'], params['l'], params['k_m'], params['g']
    N = len(pos_des)

    motor_forces = np.zeros((N, 4))
    attitude_euler = np.zeros((N, 3))
    body_rates = np.zeros((N, 3))

    for i in range(N):
        # 世界系下的期望力: F = m*(a + g*e3)
        gravity_vec = np.array([0.0, 0.0, g])
        F_des = m * (acc_des[i] + gravity_vec)

        # 推力方向 = 机体 z 轴
        F_norm = np.linalg.norm(F_des)
        if F_norm < 1e-6:
            z_B = np.array([0.0, 0.0, 1.0])
            thrust = 0.0
        else:
            z_B = F_des / F_norm
            thrust = F_norm

        # 机体 x 轴由偏航角确定：将世界 x 投影到垂直于 z_B 的平面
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

        # 用旋转矩阵导数近似机体角速率
        if i > 0:
            R_prev = R.from_euler('xyz', attitude_euler[i - 1]).as_matrix()
            R_dot = (R_mat - R_prev) / (1.0 / 20.0)
            omega_skew = R_mat.T @ R_dot
            body_rates[i] = np.array([
                omega_skew[2, 1],
                omega_skew[0, 2],
                omega_skew[1, 0]
            ])

        # 计算角加速度所需扭矩
        if i > 0 and i < N - 1:
            ang_acc = np.gradient(body_rates, 1.0 / 20.0, axis=0)[i]
        else:
            ang_acc = np.zeros(3)
        omega = body_rates[i]
        tau = J @ ang_acc + np.cross(omega, J @ omega)

        # 限制推力和扭矩防止数值爆炸
        thrust = np.clip(thrust, 0.0, m * g * 5.0)
        tau = np.clip(tau, -3.0, 3.0)
        motor_forces[i] = compute_motor_forces_from_desired(thrust, tau, l, k_m)

    # 限制所有电机力
    hover_per_motor = params['mass'] * params['g'] / 4.0
    motor_forces = np.clip(motor_forces, 0.0, hover_per_motor * 4.0)

    return motor_forces, attitude_euler, body_rates


# 前向仿真（含噪声和域随机化）

def simulate_quadrotor(motor_forces, params, dt=0.05):
    """给定电机力，用欧拉积分前向仿真四旋翼动力学。"""
    m, J, l, k_m, g = params['mass'], params['J'], params['l'], params['k_m'], params['g']
    N = motor_forces.shape[0]
    J_inv = np.linalg.inv(J)

    # 状态: [px, py, pz, vx, vy, vz, roll, pitch, yaw]
    state = np.zeros((N, 9))

    # 初始条件
    pos = np.array([0.0, 0.0, 2.0])
    vel = np.array([0.0, 0.0, 0.0])
    euler = np.array([0.0, 0.0, 0.0])
    omega = np.array([0.0, 0.0, 0.0])

    # 悬停时每个电机的推力，用于限幅
    hover_per_motor = m * g / 4.0
    f_min = 0.0
    f_max = hover_per_motor * 4.0

    for i in range(N):
        # 限制电机力
        f = np.clip(motor_forces[i], f_min, f_max)
        total_thrust = np.sum(f)

        # 机体扭矩（X 构型）
        tau = np.array([
            l / np.sqrt(2) * (f[0] - f[1] - f[2] + f[3]),
            l / np.sqrt(2) * (f[0] + f[1] - f[2] - f[3]),
            k_m * (f[0] - f[1] + f[2] - f[3])
        ])
        tau = np.clip(tau, -2.0, 2.0)

        # 保存状态
        euler_clamped = np.clip(euler, -np.pi / 2, np.pi / 2)
        state[i] = np.concatenate([pos, vel, euler_clamped])

        # 欧拉角 -> 旋转矩阵
        R_mat = R.from_euler('xyz', euler).as_matrix()

        # 平动动力学: m*a = R*[0,0,T] - m*g*e3
        thrust_world = R_mat @ np.array([0.0, 0.0, total_thrust])
        acc = (thrust_world - np.array([0.0, 0.0, m * g])) / m
        acc = np.clip(acc, -30.0, 30.0)

        # 转动动力学: ω̇ = J⁻¹(τ - ω×Jω)，忽略陀螺项以提高稳定性
        ang_acc = J_inv @ tau
        ang_acc = np.clip(ang_acc, -50.0, 50.0)

        # 欧拉积分
        vel = vel + acc * dt
        vel = np.clip(vel, -20.0, 20.0)
        pos = pos + vel * dt

        omega = omega + ang_acc * dt
        omega = np.clip(omega, -10.0, 10.0)

        # 小角度近似更新欧拉角
        euler = euler + omega * dt

    return state


def skew_symmetric(v):
    """3 维向量转反对称矩阵。"""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0]
    ])


# 域随机化

def sample_randomized_params(nominal, delta_fraction=None):
    """在名义值附近随机采样四旋翼参数。"""
    if delta_fraction is None:
        delta_fraction = {
            'mass': 0.50,
            'inertia': 0.30,
            'k_m': 0.50,
            'drag': 0.50,
            'motor_tau': 0.50,
        }

    params = {}

    # 质量: 名义值 ±50%
    params['mass'] = nominal['mass'] * (1.0 + np.random.uniform(
        -delta_fraction['mass'], delta_fraction['mass']))

    # 惯性: 名义值 ±30%
    scale_J = 1.0 + np.random.uniform(
        -delta_fraction['inertia'], delta_fraction['inertia'])
    params['J'] = nominal['J'] * scale_J

    # 电机时间常数: [0.01, 0.1] s
    params['motor_tau'] = np.random.uniform(0.01, 0.1)

    # 阻力系数: [0.1, 0.5]
    drag_scale = np.random.uniform(0.1, 0.5)
    params['D'] = np.diag([drag_scale, drag_scale, drag_scale * 0.5])

    # 扭矩系数: ±50%
    params['k_m'] = nominal['k_m'] * (1.0 + np.random.uniform(
        -delta_fraction['k_m'], delta_fraction['k_m']))

    # 臂长和重力保持恒定
    params['l'] = nominal['l']
    params['g'] = nominal['g']

    return params


# 主数据生成

def generate_trajectory(duration=10.0, dt=0.05, params=None, seed=None):
    """生成单条状态-动作轨迹。返回 states (N,9) 和 actions (N,4)。"""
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

    # 生成参考轨迹
    pos_ref, yaw_ref, t = generate_reference_trajectory(duration, dt, seed=seed)

    # 计算导数
    vel_ref, acc_ref = compute_derivatives(pos_ref, dt)

    # 逆动力学 -> 电机力
    motor_forces, _, _ = quadrotor_inverse_dynamics(
        pos_ref, vel_ref, acc_ref, yaw_ref, params)

    # 给电机力加小噪声增加多样性
    motor_forces += np.random.randn(*motor_forces.shape) * 0.05 * np.mean(motor_forces)
    motor_forces = np.clip(motor_forces, 0.0, None)

    # 前向仿真得到真实状态
    states = simulate_quadrotor(motor_forces, params, dt)

    # 加观测噪声（模拟状态估计误差）
    states += np.random.randn(*states.shape) * np.array(
        [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.005, 0.005, 0.01])

    return states.astype(np.float32), motor_forces.astype(np.float32)


def generate_dataset(num_trajectories=500, num_domains=50, duration=10.0, dt=0.05):
    """生成带域随机化的完整数据集。返回 (num_trajectories, steps, 9) 和 (num_trajectories, steps, 4)。"""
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

    # 生成各域的参数
    domain_params = []
    for d in range(num_domains):
        domain_params.append(sample_randomized_params(nominal_params))

    print(f"Generating {num_trajectories} trajectories across {num_domains} domains...")

    for i in range(num_trajectories):
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{num_trajectories}...")

        # 循环分配域
        params = domain_params[i % num_domains]

        states, actions = generate_trajectory(
            duration=duration, dt=dt, params=params, seed=i)

        states_all[i] = states
        actions_all[i] = actions

    print("Done!")
    return states_all, actions_all


# 工具函数：拼成单个数组

def stack_state_action(states, actions):
    """将 states (N,T,9) 和 actions (N,T,4) 拼成 (N,T,13)。"""
    return np.concatenate([states, actions], axis=2)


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

    # 保存
    data_combined = stack_state_action(states, actions)
    np.save("data/trajectory.npy", data_combined)
    print(f"\nSaved: data/trajectory.npy  shape={data_combined.shape}")
    print(f"  {num_traj} trajectories, {data_combined.shape[1]} steps each")
    print(f"  Each step: 9D state + 4D action = 13D")
