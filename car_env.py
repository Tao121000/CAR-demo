import numpy as np
from scipy.integrate import solve_ivp

class GroundTruthCar:
    """True Kinematic Bicycle Model for the Car."""
    def __init__(self, p):
        self.p = p

    def step(self, x_k, u_k):
        """
        Since the paper defines the true model already in discrete time:
        x(k+1) = f(x(k), u(k)) + B_d(v(k)) * g(theta(k), delta(k))
        We don't need continuous ODE integration unless we want sub-step accuracy.
        The paper treats this discrete equation AS the true dynamics.
        We will implement the exact discrete update.
        """
        x_p, y_p, theta, v = x_k
        a, delta = u_k
        dt = self.p.dt
        lr = self.p.lr
        lf = self.p.lf
        
        # Nominal part f(x,u)
        x_p_next_nom = x_p
        y_p_next_nom = y_p
        theta_next_nom = theta
        v_next_nom = v + a * dt
        
        # Disturbance part g(x,u)
        zeta = np.arctan( (lr / (lf + lr)) * np.tan(delta) )
        g1 = np.cos(theta + zeta) * dt
        g2 = np.sin(theta + zeta) * dt
        g3 = np.sin(zeta) * (1.0 / lr) * dt

        # ----- 加入真实的未知物理噪声 (Robustness Test) -----
        # 我们在这里给真实物理世界的 g 加上最大为 1e-3 的均匀分布噪声
        w_bar_true = 1e-6
        w1 = np.random.uniform(-w_bar_true, w_bar_true)
        w2 = np.random.uniform(-w_bar_true, w_bar_true)
        w3 = np.random.uniform(-w_bar_true, w_bar_true)
        
        g1 += w1
        g2 += w2
        g3 += w3
        # --------------------------------------------------
        
        # Multiply by Bd(v)
        x_p_next = x_p_next_nom + v * g1
        y_p_next = y_p_next_nom + v * g2
        theta_next = theta_next_nom + v * g3
        v_next = v_next_nom # v part of Bd is 0
        
        return np.array([x_p_next, y_p_next, theta_next, v_next], dtype=float)


def nominal_step(x, u, p):
    """
    f(x, u) from the paper.
    """
    x_p, y_p, theta, v = x
    a, delta = u
    dt = p.dt
    
    x_p_next = x_p
    y_p_next = y_p
    theta_next = theta
    v_next = v + a * dt
    
    return np.array([x_p_next, y_p_next, theta_next, v_next], dtype=float)


def evaluate_g(theta, delta, p):
    """Evaluates the true g(x, u) disturbance term."""
    lr = p.lr
    lf = p.lf
    dt = p.dt
    zeta = np.arctan( (lr / (lf + lr)) * np.tan(delta) )
    g1 = np.cos(theta + zeta) * dt
    g2 = np.sin(theta + zeta) * dt
    g3 = np.sin(zeta) * (1.0 / lr) * dt
    return np.array([g1, g2, g3], dtype=float)


def collect_residual_dataset_mesh(p, train_cfg):
    """
    Generates the 45 prior data points (noise-free) on a 5x9 mesh grid 
    of the set (theta, delta) = {[-1, 1] x [-0.6, 0.6]}.
    """
    theta_vals = np.linspace(train_cfg.grid_theta_min, train_cfg.grid_theta_max, train_cfg.grid_theta_steps)
    delta_vals = np.linspace(train_cfg.grid_delta_min, train_cfg.grid_delta_max, train_cfg.grid_delta_steps)
    
    z_list = []
    y_list = []
    
    for theta in theta_vals:
        for delta in delta_vals:
            # GP Input z = [theta, delta]
            z_list.append([theta, delta])
            
            # True mapping y = g(theta, delta)
            y_val = evaluate_g(theta, delta, p)
            y_list.append(y_val)
            
    return np.array(z_list, dtype=float), np.array(y_list, dtype=float)


def get_reference_trajectory(step_idx, ts, horizon, v_ref=15.0):
    """
    Generates an aggressive continuous sine wave trajectory (Slalom).
    Returns: ref_traj of shape (horizon, 4) -> [x, y, theta, v]
             bounds of shape (horizon, 2) -> [y_min, y_max]
    """
    t0 = step_idx * ts
    times = t0 + np.arange(horizon) * ts
    
    X = times * v_ref
    
    # 剧烈变化的连续正弦波曲线 (Aggressive Sine Wave)
    amplitude = 8.0 # 振幅 3 米
    wavelength = 30.0 # 每前进 50 米完成一个完整的 S 型弯
    frequency = 2 * np.pi / wavelength
    
    y_ref = amplitude * np.sin(frequency * X)
    dy_dx = amplitude * frequency * np.cos(frequency * X)
    theta_ref = np.arctan(dy_dx)
    
    # 动态道路边界（跟随参考线，左右各宽 1.5 米）
    y_bound_min = y_ref - 1.5
    y_bound_max = y_ref + 1.5
        
    ref_traj = np.zeros((horizon, 4))
    ref_traj[:, 0] = X
    ref_traj[:, 1] = y_ref
    ref_traj[:, 2] = theta_ref
    ref_traj[:, 3] = v_ref
    
    bounds = np.zeros((horizon, 2))
    bounds[:, 0] = y_bound_min
    bounds[:, 1] = y_bound_max
    
    return ref_traj, bounds
