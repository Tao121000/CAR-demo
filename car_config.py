import numpy as np
from dataclasses import dataclass, field

@dataclass
class CarParams:
    """Car kinematic bicycle model parameters."""
    dt: float = 0.06  # 60ms sampling time from the paper
    lf: float = 1.105  # Distance from CG to front axle
    lr: float = 1.738  # Distance from CG to rear axle
    
    # Input limits
    a_max: float = 8.0     # Max acceleration [m/s^2]
    delta_max: float = 0.6 # Max steering angle [rad] (from the paper's grid)
    
    # Velocity limits (optional but good for safety)
    v_min: float = 0.1
    v_max: float = 30.0

    K_feedback: np.ndarray = field(init=False)

    def __post_init__(self):
        # We will use K=0 for nominal rollouts, relying entirely on the MPC optimization `v`.
        self.K_feedback = np.zeros((2, 4), dtype=float)


@dataclass
class TrainConfig:
    """Offline GP data generation parameters for the Car."""
    # The GP is trained with 45 prior data points on a 5x9 mesh grid
    grid_theta_min: float = -1.0
    grid_theta_max: float = 1.0
    grid_theta_steps: int = 5
    
    grid_delta_min: float = -0.6
    grid_delta_max: float = 0.6
    grid_delta_steps: int = 9


@dataclass
class GPConfig:
    """GP Model hyperparameters for Car."""
    lengthscale_theta: float = 0.5
    lengthscale_delta: float = 0.5
    
    variance_g1: float = 0.1
    variance_g2: float = 0.1
    variance_g3: float = 0.1
    
    noise_var: float = 1e-12 # Noise-free in the paper: 10^-6 noise bound, so variance is tiny
    optimize_gp_hyperparams: bool = True
    
    scenario_sample_scale: float = 1.0


@dataclass
class MPCConfig:
    """MPC and Scenario management parameters for Car."""
    horizon: int = 15  # H=51 from the paper
    use_soft_constraints: bool = True
    n_scenarios: int = 30
    scenario_replenish_to: int = 5
    scenario_keep_min: int = 1

    lipschitz_L: float = 1.38
    gp_epsilon: float = 0.001
    noise_w_bar: float = 1e-6 # 放宽理论底线，用来包容刚刚加入的 1e-4 真实物理噪声
    fixed_scenario_pool: bool = True

    # Tracking weights [x, y, theta, v]
    q_x: float = 10.0
    q_y: float = 10.0
    q_theta: float = 1.0
    q_v: float = 1.0

    # Control penalties [a, delta]
    r_a: float = 0.1
    r_delta: float = 10.0
    
    # Soft constraint penalty
    soft_bound_weight: float = 1e6


@dataclass
class DemoConfig:
    """Demo script parameters."""
    seed: int = 21
    n_closed_loop_steps: int = 50
    
    x0_x: float = 0.3
    x0_y: float = 0.3
    x0_theta: float = 0.05
    x0_v: float = 15.0 # Initial speed 15 m/s (~54 km/h)
    
    open_loop_reachable_horizon: int = 51
    first_step_plot_scenarios: int = 50
    progress_print_every: int = 1
