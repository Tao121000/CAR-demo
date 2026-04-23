import casadi as ca
import numpy as np

def _scenario_retry_counts(n_scenarios):
    counts = [n_scenarios]
    for candidate in (15, 10, 5, 1):
        if candidate < n_scenarios:
            counts.append(candidate)
    return counts

def build_multiscenario_mpc_car(x0, scenario_bank, p, mpc_cfg, ref_traj, bounds):
    n_scenarios = len(scenario_bank)
    horizon = int(mpc_cfg.horizon)
    nx, nu = 4, 2
    opti = ca.Opti()
    
    # Decision variables: one shared open-loop input sequence for all scenarios.
    u_var = opti.variable(horizon, nu)
    x_vars = [opti.variable(horizon + 1, nx) for _ in range(n_scenarios)]
    
    # Slack variables for soft constraints (track boundaries)
    slack_vars = [opti.variable(horizon, 2) for _ in range(n_scenarios)] if mpc_cfg.use_soft_constraints else None

    # Weights
    q_mat = ca.DM(np.diag([mpc_cfg.q_x, mpc_cfg.q_y, mpc_cfg.q_theta, mpc_cfg.q_v]))
    r_mat = ca.DM(np.diag([mpc_cfg.r_a, mpc_cfg.r_delta]))
    
    x0_dm = ca.DM(np.asarray(x0, dtype=float).reshape(1, -1))
    ref_dm = ca.DM(np.asarray(ref_traj, dtype=float)) # shape (horizon, 4)
    bounds_dm = ca.DM(np.asarray(bounds, dtype=float)) # shape (horizon, 2)
    
    dt = p.dt
    objective = 0

    # 计算用于约束收缩的 c_thresholds (为了保证 Recursive Feasibility)
    L_lipschitz = mpc_cfg.lipschitz_L
    eps = mpc_cfg.gp_epsilon
    w_bar = mpc_cfg.noise_w_bar
    v_max = p.v_max
    eps_base = v_max * (eps + w_bar)
    
    c_thresholds = np.zeros(horizon)
    l_sum = 0.0
    for i in range(horizon):
        c_thresholds[i] = (L_lipschitz ** i) * eps_base + 2 * v_max * eps * l_sum
        l_sum += (L_lipschitz ** i)

    for n in range(n_scenarios):
        g_seq = scenario_bank[n]["G"]
        z_nom_seq = scenario_bank[n]["Z"]   
        jac_seq = scenario_bank[n]["Jac"]   
        
        opti.subject_to(x_vars[n][0, :] == x0_dm)
        
        if mpc_cfg.use_soft_constraints:
            opti.subject_to(ca.vec(slack_vars[n]) >= 0)
                
        for k in range(horizon):
            x_k = x_vars[n][k, :]
            u_k = u_var[k, :]
            
            x_p, y_p, theta, v = x_k[0], x_k[1], x_k[2], x_k[3]
            a, delta = u_k[0], u_k[1]
            
            # 1. GP injection using CasADi variables
            z_k_nom = ca.DM(z_nom_seq[k].reshape(1, -1))   # [theta_nom, delta_nom]
            g_k_nom = ca.DM(g_seq[k].reshape(-1, 1))       # [g1, g2, g3]^T
            jac_k = ca.DM(jac_seq[k])                      # 3x2 Jacobian
            
            z_k_casadi = ca.horzcat(theta, delta)
            
            # First-order Taylor expansion
            g_k = g_k_nom + ca.mtimes(jac_k, (z_k_casadi - z_k_nom).T)
            
            # 2. Dynamics
            x_p_next = x_p + v * g_k[0]
            y_p_next = y_p + v * g_k[1]
            theta_next = theta + v * g_k[2]
            v_next = v + a * dt
            
            x_next = ca.horzcat(x_p_next, y_p_next, theta_next, v_next)
            opti.subject_to(x_vars[n][k + 1, :] == x_next)

            # 3. Input constraints
            opti.subject_to(opti.bounded(-p.a_max, a, p.a_max))
            opti.subject_to(opti.bounded(-p.delta_max, delta, p.delta_max))
            
            # Velocity constraint
            opti.subject_to(opti.bounded(p.v_min, v_next, p.v_max))

            # 4. Boundary constraints (y bounds) with Strict Tightening
            # 根据理论，为了保证递归可行性，必须向内收缩累计的 \xi_k
            xi_k = np.sum(c_thresholds[:k]) if k > 0 else 0.0
            y_min_tight = bounds_dm[k, 0] + xi_k
            y_max_tight = bounds_dm[k, 1] - xi_k
            
            if mpc_cfg.use_soft_constraints:
                opti.subject_to(y_p_next >= y_min_tight - slack_vars[n][k, 0])
                opti.subject_to(y_p_next <= y_max_tight + slack_vars[n][k, 1])
                objective += mpc_cfg.soft_bound_weight * (slack_vars[n][k, 0]**2 + slack_vars[n][k, 1]**2) / n_scenarios
            else:
                opti.subject_to(y_p_next >= y_min_tight)
                opti.subject_to(y_p_next <= y_max_tight)

            # 5. Tracking cost
            x_ref_k = ref_dm[k, :]
            x_err = x_k - x_ref_k
            objective += ca.mtimes([x_err, q_mat, x_err.T]) / n_scenarios

        # Terminal cost
        x_err_terminal = x_vars[n][horizon, :] - ref_dm[horizon-1, :]
        # simple terminal cost = same as stage cost for now
        objective += ca.mtimes([x_err_terminal, q_mat, x_err_terminal.T]) / n_scenarios

    # Shared control effort is counted once because all scenarios use u_var.
    for k in range(horizon):
        u_k = u_var[k, :]
        objective += ca.mtimes([u_k, r_mat, u_k.T])

    # Initial guess
    opti.set_initial(u_var, 0.0)
    opti.minimize(objective)
    solver_opts = {
        "expand": True,
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.max_iter": 300,
        "ipopt.tol": 1e-4,
    }
    opti.solver("ipopt", solver_opts)
    return opti, u_var, x_vars, slack_vars


def solve_mpc_car(x0, scenario_bank, p, mpc_cfg, ref_traj, bounds):
    last_error = None
    for scenario_count in _scenario_retry_counts(len(scenario_bank)):
        bank_try = scenario_bank[:scenario_count]
        opti, u_var, x_vars, slack_vars = build_multiscenario_mpc_car(
            x0, bank_try, p, mpc_cfg, ref_traj, bounds
        )
        try:
            sol = opti.solve()
        except RuntimeError as exc:
            last_error = exc
            continue
        
        # Extract the shared open-loop control sequence.
        u_star = np.asarray(sol.value(u_var)).reshape(-1, 2)
        x_star = [np.asarray(sol.value(xv)) for xv in x_vars]
        slack_star = None
        if slack_vars is not None:
            slack_star = [np.asarray(sol.value(sv)) for sv in slack_vars]
        return u_star, x_star, slack_star
        
    raise last_error
