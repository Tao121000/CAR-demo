import numpy as np
from car_env import GroundTruthCar, evaluate_g

def _make_rng(seed=None, state=None):
    rng = np.random.default_rng(seed)
    if state is not None:
        rng.bit_generator.state = state
    return rng

def _empty_history():
    return np.zeros((0, 2), dtype=float), np.zeros((0, 3), dtype=float)

def _conditioned_gp(gp, history_z, history_g):
    if len(history_z) == 0:
        return gp
    return gp.posterior_with_augmented_observations(history_z, history_g)

def _rollout_one_scenario(gp, x0, V, p, rng, sample_scale, history_z=None, history_g=None):
    horizon = V.shape[0]
    x = np.asarray(x0, dtype=float).copy()
    
    x_seq, g_seq, z_seq, jac_seq = [x.copy()], [], [], []
    
    if history_z is None or history_g is None:
        history_z, history_g = _empty_history()
        
    aug_z = np.asarray(history_z, dtype=float).copy()
    aug_g = np.asarray(history_g, dtype=float).copy()
    gp_cond = _conditioned_gp(gp, aug_z, aug_g)
    
    rng_state_after_first = None

    for k in range(horizon):
        u_k = V[k, :] # u = [a, delta]. Note: V contains the full sequence of u for this scenario
        
        # GP query point z_k = [theta, delta]
        theta_k = x[2]
        delta_k = u_k[1]
        z_k = np.array([[theta_k, delta_k]], dtype=float)
        
        # Sample disturbance
        g_k = gp_cond.sample_at_query_set(z_k, rng=rng, sample_scale=sample_scale)[0]
        
        # Compute Jacobian
        jac_k = gp_cond.predict_jacobian(z_k)
        jac_seq.append(jac_k.copy())

        if k == 0:
            rng_state_after_first = rng.bit_generator.state.copy()

        # True dynamics update but with sampled disturbance
        x_p, y_p, theta, v = x
        a, delta = u_k
        dt = p.dt
        
        x_p_next = x_p + v * g_k[0]
        y_p_next = y_p + v * g_k[1]
        theta_next = theta + v * g_k[2]
        v_next = v + a * dt
        
        x_next = np.array([x_p_next, y_p_next, theta_next, v_next])

        z_seq.append(z_k[0].copy())
        g_seq.append(g_k.copy())
        x_seq.append(x_next.copy())

        aug_z = np.vstack([aug_z, z_k])
        aug_g = np.vstack([aug_g, g_k.reshape(1, -1)])
        gp_cond = gp.posterior_with_augmented_observations(aug_z, aug_g)
        x = x_next

    return np.asarray(x_seq), np.asarray(g_seq), np.asarray(z_seq), np.asarray(jac_seq), aug_z, aug_g, rng_state_after_first

def sequential_sample_one_scenario(
    gp, x0, V, p, rng=None, seed=None, sample_scale=1.0,
    history_z=None, history_g=None, rng_state=None, scenario_id=None
):
    if rng is None:
        rng = _make_rng(seed=seed, state=rng_state)
    x_seq, g_seq, z_seq, jac_seq, history_z_out, history_g_out, rng_state_after_first = _rollout_one_scenario(
        gp, x0, V, p, rng, sample_scale, history_z=history_z, history_g=history_g
    )
    return {
        "X": x_seq,
        "G": g_seq,
        "Z": z_seq,
        "Jac": jac_seq,
        "history_Z": history_z_out,
        "history_G": history_g_out,
        "rng_initial_state": rng_state if rng_state is not None else rng.bit_generator.state.copy(),
        "rng_state_after_first": rng_state_after_first,
        "scenario_id": scenario_id,
    }

def sample_scenario_bank(gp, x0, V, p, n_scenarios, seed=0, sample_scale=1.0):
    base_rng = np.random.default_rng(seed)
    seeds = base_rng.integers(0, 2**32 - 1, size=n_scenarios, dtype=np.uint32)
    return [
        sequential_sample_one_scenario(
            gp, x0, V, p, seed=int(seeds[idx]), sample_scale=sample_scale, scenario_id=idx
        )
        for idx in range(n_scenarios)
    ]

def update_and_filter_scenario_bank(gp, old_bank, x_real_next, V_next, p, mpc_cfg, sample_scale=1.0):
    if not old_bank:
        return [], 0, 0
    
    horizon = V_next.shape[0]
    L = mpc_cfg.lipschitz_L
    eps = mpc_cfg.gp_epsilon
    w_bar = mpc_cfg.noise_w_bar
    
    # B_d_norm depends on velocity, we will bound it by v_max for safety verification
    v_max = p.v_max
    B_d_norm = v_max # Norm of [v*I3; 0] is exactly |v|
    
    eps_base = B_d_norm * (eps + w_bar)
    
    c_thresholds = np.zeros(horizon)
    l_sum = 0.0
    for i in range(horizon):
        c_thresholds[i] = (L ** i) * eps_base + 2 * B_d_norm * eps * l_sum
        l_sum += (L ** i)
    
    new_bank = []
    rejected_count = 0
    
    for sc_old in old_bank:
        state_after_first = sc_old.get("rng_state_after_first")
        if state_after_first is None:
            rejected_count += 1
            continue
            
        history_z = np.array([sc_old["Z"][0]])
        history_g = np.array([sc_old["G"][0]])
        
        sc_new = sequential_sample_one_scenario(
            gp=gp, x0=x_real_next, V=V_next, p=p, rng_state=state_after_first,
            sample_scale=sample_scale, history_z=history_z, history_g=history_g,
            scenario_id=sc_old.get("scenario_id")
        )
        
        x_old = sc_old["X"]
        x_new = sc_new["X"]
        
        is_valid = True
        for i in range(horizon):
            dist = np.linalg.norm(x_new[i] - x_old[i+1])
            if dist > c_thresholds[i]:
                is_valid = False
                break
        
        if is_valid:
            new_bank.append(sc_new)
        else:
            rejected_count += 1
            
    return new_bank, len(new_bank), rejected_count
