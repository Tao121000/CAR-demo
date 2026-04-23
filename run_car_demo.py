import os
import time
import numpy as np
import matplotlib.pyplot as plt

from car_config import CarParams, TrainConfig, GPConfig, MPCConfig, DemoConfig
from car_env import GroundTruthCar, collect_residual_dataset_mesh, get_reference_trajectory
from gp_model import MultiOutputGP
from mpc_casadi_car import solve_mpc_car
from sampler_car import sample_scenario_bank, update_and_filter_scenario_bank
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def plot_car_trajectory(xs, refs, bounds, out_path):
    xs = np.array(xs)
    refs = np.array(refs)
    bounds = np.array(bounds)
    
    plt.figure(figsize=(10, 6))
    plt.plot(xs[:, 0], xs[:, 1], 'b-', label='Car Trajectory', linewidth=2)
    plt.plot(refs[:, 0], refs[:, 1], 'r--', label='Reference', alpha=0.7)
    
    plt.plot(refs[:, 0], bounds[:, 0], 'k-', label='Right Boundary')
    plt.plot(refs[:, 0], bounds[:, 1], 'k-', label='Left Boundary')
    
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.title('Car GP-MPC ISO 3888-2 Double Lane Change')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.savefig(out_path)
    plt.close()

def plot_reachable_set_car(bank, x_curr, bounds, step, out_path, mpc_cfg, p):
    plt.figure(figsize=(10, 6))
    
    # Plot bounds
    plt.plot(range(len(bounds)), bounds[:, 0], 'k-', label='Right Boundary')
    plt.plot(range(len(bounds)), bounds[:, 1], 'k-', label='Left Boundary')
    
    L = mpc_cfg.lipschitz_L
    eps = mpc_cfg.gp_epsilon
    w_bar = mpc_cfg.noise_w_bar
    v_max = p.v_max
    eps_base = v_max * (eps + w_bar)
    
    horizon = len(bank[0]["X"]) - 1
    eps_k = np.zeros(horizon + 1)
    l_sum = 0.0
    for k in range(1, horizon + 1):
        l_sum += L ** (k - 1)
        eps_k[k] = eps_base * l_sum
        
    all_y = np.array([sc["X"][:, 1] for sc in bank])
    min_y = np.min(all_y, axis=0)
    max_y = np.max(all_y, axis=0)
    
    # Fill the reachable set tube (the epsilon ball)
    plt.fill_between(range(horizon + 1), min_y - eps_k, max_y + eps_k, color='cyan', alpha=0.3, label='Reachable Set Tube (ε_k)')
    
    # Plot scenarios
    for i, sc in enumerate(bank):
        x_seq = sc["X"]
        if i == 0:
            plt.plot(range(len(x_seq)), x_seq[:, 1], 'b-', alpha=0.5, label='Scenarios')
        else:
            plt.plot(range(len(x_seq)), x_seq[:, 1], 'b-', alpha=0.5)
            
    # Plot current position
    plt.plot(0, x_curr[1], 'ro', label='Current Position')
    
    plt.xlabel('Horizon Steps')
    plt.ylabel('Y Position [m]')
    plt.title(f'Open-loop Reachable Set at Step {step}')
    plt.legend()
    plt.grid(True)
    plt.savefig(out_path)
    plt.close()

def run_main():
    p = CarParams()
    train_cfg = TrainConfig()
    gp_cfg = GPConfig()
    mpc_cfg = MPCConfig()
    demo_cfg = DemoConfig()

    out_dir = "outputs_car"
    ensure_dir(out_dir)

    print(f"\\n--- Starting Car GP-MPC Simulation ({demo_cfg.n_closed_loop_steps} Steps) ---")
    print(f"[Offline] Generating 45 noise-free prior data points on 5x9 mesh grid...")
    z_train, y_train = collect_residual_dataset_mesh(p, train_cfg)

    print("[MPC] Fitting GP Model...")
    gp = MultiOutputGP(
        input_dim=2,
        output_dim=3,
        lengthscale=(gp_cfg.lengthscale_theta, gp_cfg.lengthscale_delta),
        variance=(gp_cfg.variance_g1, gp_cfg.variance_g2, gp_cfg.variance_g3),
        noise_var=gp_cfg.noise_var,
        optimize=gp_cfg.optimize_gp_hyperparams,
    ).fit(z_train, y_train)

    x_current = np.array([demo_cfg.x0_x, demo_cfg.x0_y, demo_cfg.x0_theta, demo_cfg.x0_v], dtype=float)
    simulator = GroundTruthCar(p)

    xs = [x_current.copy()]
    us = []
    
    print("\\n[GP-MPC] Initializing Scenario Bank...")
    # Initial control guess: straight line, no steering, no acceleration
    v_init_guess = np.zeros((mpc_cfg.horizon, 2))
    
    scenario_bank = sample_scenario_bank(
        gp, x_current, v_init_guess, p,
        n_scenarios=mpc_cfg.n_scenarios,
        seed=demo_cfg.seed,
        sample_scale=gp_cfg.scenario_sample_scale,
    )
    
    start_time = time.time()
    all_refs = []
    all_bounds = []

    for step in range(demo_cfg.n_closed_loop_steps):
        # 1. Get reference and bounds for the current horizon
        ref_window, bounds_window = get_reference_trajectory(step, p.dt, mpc_cfg.horizon + 1, v_ref=demo_cfg.x0_v)
        all_refs.append(ref_window[0, :])
        all_bounds.append(bounds_window[0, :])

        # 2. Solve MPC
        try:
            u_opt, x_opt_scenarios, slack_opt = solve_mpc_car(
                x_current, scenario_bank, p, mpc_cfg, ref_window, bounds_window
            )
            u_apply = u_opt[0, :] # First control action
            
            # Save first step's reachable set for plotting later if needed
            if step == 10:
                plot_reachable_set_car(scenario_bank, x_current, bounds_window, step, os.path.join(out_dir, f"reachable_set_step_{step}.png"), mpc_cfg, p)
                
        except Exception as exc:
            print(f"\\n[Error] Step {step}: MPC Infeasible - {exc}")
            break

        us.append(u_apply.copy())

        # 3. Simulate true physics
        x_next_real = simulator.step(x_current, u_apply)
        xs.append(x_next_real.copy())

        # 4. Shift forward and filter scenarios
        v_next_guess = np.vstack([u_opt[1:, :], u_opt[-1:, :]])
        
        scenario_bank, kept, rejected = update_and_filter_scenario_bank(
            gp, scenario_bank, x_next_real, v_next_guess, p, mpc_cfg,
            sample_scale=gp_cfg.scenario_sample_scale,
        )

        # Replenish if needed (optional based on config)
        if len(scenario_bank) < mpc_cfg.scenario_replenish_to:
            new_scenarios = sample_scenario_bank(
                gp, x_next_real, v_next_guess, p,
                n_scenarios=(mpc_cfg.n_scenarios - len(scenario_bank)),
                seed=demo_cfg.seed + step,
                sample_scale=gp_cfg.scenario_sample_scale,
            )
            scenario_bank.extend(new_scenarios)

        if len(scenario_bank) == 0:
            print(f"\\n[Safety Termination] Step {step}: All scenarios rejected by theory (Bank collapsed).")
            break

        x_current = x_next_real

        if step % demo_cfg.progress_print_every == 0 or step == demo_cfg.n_closed_loop_steps - 1:
            print(
                f"[Run] Step {step:02d}/{demo_cfg.n_closed_loop_steps} | "
                f"Bank: {len(scenario_bank):02d} | "
                f"a={u_apply[0]:+.2f}, delta={u_apply[1]:+.2f} | "
                f"x={x_current[0]:.2f}, y={x_current[1]:.2f}, v={x_current[3]:.2f}"
            )

    end_time = time.time()
    print(f"\\n[GP-MPC] Simulation Finished! Time: {end_time - start_time:.2f}s")

    # Plotting
    plot_xs = xs[:-1] if len(xs) > 1 else xs
    if len(plot_xs) > 0 and len(all_refs) > 0:
        plot_car_trajectory(plot_xs, all_refs, all_bounds, os.path.join(out_dir, "car_trajectory.png"))
        print(f"Plots saved to {out_dir}")

if __name__ == "__main__":
    run_main()
