import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel


# ==========================================
# 1. 物理参数与真实函数 (Car Example)
# ==========================================
lf = 1.105  # 前轴距
lr = 1.738  # 后轴距  
delta_t = 0.06

def true_dynamics( theta, delta):
    # 定义系统的真实动力学函数
    
    zeta = np.arctan(lr/(lf+lr) * np.tan(delta))
    g1 = np.cos(theta + zeta) * delta_t
    g2 = np.sin(theta + zeta) * delta_t
    g3 = np.sin(zeta) * delta_t / lr
    return np.array([g1, g2, g3])


# ==========================================
# 2. 计算 C_D 的函数 (基于论文 Eq. A.4)
# ==========================================
def compute_cd(Z, y_noise, y_true, w_bar, channel_name):
    print(f"\n ---开始优化通道 {channel_name} 的 超参数并计算C_D---")
    M = len(Z)

    kernel  = 1.0 * RBF(length_scale=[1.0, 1.0]) + WhiteKernel(noise_level=1.0e-7, noise_level_bounds="fixed") 
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)  
    gp.fit(Z, y_noise)  # Fit the GP to the data

    params = gp.kernel_.get_params()
    sf2 = params['k1__k1__constant_value']
    ell = params['k1__k2__length_scale']

    # 提取 GP 拟合出的实际噪声方差（用于观测，不参与理论 C_D 计算）
    fitted_noise_var = params['k2__noise_level']
    lam_sq = 1.0e-7  # 固定 λ² 为一个小值，避免过拟合导致的过小噪声估计影响 C_D 计算
    #lam_sq = params['k2__noise_level']

    print(f"  [GP 优化结果]")
    print(f"  Variance (sf^2)  : {sf2:.4f}")
    print(f"  Lengthscale (l)  : {ell}")
    print(f"  Noise Level (λ²) : {lam_sq:.2e}")

    K = (sf2 * RBF(length_scale=ell))(Z,Z)
    A = K + lam_sq * np.eye(M)
    A_inv = np.linalg.solve(A, np.eye(M))

    alpha = A_inv @ y_noise
    mu = K @ alpha

    Bg_sq = (y_true.T @ (A_inv @ y_true)) * 1.1
    norm_mu_sq = alpha.T @ K @ alpha
    cross_term = -2.0 * np.sum( alpha * y_noise - np.abs(alpha) * w_bar)
    residual = (1/(lam_sq)) * np.sum((np.abs(y_noise - mu) + w_bar)**2)

    cd = 0.5*(Bg_sq + norm_mu_sq + cross_term + residual)   

    print(f" [C_D 组件解析]")
    print(f" (1) B_g^2: {Bg_sq:12.4f}")
    print(f" (2) ||mu||^2: {norm_mu_sq:12.4f}")
    print(f" (3) Cross Term: {cross_term:12.4f}")
    print(f" (4) Residual: {residual:12.4f}")
    print(f" 最终 C_D: {cd:12.4f}")

    return cd, gp
    

def verify_theorem_physically(gps, Z_query, w_bar, delta_prob=0.01):
    print("\n" + "="*65)
    print("开始物理验证理论边界 (蒙特卡洛仿真)")
    print("="*65)
    
    # 1. 选取一个 Tractable (算力可及) 的 N 和对应的 eps
    # 假设在你之前的计算中，eps = 0.0020 时，N 大约是 2000 (你需要根据实际打印结果修改这两个值)
    test_eps = 0.0010
    test_N = 394
    trials = 1000      # 进行 1000 次独立实验来统计概率
    
    print(f"验证参数设定:")
    print(f"测试容差 epsilon : {test_eps}")
    print(f"单次实验抽取样本 N : {test_N}")
    print(f"独立重复实验总次数 : {trials}")
    print(f"理论保证成功率应   : >= {(1 - delta_prob)*100}%")
    print("-" * 65)

    # 2. 获取密集网格上的真实函数值 (Ground Truth)
    Y_true_dense = np.array([true_dynamics(t, d) for t, d in Z_query])
    
    # 3. 预先计算后验均值和协方差
    means = []
    covs = []
    for gp in gps:
        mean, cov = gp.predict(Z_query, return_cov=True)
        means.append(mean.ravel())
        covs.append(cov)
        
    success_count = 0
    
    # 4. 开始实验循环
    for t in range(trials):
        trial_success = False
        
        # 批量抽样以提高计算速度 (每次抽 batch_size 个)
        batch_size = 500
        sampled_count = 0
        
        while sampled_count < test_N:
            current_batch = min(batch_size, test_N - sampled_count)
            
            # 抽出当前 batch 的样本
            samples_ch1 = np.random.multivariate_normal(means[0], covs[0], size=current_batch) # 结果是 current_batch x n_point 的矩阵
            samples_ch2 = np.random.multivariate_normal(means[1], covs[1], size=current_batch)
            samples_ch3 = np.random.multivariate_normal(means[2], covs[2], size=current_batch)
            
            # 计算对比 Y_true 的最大偏差 (注意: 这里是对比真实函数)
            dev_ch1 = np.max(np.abs(samples_ch1 - Y_true_dense[:, 0]), axis=1) # 每个样本的最大偏差, axis=1 表示对每个样本的 n_point 个偏差取最大值
            dev_ch2 = np.max(np.abs(samples_ch2 - Y_true_dense[:, 1]), axis=1)
            dev_ch3 = np.max(np.abs(samples_ch3 - Y_true_dense[:, 2]), axis=1)
            
            # 检查这个 batch 中是否有"天选之子" (3个通道的误差都严格小于 eps)
            valid_mask = (dev_ch1 < test_eps) & (dev_ch2 < test_eps) & (dev_ch3 < test_eps)
            
            if np.any(valid_mask):
                trial_success = True
                break # 只要找到一个成功的，本次实验就算成功，提前结束抽样
                
            sampled_count += current_batch
            
        if trial_success:
            success_count += 1
            
        # 打印进度条
        if (t + 1) % 100 == 0:
            print(f"已完成实验: {t + 1}/{trials} | 当前成功率: {(success_count/(t+1))*100:.1f}%")

    # 5. 最终结果结算
    empirical_prob = success_count / trials
    print("-" * 65)
    print(f"验证完成!")
    print(f"实际统计成功率 : {empirical_prob * 100:.2f}%")
    
    if empirical_prob >= (1 - delta_prob):
        print("结论: 物理验证通过！实际概率满足理论下界。")
    else:
        print("结论: 验证未通过，可能存在理论常数低估 (如 Bg_sq) 或网格不够密集。")


# ==========================================
# 3. 主程序：蒙特卡洛计算 N
# ==========================================
def main():
    np.random.seed(24)
    #---设定理论参数---
    delta_prob = 0.01
    M_mc = 50000

    #根据论文选定测试的epsilon范围
    eps_test_list = [ 0.005, 0.002, 0.001, 0.0009, 0.0008, 0.0007,0.0006]

    w_bar = 1e-6

    print("=" * 65)
    print(f"CAR物理参数")
    print(f"设定测量噪声 w_bar: {w_bar:.4e}")
    print("=" * 65)

    # --- 1. 生成 5x9 训练数据 ---
    # 修正：仿真里 theta 是 5 等分，delta 是 9 等分，必须和 car_config.py 严格对齐
    theta, delta = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-0.6, 0.6, 9))
    Z_train = np.vstack((theta.ravel(), delta.ravel())).T
    Y_true = np.array([true_dynamics(t, d) for t, d in Z_train])
    # 假设 w_bar = 1e-6，我们认为它是 3 个标准差的边界 (即 99.7% 的概率都在这个范围内)
    sigma_noise = w_bar / 3.0  

        # 生成高斯噪声
    raw_noise = np.random.normal(0, sigma_noise, size=Y_true.shape)

    # 截断高斯噪声：强制把超出 [-w_bar, w_bar] 的极小概率异常值拉回到边界
    noise = np.clip(raw_noise, -w_bar, w_bar) 

    Y_noise = Y_true + noise
    

    #计算 3 个通道的 C_D并保留训练好的GP模型
    cd1, gp1 = compute_cd(Z_train, Y_noise[:,0], Y_true[:,0], w_bar, "g1")
    cd2, gp2 = compute_cd(Z_train, Y_noise[:,1], Y_true[:,1], w_bar, "g2")
    cd3, gp3 = compute_cd(Z_train, Y_noise[:,2], Y_true[:,2], w_bar, "g3")
    sum_cd = cd1 + cd2 + cd3

    print(f"\n理论复杂度总和; sum(C_D): {sum_cd:.4f} ")

    # --- 2. 构建连续状态空间的密集验证网格 ---
    # 生成 30x30 的密集网格来近似计算 ||g - mu||_infty
    th_dense, del_dense = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(-0.6, 0.6, 20))
    Z_query = np.vstack((th_dense.ravel(), del_dense.ravel())).T
    n_point = Z_query.shape[0]
    print(f"已构建验证网络, 共{n_point}个查询点.准备进行 {M_mc} 次蒙特卡洛采样.")

    # --- 3. 蒙特卡洛采样求最大偏差 ---
    gps = [gp1, gp2, gp3]
    max_devs = []

    for j, gp in enumerate(gps):
        mean, cov = gp.predict(Z_query, return_cov=True)
        #cov += np.eye(n_point)
        samples = np.random.multivariate_normal(mean.ravel(),cov, size=M_mc) #结果是 M_mc x n_point 的矩阵
        dev = np.max(np.abs(samples - mean.ravel()), axis=1)  # 每个样本的最大偏差, axis=1 表示对每个样本的 n_point 个偏差取最大值
        max_devs.append(dev) # 所有样本中的最大偏差
    print(f"完成 {M_mc} 次采样并计算最大偏差.{n_point}个查询点.")
    print(f"最大偏差: {[np.max(dev) for dev in max_devs]}")

    #---4. 计算不同epsilon 下的样本数 N ---
    print("\n" + "="*65)
    print(f"{'Epsilon': <10} | {'p1': <8} | {'p2': <8} | {'p3': <8} | {'所需样本数N(log scale)': <25}")
    print("-"*65)

    for eps in eps_test_list:
        p1 = np.sum(max_devs[0] < eps) / M_mc
        p2 = np.sum(max_devs[1] < eps) / M_mc
        p3 = np.sum(max_devs[2] < eps) / M_mc

        P_joint = p1 * p2 * p3

        if P_joint == 0:
            N_str = "inf"
        else:
            #N_str = np.log(delta_prob) / np.log(1 - np.exp(-sum_cd) * P_joint)
            log10_N = np.log10(-np.log(delta_prob)) - np.log10(P_joint) + sum_cd / np.log(10)
            N_str = f"10^{log10_N:.2f}" if log10_N >30 else f"{10**log10_N:.2e}"
            

        print(f"eps:{eps:<10.6f} | {p1:<8.6f} | {p2:<8.6f} | {p3:<8.6f} | {N_str: <25}")
    print("="*65)


    verify_theorem_physically([gp1, gp2, gp3], Z_query, w_bar, delta_prob)




if __name__ == "__main__":
    main()





