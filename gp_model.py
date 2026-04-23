import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel


class ExactRBFSingleOutputGP:
    def __init__(self, lengthscale, variance=1.0, noise_var=1e-5):
        self.lengthscale = np.asarray(lengthscale, dtype=float).reshape(1, -1)
        self.variance = float(variance)
        self.noise_var = float(noise_var)
        self.X = None
        self.y = None
        self.L = None
        self.alpha = None

    def kernel(self, Xa, Xb):
        Xa = np.asarray(Xa, dtype=float)
        Xb = np.asarray(Xb, dtype=float)
        diff = (Xa[:, None, :] - Xb[None, :, :]) / self.lengthscale
        sq = np.sum(diff**2, axis=2)
        return self.variance * np.exp(-0.5 * sq)

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float).reshape(-1)
        K = self.kernel(self.X, self.X)
        K[np.diag_indices_from(K)] += self.noise_var + 1e-10
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))
        return self

    def predict(self, Xq, return_cov=False, return_var=False):
        Xq = np.asarray(Xq, dtype=float)
        Kx = self.kernel(Xq, self.X)
        mean = Kx @ self.alpha
        v = np.linalg.solve(self.L, Kx.T)
        Kqq = self.kernel(Xq, Xq)
        cov = Kqq - v.T @ v
        cov = 0.5 * (cov + cov.T)
        cov[np.diag_indices_from(cov)] += 1e-10
        if return_cov:
            return mean, cov
        if return_var:
            return mean, np.maximum(np.diag(cov), 1e-12)
        return mean

    def predict_jacobian(self, Xq):
        Xq = np.asarray(Xq, dtype=float)
        Kx = self.kernel(Xq, self.X)
        diff = Xq[:, None, :] - self.X[None, :, :]
        scaled_diff = diff / (self.lengthscale ** 2)
        dK_dXq = -Kx[:, :, None] * scaled_diff
        jac = np.sum(dK_dXq * self.alpha[None, :, None], axis=1)
        return jac

    def posterior_with_augmented_observations(self, X_aug, y_aug):
        X_aug = np.asarray(X_aug, dtype=float)
        y_aug = np.asarray(y_aug, dtype=float).reshape(-1)
        gp_new = ExactRBFSingleOutputGP(
            lengthscale=self.lengthscale.ravel(),
            variance=self.variance,
            noise_var=self.noise_var,
        )
        X_all = np.vstack([self.X, X_aug]) if len(X_aug) else self.X.copy()
        y_all = np.concatenate([self.y, y_aug]) if len(y_aug) else self.y.copy()
        gp_new.fit(X_all, y_all)
        return gp_new


class MultiOutputGP:
    def __init__(
        self,
        input_dim=2,
        output_dim=3,
        lengthscale=(0.45, 0.22),
        variance=1.0,
        noise_var=1e-4,
        optimize=False,
    ):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.optimize = optimize
        variance_vec = np.asarray(
            variance if np.ndim(variance) else [variance] * output_dim, dtype=float
        )
        noise_vec = np.asarray(
            noise_var if np.ndim(noise_var) else [noise_var] * output_dim, dtype=float
        )
        self.models = [
            ExactRBFSingleOutputGP(
                lengthscale=lengthscale,
                variance=variance_vec[j],
                noise_var=noise_vec[j],
            )
            for j in range(output_dim)
        ]

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)

        if self.optimize:
            print("[MPC] GP 超参数已通过数据优化更新:")
            
            # --- [新增] 保持与 Linear 和 EMM 一致的噪声下界 ---
            lambda_sq_lower_bound = 1e-6
            
            for j in range(self.output_dim):
                # 初始超参数
                m = self.models[j]
                
                # --- [核心修改] 为 WhiteKernel 增加 noise_level_bounds ---
                kernel = m.variance * RBF(length_scale=m.lengthscale.ravel()) + \
                         WhiteKernel(noise_level=m.noise_var, noise_level_bounds=(lambda_sq_lower_bound, 1.0))
                
                # 使用 sklearn 寻找最佳超参数
                sk_gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=42)
                sk_gp.fit(X, Y[:, j])
                
                # 提取优化后的超参数
                params = sk_gp.kernel_.get_params()
                new_l = params['k1__k2__length_scale']
                new_sf2 = params['k1__k1__constant_value']
                new_noise = params['k2__noise_level']
                
                print(f"      Model {j+1} - Length Scale: {new_l}, Variance: {new_sf2:.4f}, Noise: {new_noise:.4f}")
                
                # 更新内部模型参数 (确保底层 ExactRBFSingleOutputGP 也用上了受限后的 noise_var)
                m.lengthscale = np.asarray(new_l, dtype=float).reshape(1, -1)
                m.variance = float(new_sf2)
                m.noise_var = float(new_noise)
                
                # 重新 fit 内部的精准解析模型
                m.fit(X, Y[:, j])
        else:
            for j in range(self.output_dim):
                self.models[j].fit(X, Y[:, j])
        return self

    def predict_mean_var(self, Xq):
        Xq = np.asarray(Xq, dtype=float)
        means, vars_ = [], []
        for j in range(self.output_dim):
            m, v = self.models[j].predict(Xq, return_var=True)
            means.append(m)
            vars_.append(v)
        return np.stack(means, axis=1), np.stack(vars_, axis=1)

    def predict_mean_cov(self, Xq):
        Xq = np.asarray(Xq, dtype=float)
        means, covs = [], []
        for j in range(self.output_dim):
            m, c = self.models[j].predict(Xq, return_cov=True)
            means.append(m)
            covs.append(c)
        return means, covs

    def sample_at_query_set(self, Xq, rng, sample_scale=1.0):
        Xq = np.asarray(Xq, dtype=float)
        means, covs = self.predict_mean_cov(Xq)
        samples = []
        for j in range(self.output_dim):
            raw = rng.multivariate_normal(means[j], covs[j])
            samples.append(means[j] + float(sample_scale) * (raw - means[j]))
        return np.stack(samples, axis=1)

    def predict_jacobian(self, Xq):
        Xq = np.asarray(Xq, dtype=float)
        jacs = [self.models[j].predict_jacobian(Xq) for j in range(self.output_dim)]
        res = np.stack(jacs, axis=1)
        if res.shape[0] == 1:
            return res[0]
        return res

    def posterior_with_augmented_observations(self, X_aug, Y_aug):
        gp_new = MultiOutputGP(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            lengthscale=self.models[0].lengthscale.ravel(),
            variance=[model.variance for model in self.models],
            noise_var=[model.noise_var for model in self.models],
            optimize=False,
        )
        gp_new.models = []
        for j in range(self.output_dim):
            gp_new.models.append(
                self.models[j].posterior_with_augmented_observations(X_aug, Y_aug[:, j])
            )
        return gp_new
