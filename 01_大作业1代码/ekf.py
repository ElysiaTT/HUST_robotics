

import numpy as np

from utils import minimized_angle


class ExtendedKalmanFilter:
    def __init__(self, mean, cov, alphas, beta):
        self.alphas = alphas
        self.beta = beta

        self._init_mean = mean
        self._init_cov = cov
        self.reset()

    def reset(self):
        self.mu = self._init_mean
        self.sigma = self._init_cov

    def update(self, env, u, z, marker_id):
        """Update the state estimate after taking an action and receiving a landmark
        observation.

        u: action
        z: landmark observation
        marker_id: landmark ID
        """
        G = env.G(self.mu, u)
        V = env.V(self.mu, u)
        M = env.noise_from_motion(u, self.alphas)

        mu_pred = env.forward(self.mu, u)
        sigma_pred = G @ self.sigma @ G.T + V @ M @ V.T

        H = env.H(mu_pred, marker_id)
        z_pred = env.observe(mu_pred, marker_id)
        innovation = z - z_pred
        innovation[0, 0] = minimized_angle(innovation[0, 0])

        S = H @ sigma_pred @ H.T + self.beta
        K = sigma_pred @ H.T @ np.linalg.inv(S)

        self.mu = mu_pred + K @ innovation
        self.mu[2, 0] = minimized_angle(self.mu[2, 0])
        self.sigma = (np.eye(self.sigma.shape[0]) - K @ H) @ sigma_pred

        return self.mu, self.sigma
