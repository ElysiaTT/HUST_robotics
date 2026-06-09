

import numpy as np

from utils import minimized_angle


class ParticleFilter:
    def __init__(self, mean, cov, num_particles, alphas, beta):
        self.alphas = alphas
        self.beta = beta

        self._init_mean = mean
        self._init_cov = cov
        self.num_particles = num_particles
        self.reset()

    def reset(self):
        self.particles = np.zeros((self.num_particles, 3))
        for i in range(self.num_particles):
            self.particles[i, :] = np.random.multivariate_normal(
                self._init_mean.ravel(), self._init_cov)
        self.weights = np.ones(self.num_particles) / self.num_particles

    def move_particles(self, env, u):
        """Update particles after taking an action

        u: action
        """
        new_particles = np.zeros_like(self.particles)
        for i, particle in enumerate(self.particles):
            noisy_u = env.sample_noisy_action(u, self.alphas)
            new_particles[i, :] = env.forward(
                particle.reshape((-1, 1)), noisy_u).ravel()

        return new_particles

    def update(self, env, u, z, marker_id):
        """Update the state estimate after taking an action and receiving 
        a landmark observation.

        u: action
        z: landmark observation
        marker_id: landmark ID
        """
        particles = self.move_particles(env, u)

        weights = np.zeros(self.num_particles)
        for i, particle in enumerate(particles):
            z_pred = env.observe(particle.reshape((-1, 1)), marker_id)
            innovation = z - z_pred
            innovation[0, 0] = minimized_angle(innovation[0, 0])
            weights[i] = env.likelihood(innovation, self.beta)

        weight_sum = weights.sum()
        if weight_sum <= 0 or not np.isfinite(weight_sum):
            weights = np.ones(self.num_particles) / self.num_particles
        else:
            weights /= weight_sum

        self.particles = self.resample(particles, weights)
        self.weights = np.ones(self.num_particles) / self.num_particles

        mean, cov = self.mean_and_variance(self.particles)
        return mean, cov

    def resample(self, particles, weights):
        """Sample new particles and weights given current particles and weights. Be sure
        to use the low-variance sampler from class.

        particles: (n x 3) matrix of poses
        weights: (n,) array of weights
        """
        new_particles = np.zeros_like(particles)
        r = np.random.uniform(0, 1 / self.num_particles)
        c = weights[0]
        i = 0
        for m in range(self.num_particles):
            u = r + m / self.num_particles
            while u > c and i < self.num_particles - 1:
                i += 1
                c += weights[i]
            new_particles[m, :] = particles[i, :]
        return new_particles

    def mean_and_variance(self, particles):
        """Compute the mean and covariance matrix for a set of equally-weighted
        particles.

        particles: (n x 3) matrix of poses
        """
        mean = particles.mean(axis=0)
        mean[2] = np.arctan2(
            np.sin(particles[:, 2]).sum(),
            np.cos(particles[:, 2]).sum(),
        )

        zero_mean = particles - mean
        for i in range(zero_mean.shape[0]):
            zero_mean[i, 2] = minimized_angle(zero_mean[i, 2])
        cov = np.dot(zero_mean.T, zero_mean) / self.num_particles
        cov += np.eye(particles.shape[1]) * 1e-6  # Avoid bad conditioning 

        return mean.reshape((-1, 1)), cov
