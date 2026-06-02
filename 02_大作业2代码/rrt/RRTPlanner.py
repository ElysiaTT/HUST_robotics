from RRTTree import RRTTree
import numpy as np
import sys
import time


class RRTPlanner(object):
    def __init__(self, planning_env, bias = 0.05, eta = 1.0, max_iter = 10000):
        self.env = planning_env         # Map Environment
        self.tree = RRTTree(self.env)
        self.bias = bias                # Goal Bias
        self.max_iter = max_iter        # Max Iterations
        self.eta = eta                  # Distance to extend

    def Plan(self, start_config, goal_config):
        """ Some utility functions you can use:
            From RRTTree:
                new_vertex_id = self.tree.AddVertex(node, cost))
                self.tree.AddEdge(start_id, end_id)
                vertex_id, vertex = self.tree.GetNearestVertex(state)
            From RRTPlanner:
                new_state = self.sample(target_state)
                new_state = self.extend(state1, state2)
            From ArmEnvironment:
                cost = self.env.compute_distance(state1, state2
                reached_goal = self.env.goal_criterion(state)
        """
        # Initialize an empty plan.
        goal_id = -1
        plan = []
        plan_time = time.time()

        self.tree.AddVertex(start_config, cost=0)
        for _ in range(self.max_iter):
            x_rand = self.sample(goal_config)
            near_id, x_near = self.tree.GetNearestVertex(x_rand)
            x_new = self.extend(x_near, x_rand)
            if x_new is None:
                continue

            edge_cost = self.env.compute_distance(x_near, x_new)
            new_id = self.tree.AddVertex(
                x_new, cost=self.tree.costs[near_id] + edge_cost)
            self.tree.AddEdge(near_id, new_id)

            if self.env.goal_criterion(x_new):
                if self.env.edge_validity_checker(x_new, goal_config):
                    goal_cost = self.tree.costs[new_id] + self.env.compute_distance(
                        x_new, goal_config)
                    goal_id = self.tree.AddVertex(goal_config, cost=goal_cost)
                    self.tree.AddEdge(new_id, goal_id)
                    break

        if goal_id < 0:
            print("WARNING: RRT Failed!")
            sys.exit(-1)

        # Construct plan
        plan.insert(0, goal_config)
        cid = goal_id
        root_id = self.tree.GetRootID()
        while cid != root_id:
            cid = self.tree.edges[cid]
            plan.insert(0, self.tree.vertices[cid])
        plan = np.concatenate(plan, axis=1)

        plan_time = time.time() - plan_time
        print("Planning complete!")
        print(f"Planning Time: {plan_time:.3f}s")

        return plan.T

    def path_cost(self, path):
        """Return the total length of a path represented as an N x C array."""
        if path is None or len(path) < 2:
            return 0.0
        return sum(
            self.env.compute_distance(path[i], path[i + 1])
            for i in range(len(path) - 1)
        )

    def shortcut_smooth(self, path, num_iterations=200):
        """Shortcut-smooth an existing path by removing unnecessary waypoints.

        The path is represented as an N x C array, matching Plan's return value.
        At each iteration, two non-adjacent waypoints are sampled. If the direct
        edge is collision-free, the intermediate waypoints are removed.
        """
        if path is None or len(path) <= 2:
            return path

        smoothed = [np.asarray(config).reshape((self.env.c_space_dim, 1)) for config in path]
        for _ in range(num_iterations):
            if len(smoothed) <= 2:
                break
            i, j = sorted(np.random.choice(len(smoothed), size=2, replace=False))
            if j <= i + 1:
                continue
            if self.env.edge_validity_checker(smoothed[i], smoothed[j]):
                smoothed = smoothed[: i + 1] + smoothed[j:]
        return np.concatenate(smoothed, axis=1).T

    def extend(self, x_near, x_rand):
        """
        may be useful:
            self.eta: ratio to extend from x_near to x_rand
            bool_result = self.env.edge_validity_checker(x_near, x_new)
        return None if edge not valid
        """
        direction = x_rand - x_near
        distance = self.env.compute_distance(x_near, x_rand)
        if distance == 0:
            return None

        if self.eta <= 1:
            x_new = x_near + self.eta * direction
        else:
            step = min(self.eta, distance)
            x_new = x_near + direction / distance * step
        x_new = np.rint(x_new).astype(int)
        x_new = x_new.reshape(x_near.shape)

        if np.array_equal(x_new, x_near):
            return None
        if not self.env.edge_validity_checker(x_near, x_new):
            return None
        return x_new

    def sample(self, goal):
        # Sample random point from map
        if np.random.uniform() < self.bias:
            return goal
        return self.env.sample()
