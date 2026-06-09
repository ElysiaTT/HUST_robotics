import contextlib
import csv
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    import pybullet as p
except ImportError:
    p = None


ROOT = Path(__file__).resolve().parents[1]
HW1 = ROOT / "大作业1代码"
HW2 = ROOT / "大作业2代码"
OUT = ROOT / "实验结果"
MODEL_HW1 = ROOT / "模型与数据集" / "大作业1"


def add_path(path):
    path = str(path)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)


def resolve_checkpoint(path_text):
    path = Path(path_text)
    if path.exists():
        return str(path)
    for candidate in (MODEL_HW1 / path.name, HW1 / path.name):
        if candidate.exists():
            return str(candidate)
    return str(MODEL_HW1 / path.name)


def minimized_angle(angle):
    while angle < -np.pi:
        angle += 2 * np.pi
    while angle >= np.pi:
        angle -= 2 * np.pi
    return angle


def plot_hw1_extra_curves():
    rows = list(csv.DictReader((OUT / "hw1_summary.csv").open(encoding="utf-8")))

    def flt(row, key):
        return float(row[key])

    for filt in ["ekf", "pf"]:
        for metric, stdkey, ylabel, filename in [
            ("mean_position_error", "std_position_error", "Mean position error", f"hw1_{filt}_filter_only_position.png"),
            ("mean_anees", "std_anees", "Mean ANEES", f"hw1_{filt}_filter_only_anees.png"),
        ]:
            sub = [r for r in rows if r["experiment"] == "filter_noise_only" and r["filter"] == filt]
            sub.sort(key=lambda r: flt(r, "filter_factor"))
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.errorbar(
                [flt(r, "filter_factor") for r in sub],
                [flt(r, metric) for r in sub],
                yerr=[flt(r, stdkey) for r in sub],
                marker="o",
                capsize=3,
            )
            ax.set_xscale("log")
            ax.set_xlabel("filter noise factor")
            ax.set_ylabel(ylabel)
            ax.grid(True, which="both", alpha=0.3)
            fig.tight_layout()
            fig.savefig(OUT / filename, dpi=160)
            plt.close(fig)

    for metric, ylabel, filename in [
        ("mean_position_error", "Mean position error", "hw1_pf_particles_position.png"),
        ("mean_anees", "Mean ANEES", "hw1_pf_particles_anees.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for n in ["20", "50", "500"]:
            sub = [r for r in rows if r["experiment"] == "pf_particles_filter_noise" and r["num_particles"] == n]
            sub.sort(key=lambda r: flt(r, "filter_factor"))
            ax.plot([flt(r, "filter_factor") for r in sub], [flt(r, metric) for r in sub], marker="o", label=f"{n} particles")
        ax.set_xscale("log")
        ax.set_xlabel("filter noise factor")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=160)
        plt.close(fig)

    for n in ["20", "50", "500"]:
        sub = [r for r in rows if r["experiment"] == "pf_particles_filter_noise" and r["num_particles"] == n]
        sub.sort(key=lambda r: flt(r, "filter_factor"))
        factors = [flt(r, "filter_factor") for r in sub]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].errorbar(
            factors,
            [flt(r, "mean_position_error") for r in sub],
            yerr=[flt(r, "std_position_error") for r in sub],
            marker="o",
            capsize=3,
        )
        axes[0].set_xscale("log")
        axes[0].set_xlabel("filter noise factor")
        axes[0].set_ylabel("Mean position error")
        axes[0].grid(True, which="both", alpha=0.3)

        axes[1].errorbar(
            factors,
            [flt(r, "mean_anees") for r in sub],
            yerr=[flt(r, "std_anees") for r in sub],
            marker="o",
            capsize=3,
            color="tab:orange",
        )
        axes[1].set_xscale("log")
        axes[1].set_xlabel("filter noise factor")
        axes[1].set_ylabel("Mean ANEES")
        axes[1].grid(True, which="both", alpha=0.3)
        fig.suptitle(f"PF with {n} particles")
        fig.tight_layout()
        fig.savefig(OUT / f"hw1_pf_particles_{n}_separate.png", dpi=160)
        plt.close(fig)


def run_hw1_filter(kind, seed=1, num_particles=100):
    add_path(HW1)
    from soccer_field import Field
    from ekf import ExtendedKalmanFilter
    from pf import ParticleFilter
    import policies

    np.random.seed(seed)
    alphas = np.array([0.05**2, 0.005**2, 0.1**2, 0.01**2])
    beta = np.diag([np.deg2rad(5) ** 2])
    cwd = os.getcwd()
    os.chdir(HW1)
    try:
        env = Field(alphas, beta, gui=False)
    finally:
        os.chdir(cwd)
    policy = policies.OpenLoopRectanglePolicy()
    x0 = np.array([180, 50, 0]).reshape((-1, 1))
    initial_cov = np.diag([10, 10, 1])
    if kind == "ekf":
        filt = ExtendedKalmanFilter(x0, initial_cov, alphas, beta)
    else:
        filt = ParticleFilter(x0, initial_cov, num_particles, alphas, beta)

    states_noisefree, states_real, actions, _, obs_real = env.rollout(x0, policy, 200)
    states_filter = np.zeros_like(states_real)
    states_filter[0] = x0.ravel()
    for i in range(200):
        mean, _ = filt.update(env, actions[i].reshape((-1, 1)), obs_real[i].reshape((-1, 1)), env.get_marker_id(i))
        states_filter[i + 1] = mean[:3].ravel()
    if p.isConnected():
        p.disconnect()
    return states_noisefree, states_real, states_filter


def plot_hw1_trajectories():
    for kind in ["ekf", "pf"]:
        states_noisefree, states_real, states_filter = run_hw1_filter(kind)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(states_real[:, 0], states_real[:, 1], label="real", color="tab:blue")
        ax.plot(states_noisefree[:, 0], states_noisefree[:, 1], label="noise-free", color="tab:green")
        ax.plot(states_filter[:, 0], states_filter[:, 1], label=kind.upper(), color="tab:red")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / f"hw1_{kind}_trajectory.png", dpi=160)
        plt.close(fig)


def plot_hw2_slam_trajectory():
    for module_name in ["soccer_field", "policies", "utils"]:
        sys.modules.pop(module_name, None)
    add_path(HW2 / "ekf_slam")
    from soccer_field import Field
    from ekf_slam import ExtendedKalmanFilterSLAM
    import policies

    np.random.seed(1)
    control_cov = np.array([0.05, 0.005, 0.1, 0.01]) ** 2
    measure_cov = np.diag([np.deg2rad(5), 5]) ** 2
    cwd = os.getcwd()
    os.chdir(HW2 / "ekf_slam")
    try:
        env = Field(control_cov, measure_cov, max_range=250, gui=False)
    finally:
        os.chdir(cwd)
    policy = policies.OpenLoopRectanglePolicy()
    pose = np.array([180, 50, 0]).reshape((-1, 1))
    filt = ExtendedKalmanFilterSLAM(pose, np.diag([1, 1, 0.1]), control_cov, measure_cov)
    states_noisefree, states_real, actions, _, obs_real, marker_ids = env.rollout(pose, policy, 200)
    states_filter = np.zeros_like(states_real)
    states_filter[0] = pose.ravel()
    for i in range(200):
        mean, _ = filt.update(actions[i].reshape((-1, 1)), obs_real[i], marker_ids[i])
        states_filter[i + 1] = mean[:3].ravel()
    marker_gt = np.array([[env.MARKER_X_POS[i], env.MARKER_Y_POS[i]] for i in env.MARKERS])
    marker_est = filt.mu[3:].reshape(-1, 2)
    if p.isConnected():
        p.disconnect()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(states_real[:, 0], states_real[:, 1], label="real trajectory", color="tab:blue")
    ax.plot(states_filter[:, 0], states_filter[:, 1], label="EKF-SLAM trajectory", color="tab:red")
    ax.scatter(marker_gt[:, 0], marker_gt[:, 1], marker="x", s=80, label="true markers", color="black")
    ax.scatter(marker_est[:, 0], marker_est[:, 1], marker="o", s=40, label="estimated markers", color="tab:orange")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "hw2_slam_trajectory_map.png", dpi=160)
    plt.close(fig)


def plot_rrt_tree():
    for module_name in ["ArmEnvironment", "RRTPlanner", "RRTTree"]:
        sys.modules.pop(module_name, None)
    add_path(HW2 / "rrt")
    from ArmEnvironment import ArmEnvironment
    from RRTPlanner import RRTPlanner

    np.random.seed(0)
    random.seed(0)
    obstacles = [([0.3, 0, 0.6], [0.25, 0.25, 0.25]), ([-0.3, 0, 1.3], [0.25, 0.25, 0.25])]
    env = ArmEnvironment(str(HW2 / "rrt" / "2dof_planar_robot.urdf"), (0, 0), [0, 0, 2.0], obstacles)
    planner = RRTPlanner(env, bias=0.05, eta=1.0, max_iter=50000)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        path = planner.Plan(env.start, env.goal)
    visit_map = 1 - np.copy(env.map)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(visit_map, interpolation="nearest", cmap="gray", vmin=0, vmax=1)
    for idx in range(len(planner.tree.vertices)):
        if idx == planner.tree.GetRootID() or idx not in planner.tree.edges:
            continue
        econfig = planner.tree.vertices[idx]
        sconfig = planner.tree.vertices[planner.tree.edges[idx]]
        ax.plot([sconfig[1], econfig[1]], [sconfig[0], econfig[0]], color="tab:red", linewidth=0.5, alpha=0.35)
    path_t = path.T
    ax.plot(path_t[1], path_t[0], color="tab:blue", linewidth=2.5, label="final path")
    ax.scatter([env.start[1]], [env.start[0]], color="green", s=40, label="start")
    ax.scatter([env.goal[1]], [env.goal[0]], color="gold", s=40, label="goal")
    ax.set_xlabel("joint 2 index")
    ax.set_ylabel("joint 1 index")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "hw2_rrt_tree.png", dpi=160)
    plt.close(fig)
    if p.isConnected():
        p.disconnect()


def plot_rrt_tree_for_params(bias, eta, seed=0, max_iter=50000):
    for module_name in ["ArmEnvironment", "RRTPlanner", "RRTTree"]:
        sys.modules.pop(module_name, None)
    add_path(HW2 / "rrt")
    from ArmEnvironment import ArmEnvironment
    from RRTPlanner import RRTPlanner

    np.random.seed(seed)
    random.seed(seed)
    obstacles = [([0.3, 0, 0.6], [0.25, 0.25, 0.25]), ([-0.3, 0, 1.3], [0.25, 0.25, 0.25])]
    env = ArmEnvironment(str(HW2 / "rrt" / "2dof_planar_robot.urdf"), (0, 0), [0, 0, 2.0], obstacles)
    planner = RRTPlanner(env, bias=bias, eta=eta, max_iter=max_iter)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        path = planner.Plan(env.start, env.goal)

    visit_map = 1 - np.copy(env.map)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(visit_map, interpolation="nearest", cmap="gray", vmin=0, vmax=1)
    for idx in range(len(planner.tree.vertices)):
        if idx == planner.tree.GetRootID() or idx not in planner.tree.edges:
            continue
        econfig = planner.tree.vertices[idx]
        sconfig = planner.tree.vertices[planner.tree.edges[idx]]
        ax.plot([sconfig[1], econfig[1]], [sconfig[0], econfig[0]], color="tab:red", linewidth=0.5, alpha=0.35)
    path_t = path.T
    ax.plot(path_t[1], path_t[0], color="tab:blue", linewidth=2.5, label="final path")
    ax.scatter([env.start[1]], [env.start[0]], color="green", s=40, label="start")
    ax.scatter([env.goal[1]], [env.goal[0]], color="gold", s=40, label="goal")
    ax.set_title(f"bias={bias}, eta={eta}, seed={seed}")
    ax.set_xlabel("joint 2 index")
    ax.set_ylabel("joint 1 index")
    ax.legend()
    fig.tight_layout()
    bias_label = str(bias).replace(".", "p")
    eta_label = str(eta).replace(".", "p")
    out = OUT / f"hw2_rrt_tree_bias_{bias_label}_eta_{eta_label}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    if p.isConnected():
        p.disconnect()
    return out


def plot_rrt_tree_grid():
    outputs = []
    seed_overrides = {(0.20, 0.5): 1}
    for bias in [0.05, 0.20]:
        for eta in [0.5, 1.0]:
            outputs.append(
                plot_rrt_tree_for_params(
                    bias,
                    eta,
                    seed=seed_overrides.get((bias, eta), 0),
                    max_iter=15000,
                )
            )
    return outputs


def run_rrt_smoothing_experiment():
    for module_name in ["ArmEnvironment", "RRTPlanner", "RRTTree"]:
        sys.modules.pop(module_name, None)
    add_path(HW2 / "rrt")
    from ArmEnvironment import ArmEnvironment
    from RRTPlanner import RRTPlanner

    rows = []
    obstacles = [([0.3, 0, 0.6], [0.25, 0.25, 0.25]), ([-0.3, 0, 1.3], [0.25, 0.25, 0.25])]
    configs = [(0.05, 1.0), (0.20, 1.0)]
    for bias, eta in configs:
        for seed in range(5):
            np.random.seed(seed)
            random.seed(seed)
            env = ArmEnvironment(str(HW2 / "rrt" / "2dof_planar_robot.urdf"), (0, 0), [0, 0, 2.0], obstacles)
            planner = RRTPlanner(env, bias=bias, eta=eta, max_iter=50000)
            with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
                path = planner.Plan(env.start, env.goal)
            raw_cost = planner.path_cost(path)
            raw_nodes = len(path)
            smooth_path = planner.shortcut_smooth(path, num_iterations=300)
            smooth_cost = planner.path_cost(smooth_path)
            smooth_nodes = len(smooth_path)
            rows.append(
                {
                    "seed": seed,
                    "bias": bias,
                    "eta": eta,
                    "raw_cost": float(raw_cost),
                    "smooth_cost": float(smooth_cost),
                    "raw_nodes": raw_nodes,
                    "smooth_nodes": smooth_nodes,
                    "cost_reduction": float(raw_cost - smooth_cost),
                    "cost_reduction_percent": float((raw_cost - smooth_cost) / raw_cost * 100),
                }
            )
            if p.isConnected():
                p.disconnect()

    out_csv = OUT / "hw2_rrt_smoothing_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = []
    raw_means, smooth_means = [], []
    raw_stds, smooth_stds = [], []
    for bias, eta in configs:
        sub = [r for r in rows if r["bias"] == bias and r["eta"] == eta]
        labels.append(f"bias={bias}, eta={eta}")
        raw_costs = [r["raw_cost"] for r in sub]
        smooth_costs = [r["smooth_cost"] for r in sub]
        raw_means.append(np.mean(raw_costs))
        smooth_means.append(np.mean(smooth_costs))
        raw_stds.append(np.std(raw_costs))
        smooth_stds.append(np.std(smooth_costs))
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, raw_means, width, yerr=raw_stds, capsize=3, label="raw RRT")
    ax.bar(x + width / 2, smooth_means, width, yerr=smooth_stds, capsize=3, label="shortcut smoothed")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Path cost")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "hw2_rrt_smoothing_cost.png", dpi=160)
    plt.close(fig)

    return out_csv


class ZipCarDataset(Dataset):
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        names = self.zip.namelist()
        self.images = sorted([n for n in names if n.endswith(".png")])
        self.labels = sorted([n for n in names if n.endswith(".npy")])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.zip.open(self.images[idx])))
        label = np.load(self.zip.open(self.labels[idx])).reshape(6)
        return image, label


def make_dataset_if_needed(split, size, seed):
    MODEL_HW1.mkdir(parents=True, exist_ok=True)
    data_dir = MODEL_HW1 / f"hw1_{split}_dataset"
    zip_path = MODEL_HW1 / f"hw1_{split}_dataset.zip"
    if zip_path.exists():
        return zip_path
    for module_name in ["soccer_field", "policies", "utils", "make_data"]:
        sys.modules.pop(module_name, None)
    add_path(HW1)
    from make_data import make_dataset

    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        cwd = os.getcwd()
        os.chdir(HW1)
        try:
            make_dataset(str(data_dir), size, seed=seed, resolution=32)
        finally:
            os.chdir(cwd)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(data_dir.iterdir()):
            z.write(p, arcname=p.name)
    return zip_path


def train_observation_model(size_train=10000, size_test=1000, epochs=10):
    for module_name in ["observation_model"]:
        sys.modules.pop(module_name, None)
    add_path(HW1)
    from observation_model import ObservationModel

    train_zip = make_dataset_if_needed("train", size_train, 1234)
    test_zip = make_dataset_if_needed("test", size_test, 12345)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(ZipCarDataset(train_zip), batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(ZipCarDataset(test_zip), batch_size=64, shuffle=False, num_workers=0)
    rows = []
    for mode in ["phi", "xy"]:
        output_channels = 6 if mode == "phi" else 12
        model = ObservationModel(output_channels).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        losses = []
        for _ in range(epochs):
            model.train()
            for image, label in train_loader:
                x = image.float().to(device).div(255).permute(0, 3, 1, 2)
                y = label.float().to(device)
                pred = model(x)
                target = y if mode == "phi" else torch.cat([torch.cos(y), torch.sin(y)], dim=1)
                loss = F.mse_loss(pred, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
        errors = []
        model.eval()
        with torch.no_grad():
            for image, label in test_loader:
                x = image.float().to(device).div(255).permute(0, 3, 1, 2)
                y = label.float().to(device)
                pred = model(x)
                phi = pred if mode == "phi" else torch.atan2(pred[:, 6:], pred[:, :6])
                err = (phi - y).reshape(-1).cpu().numpy()
                errors.extend(abs(minimized_angle(float(e))) for e in err)
        ckpt = MODEL_HW1 / f"checkpoint_{mode}.pt"
        torch.save(model.state_dict(), ckpt)
        rows.append(
            {
                "mode": mode,
                "epochs": epochs,
                "train_size": size_train,
                "test_size": size_test,
                "device": str(device),
                "final_loss": float(np.mean(losses[-100:])),
                "error_mean": float(np.mean(errors)),
                "error_std": float(np.std(errors)),
                "checkpoint": str(ckpt),
            }
        )
    out_csv = OUT / "hw1_observation_model_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def evaluate_learned_pf():
    summary_path = OUT / "hw1_observation_model_summary.csv"
    if not summary_path.exists():
        return None
    rows = list(csv.DictReader(summary_path.open(encoding="utf-8")))
    best = min(rows, key=lambda r: float(r["error_mean"]))
    for module_name in ["soccer_field", "pf", "localization", "policies", "utils"]:
        sys.modules.pop(module_name, None)
    add_path(HW1)
    from soccer_field import Field
    from pf import ParticleFilter
    from localization import localize
    import policies

    alphas = np.array([0.05**2, 0.005**2, 0.1**2, 0.01**2])
    beta = np.diag([np.deg2rad(5) ** 2])
    results = []
    for seed in range(1, 6):
        np.random.seed(seed)
        cwd = os.getcwd()
        os.chdir(HW1)
        try:
            env = Field(
                alphas,
                beta,
                gui=False,
                use_learned_observation_model=resolve_checkpoint(best["checkpoint"]),
                supervision_mode=best["mode"],
                device="cpu",
            )
        finally:
            os.chdir(cwd)
        policy = policies.OpenLoopRectanglePolicy()
        initial_mean = np.array([180, 50, 0]).reshape((-1, 1))
        filt = ParticleFilter(initial_mean, np.diag([10, 10, 1]), 100, alphas, beta)
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            pe, anees = localize(env, policy, filt, initial_mean, 200, False)
        if env.p.isConnected():
            env.p.disconnect()
        results.append({"seed": seed, "mode": best["mode"], "position_error": float(pe), "anees": float(anees)})
    out_csv = OUT / "hw1_learned_pf_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    return out_csv


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plot_hw1_extra_curves()
    plot_hw1_trajectories()
    plot_hw2_slam_trajectory()
    plot_rrt_tree()
    plot_rrt_tree_grid()
    run_rrt_smoothing_experiment()
    print("plots complete")
    train_observation_model()
    print("observation model training complete")
    evaluate_learned_pf()
    print("learned PF evaluation complete")
