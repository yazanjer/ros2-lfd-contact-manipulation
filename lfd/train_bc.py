"""Collect demonstrations, train behaviour cloning policies, evaluate.

Compares a force-aware policy (proprioception + box + contact force) with a
force-blind one, so the value of the force channel is measured, not assumed.
"""
import argparse, json, os
import numpy as np, torch, torch.nn as nn
from env import PushEnv
from expert import ScriptedExpert


def collect(n, seed):
    env = PushEnv(seed=seed); ex = ScriptedExpert(np.random.default_rng(seed + 1))
    O, A, succ = [], [], 0
    for _ in range(n):
        o = env.reset(); ex.reset(); done = False
        while not done:
            a = ex.act(env)
            O.append(o); A.append(a - env.tip())  # residual (delta) action
            o, _, done, info = env.step(a)
        succ += info["success"]
    return np.array(O, np.float32), np.array(A, np.float32), succ / n


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, o))


def train(O, A, mask, epochs, seed):
    torch.manual_seed(seed)
    X = torch.tensor(O[:, mask]); Y = torch.tensor(A)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = mlp(X.shape[1], 2); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            b = perm[i:i + 512]
            loss = ((net((X[b] - mu) / sd) - Y[b] * 50) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net, mu, sd


def evaluate(net, mu, sd, mask, n, seed):
    env = PushEnv(seed=seed); s, dists = 0, []
    for _ in range(n):
        o = env.reset(); done = False
        while not done:
            with torch.no_grad():
                d = net((torch.tensor(o[mask], dtype=torch.float32) - mu) / sd).numpy() / 50
            o, _, done, info = env.step(env.tip() + d)
        s += info["success"]; dists.append(info["dist"])
    return s / n, float(np.mean(dists))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=int, default=100); p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--eval", type=int, default=50); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    O, A, exp_sr = collect(a.demos, a.seed)
    print(f"collected {a.demos} demos, {len(O)} steps, expert success {exp_sr:.2f}")
    full = np.arange(O.shape[1]); blind = full[:-3]
    res = {"expert_success": exp_sr, "demos": a.demos, "steps": int(len(O))}
    for name, m in [("force_aware", full), ("force_blind", blind)]:
        net, mu, sd = train(O, A, m, a.epochs, a.seed)
        sr, dist = evaluate(net, mu, sd, m, a.eval, a.seed + 1000)
        res[name] = {"success": sr, "final_dist_m": dist}
        print(f"{name}: success {sr:.2f}, mean final distance {dist:.3f} m")
        os.makedirs("runs", exist_ok=True)
        torch.save({"net": net.state_dict(), "mu": mu, "sd": sd, "mask": m}, f"runs/{name}.pt")
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/bc_seed{a.seed}.json", "w"), indent=2)
