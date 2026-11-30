"""Sanity-check the course environment."""
import platform
import sys

import gymnasium as gym
import numpy as np
import torch

print(f"python      {sys.version.split()[0]}  ({platform.machine()})")
print(f"numpy       {np.__version__}")
print(f"torch       {torch.__version__}   mps={torch.backends.mps.is_available()}  cuda={torch.cuda.is_available()}")
print(f"gymnasium   {gym.__version__}")

env = gym.make("CartPole-v1")
obs, _ = env.reset(seed=0)
G, done = 0.0, False
while not done:
    obs, r, term, trunc, _ = env.step(env.action_space.sample())
    G += r
    done = term or trunc
print(f"CartPole random-policy episode return: {G:.0f}  (expect ~10-40)")

x = torch.randn(256, 4)
net = torch.nn.Sequential(torch.nn.Linear(4, 64), torch.nn.Tanh(), torch.nn.Linear(64, 2))
net(x).sum().backward()
print("autograd OK")
print("\nAll good. Start with modules/m01_bandits/README.md")
