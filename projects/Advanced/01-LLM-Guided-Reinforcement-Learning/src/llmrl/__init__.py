"""LLM-guided reinforcement learning.

The LLM (served by Lemonade) designs reward functions and interprets results.
PPO (PyTorch) learns the policy from a Gymnasium environment. LangGraph runs
the experiment loop, MLflow records every run, and OpenClaw drives the whole
thing through the ``llmrl`` CLI tool.
"""

__version__ = "0.1.0"
