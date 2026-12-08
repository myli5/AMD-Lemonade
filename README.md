# AMD Lemonade Playbooks

Hands-on projects for building local AI applications with [Lemonade Server](https://lemonade-server.ai) on AMD hardware (Ryzen AI NPU, Radeon iGPU/GPU, ROCm). Every model runs on your own machine.

The projects are split into three levels: **Beginner**, **Intermediate** and **Advanced**. Each one has a demo video on YouTube. Each project folder contains:

- the source code, with its own `README.md` covering setup and usage
- a `video/` folder with a copy of the demo video

## Repository layout

```
projects/
├── 1-Beginner/
├── 2-Intermediate/
└── 3-Advanced/
```

## Beginner

Playlist: [AMD - Lemonade - Beginner](https://youtube.com/playlist?list=PLUaL6d7RpUu8)

| # | Project | Description | Video |
|---|---|---|---|
| 1 | [Lemonade Introduction](projects/1-Beginner/01-Lemonade-Introduction) | A narrated video course introducing Lemonade Server, built with Manim and edge-tts. | [Watch](https://youtu.be/8TcM0eo8VQM) |
| 2 | [Ryzen AI NPU Setup](projects/1-Beginner/02-Ryzen-AI-NPU-Setup) | Setting up the Ryzen AI NPU, with a hybrid NPU + iGPU pipeline that reports per-stage telemetry. | [Watch](https://youtu.be/5RjIoAg7YlQ) |
| 3 | [RAG Demo](projects/1-Beginner/03-RAG-Demo) | A technical PDF assistant using local RAG with Lemonade and ChromaDB, giving cited answers. | [Watch](https://youtu.be/rqjLTQJCGmA) |
| 4 | [Machine Learning Demo](projects/1-Beginner/04-Machine-Learning-Demo) | Sentence embeddings and semantic search on Lemonade Server, with walkthrough notebooks. | [Watch](https://youtu.be/xIjdL0pd4JQ) |
| 5 | [AI HIP Beginner Tutorial](projects/1-Beginner/05-AI-HIP-Beginner-Tutorial) | Learn AMD HIP GPU programming in C++ through 11 hands-on labs, with a Qwen3 AI instructor on Lemonade Server. | [Watch](https://youtu.be/67TY1zmR3JA) · [VS Code](https://youtu.be/XQwvf43yMdA) |
| 6 | [Multilingual AI Voice Assistant](projects/1-Beginner/06-Multilingual-AI-Voice-Assistant) | A fully local speech-to-speech assistant in 17 languages: Whisper, a Lemonade LLM and XTTS-v2. | [Video](projects/1-Beginner/06-Multilingual-AI-Voice-Assistant/video/Beginner-multilingual-ai-voice-assistant-demo.mp4) |

## Intermediate

Playlist: [AMD - Lemonade - Intermediate](https://youtube.com/playlist?list=PLOCrPIugt9iE)

| # | Project | Description | Video |
|---|---|---|---|
| 1 | [Graph RAG Demo](projects/2-Intermediate/01-Graph-RAG-Demo) | A local GraphRAG knowledge assistant using Lemonade embeddings and Neo4j. | [Watch](https://youtu.be/Xv8JfYNkqhI) |
| 2 | [Multilingual Podcast Generator](projects/2-Intermediate/02-Multilingual-Podcast-Generator) | Turns a topic into a finished two-host podcast episode in one or more languages. | [Watch](https://youtu.be/-3SGjjz1MhM) |
| 3 | [Synthetic Dataset Generator](projects/2-Intermediate/03-Synthetic-Dataset-Generator) | Generates instruction/response datasets locally, using only the Python standard library. | [Watch](https://youtu.be/6CbeEsd2u_w) |
| 4 | [Jupyter AI Coding Assistant](projects/2-Intermediate/04-Jupyter-AI-Coding-Assistant) | Explain, debug, optimize or generate notebook code with a Qwen Coder model on Lemonade, run only after you approve it. | [Video](projects/2-Intermediate/04-Jupyter-AI-Coding-Assistant/video/Intermediate-jupyter-ai-coding-assistant-demo.mp4) · [Config](projects/2-Intermediate/04-Jupyter-AI-Coding-Assistant/video/Intermediate-jupyter-ai-coding-assistant-config-demo.mp4) |

## Advanced

Playlist: [AMD - Lemonade - Advanced](https://youtube.com/playlist?list=PLC0bNCPg8OJA)

| # | Project | Description | Video |
|---|---|---|---|
| 1 | [LLM-Guided Reinforcement Learning](projects/3-Advanced/01-LLM-Guided-Reinforcement-Learning) | The LLM designs the experiments and PPO learns the policy (OpenClaw, Gymnasium, PyTorch, LangGraph). | [Watch](https://youtu.be/J0nw87yG4xw) |
| 2 | [OpenClaw Agentic RAG](projects/3-Advanced/02-OpenClaw-Agentic-RAG) | A local agentic RAG and knowledge graph assistant (OpenClaw, LangGraph, GraphRAG, ChromaDB). | [Watch](https://youtu.be/30HD--xI9uo) |
| 3 | [Local LLM Observability](projects/3-Advanced/03-Local-LLM-Observability) | Monitors Lemonade with Prometheus and Grafana: tokens/sec, latency, memory and GPU use. | [Watch](https://youtu.be/-ipz_m1bF0U) |
| 4 | [ComfyUI Lemonade](projects/3-Advanced/04-ComfyUI-Lemonade) | ComfyUI custom nodes that send image generation work to Lemonade Server. | [Watch](https://youtu.be/y5Z7OZzh-dY) |
| 5 | [Automated Fine-Tuning](projects/3-Advanced/05-Automated-Fine-Tuning) | One command takes a dataset through LoRA training, GGUF export, deployment to Lemonade and evaluation. | [Watch](https://youtu.be/7bqgiV-VdgU) |
| 6 | [ROCm Multimodal RAG](projects/3-Advanced/06-ROCm-Multimodal-RAG) | Chat with PDFs, images and videos, running fully locally on ROCm and Lemonade. | [Watch](https://youtu.be/DrXv3xtTsUA) |
| 7 | [Data Engineering Agent](projects/3-Advanced/07-Data-Engineering-Agent) | A private data engineering assistant for Spark and SQL, powered by Lemonade. | [Watch](https://youtu.be/vPTjv9UoAsA) |
| 8 | [Dynamic Model Loading & Unloading](projects/3-Advanced/08-Dynamic-Model-Loading-Unloading) | A manager that decides which models stay in memory based on available memory and workload. | [Watch](https://youtu.be/j6l1A1TEFRg) |
| 9 | [Intelligent Model Router](projects/3-Advanced/09-Intelligent-Model-Router) | A FastAPI service that sends each request to a local model sized for the task. | [Watch](https://youtu.be/8RIvBH5xfBs) |
| 10 | [Loom](projects/3-Advanced/10-Loom) | A local agent harness that plans, carries out and checks multi-step tasks. | [Watch](https://youtu.be/BGcqdfhbPDo) |
| 11 | [JAX GPU-Accelerated Monte Carlo](projects/3-Advanced/11-JAX-GPU-Accelerated-Monte-Carlo) | A pure-JAX Monte Carlo engine on ROCm, with risk commentary and narration from Lemonade. | [Video](projects/3-Advanced/11-JAX-GPU-Accelerated-Monte-Carlo/video/Advanced-jax-gpu-accelerated-monte-carlo-demo.mp4) |

## Getting started

1. Install [Lemonade Server](https://lemonade-server.ai) and start it. Most projects expect the OpenAI-compatible API at `http://localhost:13305/api/v1`.
2. Pick a project and follow its `README.md`.
3. Where a project ships a `.env.example`, copy it to `.env` and adjust the values for your machine.

Virtual environments, downloaded models, generated output and third-party checkouts (for example ComfyUI and llama.cpp) are not included. Each project's README explains how to set them up.
