# AMAVKUB — Containerized Kubernetes Deployment of AMAV

> AMAV (Adversarial Multi-Agent Validation) runs four independent LLMs through a structured debate loop — a Proposer drafts, two Critics evaluate in parallel, an Arbiter rules on consensus. This repo packages that system as a Docker container and deploys it as a Kubernetes batch Job, with a production-hardening pass to handle real upstream API failures gracefully.

---

## What this is

AMAVKUB is a containerized, Kubernetes-orchestrated deployment of the AMAV multi-agent debate system. It takes the original AMAV codebase and adds:

- A **Dockerfile** packaging the app and its dependencies into a runnable image
- A **Kubernetes Job manifest** (not a Deployment — AMAV is a one-shot batch task, not a long-running service)
- **Secret/ConfigMap separation** for the five required API credentials versus tunable runtime parameters
- **Retry-with-exponential-backoff logic** (via `tenacity`) added to both LLM-calling paths, closing a real gap discovered during deployment testing where a single transient upstream error (HTTP 429/5xx) would crash the entire debate mid-run

## Architecture
Task input
│
▼
┌─────────────┐
│  Evidence    │  Tavily web search for grounding context
└──────┬───────┘
▼
┌─────────────┐
│  Proposer    │  Gemini 2.5 Flash — drafts the first answer
└──────┬───────┘
▼
┌──────────────┬──────────────┐
│  Critic A     │  Critic B     │  Run in parallel, fully independent
│  (Groq/Llama) │ (OpenRouter)  │
└──────┬───────┴──────┬────────┘
▼              ▼
└──────┬───────┘
▼
┌─────────────┐
│  Arbiter     │  GitHub Models/GPT-4o-mini — rules on consensus
└──────┬───────┘
▼
Consensus reached? ──No──▶ Revise & loop (max 2 rounds)
│
Yes
▼
Final answer

Four independent providers (Google, Groq, OpenRouter, GitHub Models) are used deliberately — the goal is genuine model diversity, so that no single provider's blind spots or failure modes dominate the outcome.

## Why a Job, not a Deployment

AMAV is invoked with a single task argument, runs its debate loop, writes a report, and exits — it has no HTTP server, no port to expose, no reason to stay alive after finishing. A Kubernetes `Deployment` assumes the opposite (a long-running process Kubernetes should restart if it exits), which would cause AMAV to loop endlessly on every successful completion. A `Job` is the correct primitive for one-shot batch workloads: it runs to completion once, doesn't restart on success, and cleans itself up automatically (`ttlSecondsAfterFinished`).

## Production hardening: the retry fix

During initial Kubernetes deployment, the Job failed repeatedly against real upstream conditions that don't show up in casual local testing:

- A deprecated free-tier model returning HTTP 404
- Free-tier rate limiting (HTTP 429) on a specific OpenRouter backend
- A transient HTTP 503 from Google's Gemini API

The root cause wasn't the container or the cluster — both were verified independently working — it was that **neither LLM-calling path in the original codebase had any retry logic**, so any single transient error crashed the entire pipeline immediately. The fix adds a `tenacity`-based retry decorator (3 attempts, exponential backoff, retrying only on 429/5xx — not on 4xx client errors, which won't resolve by retrying) to:

- `agents/proposer.py` — the standalone Gemini caller
- `agents/_openai_compat.py` — the shared caller used by Critic A, Critic B, and the Arbiter

This is a meaningful resilience improvement: a debate that previously had a real chance of failing on any single transient blip from any of four external providers can now absorb those blips and complete successfully.

## Project structure
.
├── Dockerfile                   ← Container build definition
├── .dockerignore                 ← Build context exclusions
├── amav-job.yaml                 ← Kubernetes Job manifest
├── main.py                       ← CLI entrypoint
├── requirements.txt
├── agents/
│   ├── proposer.py                ← Gemini caller (retry-protected)
│   ├── critic_a.py                ← Groq/Llama-3.3 critic
│   ├── critic_b.py                ← OpenRouter critic
│   ├── arbiter.py                 ← GitHub Models/GPT-4o-mini arbiter
│   └── _openai_compat.py          ← Shared OpenAI-compatible caller (retry-protected)
├── core/
│   ├── config.py                  ← Environment-driven configuration
│   ├── orchestrator.py            ← Debate loop logic
│   ├── models.py                  ← Pydantic data models
│   └── logger.py
├── tools/
│   └── evidence.py                ← Tavily search integration
└── outputs/                       ← Generated reports (gitignored content, folder tracked)

## Required environment variables

Five API keys are required and read via `os.environ[...]` (the app will fail fast on startup if any are missing):

| Variable | Provider |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio |
| `GROQ_API_KEY` | Groq |
| `OPENROUTER_API_KEY` | OpenRouter |
| `GITHUB_TOKEN` | GitHub Models |
| `TAVILY_API_KEY` | Tavily |

Optional, with sane defaults:

| Variable | Default |
|---|---|
| `GEMINI_MODEL` | `gemini-2.5-flash` |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` |
| `OPENROUTER_MODEL` | `deepseek/deepseek-chat-v3-0324:free` |
| `GITHUB_MODEL` | `openai/gpt-4o-mini` |
| `MAX_DEBATE_ROUNDS` | `2` |
| `MIN_CONSENSUS_SCORE` | `0.75` |
| `LOG_LEVEL` | `INFO` |

**Note on `OPENROUTER_MODEL`:** the default free-tier model slug above may become unavailable over time, as free-tier offerings on aggregator platforms like OpenRouter change without much notice. If the Job fails with an HTTP 404 referencing this model, check OpenRouter's current free model catalog (`GET https://openrouter.ai/api/v1/models`) and override via the ConfigMap.

## Running locally with Docker

```bash
docker build -t amav:latest .

docker run --rm \
  -e GEMINI_API_KEY=your_key \
  -e GROQ_API_KEY=your_key \
  -e OPENROUTER_API_KEY=your_key \
  -e GITHUB_TOKEN=your_key \
  -e TAVILY_API_KEY=your_key \
  amav:latest "Your task here"
```

## Deploying to Kubernetes (minikube example)

```bash
# Start a local cluster
minikube start --driver=docker

# Build the image directly into minikube's Docker daemon
eval $(minikube docker-env)
docker build -t amav:latest .

# Create the Secret (replace with real values — never commit these)
kubectl create secret generic amav-secrets \
  --from-literal=GEMINI_API_KEY='...' \
  --from-literal=GROQ_API_KEY='...' \
  --from-literal=OPENROUTER_API_KEY='...' \
  --from-literal=GITHUB_TOKEN='...' \
  --from-literal=TAVILY_API_KEY='...'

# Create the ConfigMap for tunable, non-sensitive parameters
kubectl create configmap amav-config \
  --from-literal=MAX_DEBATE_ROUNDS=2 \
  --from-literal=MIN_CONSENSUS_SCORE=0.75 \
  --from-literal=LOG_LEVEL=INFO

# Run the Job
kubectl apply -f amav-job.yaml
kubectl get pods -w
kubectl logs -l app=amav
```

## License

See the original [AMAV project](https://github.com/vinaykumarchowdary18/-Adversarial-Multi-Agent-Validation) for licensing details. This repository is a derivative deployment configuration built on that codebase.
