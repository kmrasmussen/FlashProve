# Milestone 7 Research Prep: Agent Tool-Call Latency, Cloud GPU / API Economics & Falling-Token-Cost Feasibility Horizon

> [!IMPORTANT]
> **Executive Takeaway:** Combining real production agent telemetry (**TraceLab**, 4,300 sessions / 430K tool calls; **Georgia Tech/Intel**, up to 90.6% CPU tool latency; **OpenHands/SWE-bench**, 58–94 turns, 40–80% read-only calls) with our locked Milestone 3.3 / 4.5 Roofline numbers yields three decisive findings:
> 1. **End-to-End Agent Wall-Clock Overhead Is Already `< 2%` for Coding & Web Agents:** On a TraceLab-median coding agent (5.7 s LLM step + 2.0 s tool call, 10 turns, 2 irreversible barriers), overlapping read-only proving with tool execution plus M4.5 Barrier Batching reduces proving overhead to **+1.4%** (`Llama-3.1 8B 1×H100`), **+1.5%** (`Maverick 400B 8×H100 B=1`), and **+0.3%** (`Maverick 400B 8×H100 B=24 + Cross-Layer`). Even on heavy compile/web agents (10 s tools), `Llama-3.1 70B 1×H100` drops from `+18.2%` synchronous to **+3.6%** overlapped.
> 2. **Proving Cost vs. API Pricing Today:** At mid-market H100 rates (`\$4.00/GPU-hr`), VRAM-resident batched/barrier proving costs **\$4.11/M** (`8B`), **\$20.10/M** (`70B`), and **\$9.10/M** (`400B 8×H100 B=24 + Cross-Layer`) per newly proven token — a remarkably uniform **~23×** multiplier over same-model open-weights APIs, dropping to **~9×** (`\$3.50/M` effective on `400B`) with M4.5-4 Shared KV Prefix (`\$2.35/M` at RunPod Community `\$2.69/GPU-hr`). Crucially, `\$3.50/M` is **already `< 1×` of today's unverified frontier API price** (`\$3.60–\$5.40/M` blended).
> 3. **Feasibility Horizon (`< 1 s/turn` & `< 2×` Cost):** `Maverick 400B (8×H100)` is **already `< 1 s/turn` today** (`0.22–0.57 s/turn` B=1, `0.13 s/turn` B=24). For **single-GPU (`1×H100`)** frontier capability, `< 1 s/turn` arrives in **0.4–0.8 yr** (70B-class) to **0.8–1.6 yr** (400B-class) under 10×/yr to 3×/yr deflation. Fixed-capability proving falls below `\$3.60/M` (`< 2×` total vs. 2026 frontier API) without prefix caching in **0.4–0.8 yr** (`400B B=24`) and **0.8–1.6 yr** (`70B 1×H100`).

---

## 1. Pillar 1: Empirical Agent Tool-Call Latency Distributions

Real-world autonomous agents spend the majority of their wall-clock time waiting on LLM generation and external environment/CPU tool execution — not cryptographic verification.

### 1.1 Production Coding & Autonomous Agent Telemetry

| Study / Dataset | Scope & Workload | Turns / Steps per Trajectory | Tokens per Turn / Context | Tool-Call & Step Latency Distribution | Read-Only vs. Mutating / Irreversible Split |
|---|---|---|---|---|---|
| **TraceLab** (arXiv:2606.30560, 2026) | 4,300 production coding-agent sessions (Claude Code & Codex), ~350K LLM steps, 430K tool calls | Mean **8.8** autonomous steps & **10.8** tool calls per user request | Median prefix **115.6K–126.2K** tok; median fresh append **875** tok; median output **214** tok (~80% in / 20% out) | Positive tool latency: **p50 = 0.3 s**, **p90 = 13.6 s** (61% `<1 s` = 1% of tool time; `>60 s` = 85% of tool time). LLM step: **p50 = 5.7 s**, **p90 = 22.2 s**. Full request: **p50 = 38 s**, mean **4.3 min**, **p90 = 6.4 min** | Heavy-tailed shell/test/build calls dominate wall-clock; human think time between requests: p50 **1.4 min**, p90 **20.6 min** |
| **CPU-Centric Agentic AI** (arXiv:2511.00739, Georgia Tech & Intel, Nov 2025) | SWE-Agent, LangChain, Toolformer, ChemCrow, RAG pipelines | Multi-turn iterative GPU–CPU loops | Growing multi-turn context + tool outputs | CPU tool execution & orchestration consumes **up to 90.6%** of total end-to-end latency | Dominant CPU-side environment inspection, retrieval, and local test execution |
| **Open-SWE-Traces / OpenHands / SWE-bench** (2025–2026) | SWE-bench Verified / Lite / Marathon in Docker sandboxes | **58.2 turns** (thinking/reasoning mode) vs. **94.1 turns** (non-thinking); up to 100+ cap | **230–320** assistant tokens/turn; avg context **~27K** tokens, max **>131K** | Minutes per SWE-bench instance natively (sandbox boot + `pytest`/compile loops); distributed sandboxing gives 30×+ eval throughput | **40%–80%** read-only inspection (`cat`, `grep`, `glob`, diagnostics); smaller fraction local reversible edits; rare irreversible side effects (git push, prod deploy, `rm -rf`) |
| **PASTE** (arXiv:2603.18897, Mar 2026) | Coding & research agents (serial LLM–tool loop) | Multi-turn bash/compile/test & web loops | Standard agent trajectories | Speculatively overlapping tool execution with LLM generation cuts end-to-end task time by **43.5%–48.5%** and exposed tool latency by **1.8×** | Demonstrates high structural predictability & read-only/idempotent overlap opportunity |
| **Agent JIT Compilation** (arXiv:2605.21470, ICML 2026) | Reactive web-browsing agents (Browser-Use baseline) | Multi-step DOM / screenshot / CDP loops | Vision/DOM + action prompts | Reactive browser DOM/CDP tool execution + LLM sampling is up to **10.4×** slower than JIT-compiled parallel tool plans | High fraction of read-only navigation/DOM-inspection steps before form submit/checkout |

### 1.2 Empirical Tool-Category Latency Reference Tiers

Synthesizing TraceLab (arXiv:2606.30560) and published agent latency benchmarks across tool classes:

| Tool / Action Category | Typical Median (p50) | Typical Tail (p90–p95) | Primary Latency Driver | Safe to Overlap Proving? |
|---|---:|---:|---|---|
| **Database Queries** (SQL lookup, schema read) | `0.05 – 0.20 s` | `0.8 s` | Unindexed scans, connection-pool cold starts | **Yes** (read-only queries) |
| **External API Calls** (REST / GraphQL GET) | `0.20 – 0.80 s` | `2.0 s` | Network RTT, rate limits, JSON payloads | **Yes** (idempotent GETs) |
| **Bash / Local Dev Tools** (`grep`, linters, `pytest`, compile) | `0.50 – 2.00 s` | `5.0 – 13.6 s` (TraceLab p90) | Sandbox I/O, compilation, unit-test suites | **Yes** (sandboxed read/test) |
| **Web Browsing / Scraping** (headless browser / CDP) | `1.50 – 4.00 s` | `10.0+ s` | DOM rendering, network assets, page load | **Yes** (read-only navigation) |
| **Irreversible Side Effects** (payments, emails, git push, prod writes) | `0.20 – 2.00 s` | `2.0 – 5.0 s` | External commit / state mutation | **No — Must Gate Synchronously** |

> [!NOTE]
> **Direct Architectural Alignment with M4.5-1 (Irreversible-Barrier Batching):** Because **40%–80%** of coding-agent tool calls are read-only and **80%+** of turns precede an irreversible external commit, our M4.5-1 protocol (`eventDrivenBatch`) can run First-Chain proving (`rsEncode + merkleHash + sumcheck`) **in parallel with read-only tool execution**, deferring the Shared-Chain weight opening until an irreversible barrier turn $t^*$ — where Bob synchronously verifies the RLC-folded causal prefix before the irreversible action executes.

---

## 2. Pillar 2: Cloud GPU Rental Rates & Open/Frontier LLM API Pricing (2025–2026)

### 2.1 Cloud GPU Hourly Rental Rates

| GPU Configuration | RunPod (Community) | RunPod (Secure) | Lambda Labs (On-Demand) | Modal (Serverless) | AWS EC2 (`p5.48xlarge`) | GCP (`a3-highgpu-8g`) |
|---|---:|---:|---:|---:|---:|---:|
| **1× H100 80GB SXM5** | **\$2.69 / hr** | **\$3.99 – \$4.39 / hr** | **\$4.29 – \$4.59 / hr** | **\$4.29 / hr** (`\$0.001192/s`) | ~\$5.97 – \$6.88 / GPU-hr *(8-GPU amortized)* | \$11.06 / GPU-hr *(on-demand)*; \$4.80–\$6.50 *(spot)* |
| **8× H100 640GB SXM5 Node** | **\$21.52 / hr** | **\$31.92 – \$35.12 / hr** | **\$31.92 – \$36.72 / hr** | Scales per GPU-s | **\$47.75 – \$55.04 / hr** *(up to \$98.32 list)* | **\$88.49 / hr** (`us-central1`); **\$38.32–\$52.30** *(spot)* |
| **1× L40S 48GB** | **\$1.09 / hr** | **\$1.40 / hr** | N/A | **\$1.95 / hr** (`\$0.000542/s`) | N/A (G5/G6 tiers) | N/A |
| **1× RTX 4090 24GB** | **\$0.34 / hr** | **\$0.60 – \$0.89 / hr** | N/A | N/A | N/A | N/A |

*For our cost calculations in Section 4, we use **\$4.00 / GPU-hr** as the **Mid-Market Dedicated/Serverless Reference** (Lambda/RunPod Secure/Modal) and **\$2.69 / GPU-hr** as the **Low-Cost Spot/Community Reference** (RunPod Community).*

### 2.2 Open-Weights & Frontier LLM API Pricing (`\$/M` Tokens)

Using TraceLab's empirical fresh-token split (**80% input / 20% output**, matching 875 fresh append tokens vs. 214 output tokens per step) to compute **Blended API Cost** $= 0.8 \cdot P_{\text{in}} + 0.2 \cdot P_{\text{out}}$:

| Model | Provider(s) | Input (`\$/M`) | Cached Input (`\$/M`) | Output (`\$/M`) | Blended 80/20 (`\$/M`) |
|---|---|---:|---:|---:|---:|
| **Llama-3.1 8B Instruct** | DeepInfra / Together AI | \$0.02–\$0.06 / \$0.18 | — | \$0.02–\$0.06 / \$0.18–\$0.20 | **\$0.05** *(budget)* / **\$0.18** *(std)* |
| **Llama-3.1 / 3.3 70B Instruct** | DeepInfra / Together AI / Fireworks | \$0.10–\$0.35 / \$0.70–\$0.88 | — | \$0.32–\$0.40 / \$0.70–\$0.88 | **\$0.35** *(budget)* / **\$0.88** *(std)* |
| **Llama-4 Maverick 400B (17B active)** | DeepInfra / Fireworks / Together AI | \$0.15 / \$0.15–\$0.22 / \$0.27 | — | \$0.60 / \$0.60 / \$0.85 | **\$0.24** *(DeepInfra)* / **\$0.39** *(Together)* |
| **GPT-4o / GPT-4.1 / GPT-5 (Base)** | OpenAI | \$2.50 / \$2.00 / \$1.25 | \$1.25 / \$0.50 / \$0.125 | \$10.00 / \$8.00 / \$10.00 | **\$4.00 / \$3.20 / \$3.00** |
| **Claude Sonnet 4.x / 5.x** | Anthropic | \$3.00 / \$2.00 | \$0.30 / \$0.10–\$0.20 | \$15.00 / \$10.00 | **\$5.40 / \$3.60** |
| **Gemini 3.1 Pro (<200K)** | Google AI | \$2.00 | \$0.20 | \$12.00 | **\$4.00** |
| **Claude Opus 4.x / 5.5** | Anthropic | \$5.00 / \$4.00 | \$0.50 / \$0.20 | \$25.00 / \$20.00 | **\$9.00 / \$7.20** |

*Note: All three frontier providers (Anthropic, OpenAI, Google) offer **50% off** via Batch API and **90%+ off** cached prefix reads. For fixed-capability frontier comparisons in Section 4, we use **\$3.60/M blended** (the standard Sonnet/GPT-4.1/Gemini-Pro tier) as our conservative frontier baseline.*

---

## 3. Pillar 3: Capability-per-FLOP & Falling-Token-Cost Deflation Curves

Published empirical studies by **Epoch AI** quantify how fast the cost and compute required for a *fixed* level of intelligence decline:

1. **Inference Price Deflation for Fixed Capability (Cottier, Snodin, Owen & Adamczewski, Epoch AI):**
   - Across six standard benchmarks (**MMLU, GPQA Diamond, MATH-500, MATH Level 5, HumanEval, LMSys Chatbot Arena ELO**), the API price to achieve a fixed benchmark score has fallen by **9× to 900× per year**, with a **median of 50× per year**.
   - Example: The price to match GPT-4's PhD-level science performance on **GPQA Diamond** fell at **40× per year**.
   - Steepest declines occur immediately after a capability debuts at SOTA, moderating over time as architectural, quantization (FP8/INT4), MoE, and serving efficiencies saturate.
2. **Algorithmic Efficiency Doubling Time (Epoch AI, *"Algorithmic Progress in Language Models"*):**
   - The compute required to train a language model to a fixed loss/performance threshold has **halved every ~8 months** (95% CI: **5 to 14 months**), corresponding to a **~2.8×/year** pure software/algorithmic efficiency gain (independent of hardware Moore's Law / Hopper→Blackwell gains).
3. **Open-Weights Lag Behind Closed Frontier (Epoch AI Capabilities Index, ECI):**
   - Top open-weight models trail closed proprietary frontier models by only **3 to 4 months** on average (occasionally 6–7 months in narrow domains).
   - Combined with distillation and post-training improvements, **8B–70B open-weight models** routinely match or surpass prior-generation massive proprietary frontier models (e.g., early GPT-4) within 1–2 years — directly shrinking the parameter count and FLOPs that a verifiable prover must prove to deliver fixed frontier capability.

---

## 4. Synthesis: Proving Economics, Agent Wall-Clock Overhead & Feasibility Horizon

All proving timings below are anchored directly to our locked Lean `kv-cost-report` (`ProverConfig.m32FullZK`, $N = 10$ turns, $c = 128$ tokens/turn $\implies T = 1{,}280$ newly proven tokens/session; [CostReport.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3-3/kv-prove/KVProve/CostReport.lean)) and [m45_online_optimality_and_ideation.md](file:///home/kasper/.gemini/antigravity-cli/brain/d77676b0-3a2e-4f4f-ae92-b1b0522596e1/m45_online_optimality_and_ideation.md).

### 4.1 Proving Cost (`\$/M` Tokens) & Proving-to-Inference Multiplier Today (2026)

For a session consuming `Wall(s)` on `G` GPUs (`GPU-s = G × Wall(s)`), proving cost per 1M newly proven tokens is:
$$\text{Cost}_{\$/\text{M}} = \frac{\text{GPU-s}}{3600} \cdot R_{\$/\text{GPU-hr}} \cdot \frac{10^6}{1{,}280}$$
With **M4.5-4 Shared KV Prefix** ($T_0 = 2{,}048$-token system prompt amortized across sessions, $T_{\text{eff}} = 3{,}328$ total session tokens), effective proving cost per session token drops by $3{,}328 / 1{,}280 = 2.60\times$.

| Regime (`N=10, c=128`, `T=1,280` new tok) | GPUs | Wall / Session | GPU-s / Session | Proving `$/M` (`$4/hr` Mid) | Proving `$/M` (`$2.69/hr` Low) | Same-Model Multiplier (`$4/hr` vs Std API) | Effective `$/M` w/ 2K Shared Prefix (`$4/hr`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Llama-3.1 8B (`1×H100`, `B=1`, everyTurn)** | 1 | 5.45 s | 5.45 s | **\$4.73** | \$3.18 | 26.3× *(vs \$0.18)* | **\$1.82** |
| **Llama-3.1 8B (`1×H100`, `B=1`, M4.5 `m=1`)** | 1 | 4.77 s | 4.77 s | **\$4.14** | \$2.78 | 23.0× *(vs \$0.18)* | **\$1.59** |
| **Llama-3.1 8B (`1×H100`, `B=24`, everyTurn)** | 1 | 4.73 s | 4.73 s | **\$4.11** | \$2.76 | 22.8× *(vs \$0.18)* | **\$1.58** |
| **Llama-3.1 70B (`1×H100`, `B=1`, everyTurn)** | 1 | 28.62 s | 28.62 s | **\$24.84** | \$16.71 | 28.2× *(vs \$0.88)* | **\$9.56** |
| **Llama-3.1 70B (`1×H100`, `B=1`, M4.5 `m=1`)** | 1 | 23.49 s | 23.49 s | **\$20.39** | \$13.71 | 23.2× *(vs \$0.88)* | **\$7.84** |
| **Llama-3.1 70B (`1×H100`, `B=24`, everyTurn)** | 1 | 23.16 s | 23.16 s | **\$20.10** | \$13.52 | 22.8× *(vs \$0.88)* | **\$7.73** |
| **Maverick 400B (`1×H100`, `B=1`, everyTurn)** | 1 | 526.63 s | 526.63 s | **\$457.14** | \$307.43 | 1,172.2× *(vs \$0.39)* | \$175.82 |
| **Maverick 400B (`1×H100`, `B=1`, M4.5 `m=1`)** | 1 | 60.91 s | 60.91 s | **\$52.87** | \$35.56 | 135.6× *(vs \$0.39)* | \$20.34 |
| **Maverick 400B (`1×H100`, `B=24`, everyTurn)** | 1 | 30.72 s | 30.72 s | **\$26.67** | \$17.93 | 68.4× *(vs \$0.39)* | \$10.26 |
| **Maverick 400B (`8×H100`, `B=1`, everyTurn)** | 8 | 5.74 s | 45.92 s | **\$39.86** | \$26.81 | 102.2× *(vs \$0.39)* | \$15.33 |
| **Maverick 400B (`8×H100`, `B=1`, M4.5 `m=1`)** | 8 | 1.72 s | 13.76 s | **\$11.94** | \$8.03 | 30.6× *(vs \$0.39)* | **\$4.59** |
| **Maverick 400B (`8×H100`, `B=24`, everyTurn)** | 8 | 1.46 s | 11.68 s | **\$10.14** | \$6.82 | 26.0× *(vs \$0.39)* | **\$3.90** |
| **Maverick 400B (`8×H100`, `B=24` + M4.5 XLayer)** | 8 | **1.31 s** | **10.48 s** | **\$9.10** | **\$6.12** | **23.3×** *(vs \$0.39)* | **\$3.50** *(**\$2.35** low)* |

> [!TIP]
> **Structural Finding:** Across all three model scales (`8B`, `70B`, `400B MoE`), once weights fit in VRAM and weight openings are amortized via batching (`B=24`) or M4.5 barrier batching (`m=1`), the **same-model proving-to-inference multiplier converges to a tight `~23×` band** (`22.8×` on 8B, `22.8×` on 70B, `23.3×` on 400B), and drops to **`~9×` (`~6×` on spot H100)** with M4.5-4 Shared KV Prefix!

---

### 4.2 True End-to-End Agent Wall-Clock Overhead (%) — Overlapped Read-Only vs. Synchronous Irreversible Gating

We evaluate three empirical 10-turn agent profiles ($N = 10, c = 128$, with **8 read-only/reversible turns** and **$m = 2$ irreversible barrier turns**, matching the empirical 40%–80% read-only range):
- **Fast DB / API Agent:** `1.5 s` LLM step + `0.5 s` tool call $\implies$ **20.0 s** unverified baseline.
- **Typical Coding Agent (TraceLab Median):** `5.7 s` LLM step (TraceLab p50) + `2.0 s` bash/edit/test tool $\implies$ **77.0 s** unverified baseline.
- **Heavy Compile / Test / Web-Browse Agent:** `5.7 s` LLM step + `10.0 s` compile/test/browser tool (below TraceLab p90 of 13.6 s) $\implies$ **157.0 s** unverified baseline.

Under **Overlapped Read-Only + M4.5 Barrier Gating**:
- On the **8 read-only turns**, First-Chain proving ($t_{\text{first}}$: `0.47 s` on 8B, `2.29 s` on 70B, `0.13 s` on 400B `8×H100 B=1`, `0.11 s` on 400B `8×H100 B=24+XL`) runs in parallel with tool execution $t_{\text{tool}}$, exposing only $\max(0, t_{\text{first}} - t_{\text{tool}})$ per turn.
- On the **2 irreversible barrier turns**, the prover synchronously finishes $t_{\text{first}} + t_{\text{weightOpen}}$ before the irreversible side effect fires.

| Agent Workload (10-Turn Baseline) | Model / Regime | Synchronous Every-Turn Overhead | Overlapped Read-Only + M4.5 (`m=2`) Overhead | Breakdown (Read-Only Exposed + Barrier Gate) |
|---|---|---:|---:|---|
| **Fast DB / API Agent** (`20.0 s` baseline; `0.5 s` tools) | Llama-3.1 8B (`1×H100 B=1`) | +5.45 s (+27.2%) | **+1.09 s (+5.4%)** | `0.00 s` RO + `1.09 s` Gate |
| | Llama-3.1 70B (`1×H100 B=1`) | +28.62 s (+143.1%) | **+20.06 s (+100.3%)** | `14.34 s` RO + `5.72 s` Gate |
| | Maverick 400B (`8×H100 B=1`) | +5.74 s (+28.7%) | **+1.15 s (+5.7%)** | `0.00 s` RO + `1.15 s` Gate |
| | Maverick 400B (`8×H100 B=24+XL`) | +1.31 s (+6.5%) | **+0.26 s (+1.3%)** | `0.00 s` RO + `0.26 s` Gate |
| **Coding Agent (TraceLab Median)** (`77.0 s` baseline; `2.0 s` tools) | Llama-3.1 8B (`1×H100 B=1`) | +5.45 s (+7.1%) | **+1.09 s (+1.4%)** | `0.00 s` RO + `1.09 s` Gate |
| | Llama-3.1 70B (`1×H100 B=1`) | +28.62 s (+37.2%) | **+8.06 s (+10.5%)** | `2.34 s` RO + `5.72 s` Gate |
| | Maverick 400B (`8×H100 B=1`) | +5.74 s (+7.5%) | **+1.15 s (+1.5%)** | `0.00 s` RO + `1.15 s` Gate |
| | Maverick 400B (`8×H100 B=24+XL`) | +1.31 s (+1.7%) | **+0.26 s (+0.3%)** | `0.00 s` RO + `0.26 s` Gate |
| **Compile / Test / Web Agent** (`157.0 s` baseline; `10.0 s` tools) | Llama-3.1 8B (`1×H100 B=1`) | +5.45 s (+3.5%) | **+1.09 s (+0.7%)** | `0.00 s` RO + `1.09 s` Gate |
| | Llama-3.1 70B (`1×H100 B=1`) | +28.62 s (+18.2%) | **+5.72 s (+3.6%)** | `0.00 s` RO + `5.72 s` Gate |
| | Maverick 400B (`8×H100 B=1`) | +5.74 s (+3.7%) | **+1.15 s (+0.7%)** | `0.00 s` RO + `1.15 s` Gate |
| | Maverick 400B (`8×H100 B=24+XL`) | +1.31 s (+0.8%) | **+0.26 s (+0.2%)** | `0.00 s` RO + `0.26 s` Gate |

> [!IMPORTANT]
> **Latency Verdict:** For realistic coding, compile/test, and web-browsing agents, **read-only tool overlap completely hides 100% of First-Chain proving latency** on `8B` and `400B (8×H100)`, leaving only the 2 irreversible barrier gates (`+0.2%` to `+1.5%` total wall-clock overhead).

---

### 4.3 Sensitivity-Bounded Feasibility Horizon Projection

To maintain strict economic rigor, we separate **Fixed-Capability Deflation** (how fast proving *2026-level frontier capability* drops below latency and dollar targets as smaller models reach today's frontier) from the **Same-Model Multiplier**:

| Milestone Target (at Fixed 2026-Frontier Capability) | Current Status (2026) | Conservative (`3×/yr` ≈ Epoch Algorithmic Floor) | Median (`5×/yr`) | Epoch-AI Conservative Floor (`10×/yr` vs. 50×/yr median) |
|---|---|---|---|---|
| **`< 1.0 s/turn` Added Latency — `8× H100` (`400B` MoE)** | **ACHIEVED TODAY** (`0.22–0.57 s/turn` B=1; `0.13 s/turn` B=24) | **0.0 yr (Now)** | **0.0 yr (Now)** | **0.0 yr (Now)** |
| **`< 1.0 s/turn` Added Latency — `1× H100` (70B-class cap.)** | `2.35 s/turn` (`70B M4.5 m=1`, needs `2.35×` FLOP drop) | **0.78 yr** (~9 mo) | **0.53 yr** (~6 mo) | **0.37 yr** (~4 mo) |
| **`< 1.0 s/turn` Added Latency — `1× H100` (400B-class cap.)** | `6.09 s/turn` (`400B 1×H100 M4.5 m=1`, needs `6.09×` drop) | **1.64 yr** (~20 mo) | **1.12 yr** (~13 mo) | **0.78 yr** (~9 mo) |
| **`< \$3.60/M` Proving (`< 2×` Total vs. 2026 Frontier API) — `400B 8×H100 B=24` w/ Shared Prefix** | **ACHIEVED TODAY** (`\$3.50/M` mid / `\$2.35/M` low) | **0.0 yr (Now)** | **0.0 yr (Now)** | **0.0 yr (Now)** |
| **`< \$3.60/M` Proving (`< 2×` Total vs. 2026 Frontier API) — `400B 8×H100 B=24` (No Prefix)** | `\$9.10/M` (needs `2.53×` drop) | **0.84 yr** (~10 mo) | **0.58 yr** (~7 mo) | **0.40 yr** (~5 mo) |
| **`< \$3.60/M` Proving (`< 2×` Total vs. 2026 Frontier API) — `70B 1×H100 B=1`** | `\$20.39/M` (needs `5.66×` drop) | **1.58 yr** (~19 mo) | **1.08 yr** (~13 mo) | **0.75 yr** (~9 mo) |
| **8B-Class (`0.48 s/turn`, `\$4.14/M` on `1×H100`) Reaches 70B Capability (`8.75×` compression)** | `8B` is already `< 0.5 s/turn` & `\$1.59/M` w/ prefix | **1.97 yr** (~24 mo) | **1.35 yr** (~16 mo) | **0.94 yr** (~11 mo) |

> [!WARNING]
> **Critical Distinction — Fixed-Capability vs. Same-Model Multiplier (`< 2×`):**
> - **Fixed-Capability Deflation** (`3×–10×/yr`) guarantees that within **< 1–2 years**, *cryptographically verified* inference at today's frontier capability will cost **less than today's unverified frontier API (`\$3.60/M`)** and add **`< 1 s/turn`** on a single GPU.
> - **Same-Model Multiplier (`~23×` raw, `~9×` with shared prefix, `~6×` on spot H100):** Capability-per-FLOP deflation shrinks *both* the unverified and verified model equally for a *moving* frontier, so it does **not** automatically shrink the same-model ratio. Closing the remaining **`6×–9×` → `< 2×`** same-model gap requires **prover-side specialization**: (i) next-gen GPU memory/compute (Blackwell B200 ~2.5×), (ii) fused integer-field NTT/BLAKE2b/Sumcheck CUDA kernels, and (iii) hardware-accelerated hash/NTT units (FPGA/ASIC), where verifiable inference approaches `< 2×` raw inference cost even at the *moving* frontier.

---

## 5. Sources & Citations

1. **TraceLab:** *TraceLab: Characterizing Coding Agent Workloads for LLM Serving* (arXiv:2606.30560, June 2026) — 4,300 coding-agent sessions (Claude Code & Codex), ~350K LLM steps, 430K tool calls; p50/p90 tool & LLM step latencies, prefix/append/output token distributions.
2. **CPU-Centric Agentic AI:** *Towards Understanding, Analyzing, and Optimizing Agentic AI Execution: A CPU-Centric Perspective* (arXiv:2511.00739, Georgia Tech & Intel, Nov 2025) — CPU tool-processing latency up to 90.6% of total end-to-end latency on SWE-Agent / LangChain.
3. **PASTE:** *PASTE: Parallelizing Tool Execution and LLM Generation for Low-Latency Agent Serving* (arXiv:2603.18897, Mar 2026) — 43.5%–48.5% task completion time reduction, 1.8× exposed tool latency cut.
4. **Agent JIT Compilation:** *Agent JIT Compilation for Latency-Optimizing Web Agent Planning and Scheduling* (arXiv:2605.21470, ICML 2026) — web-browsing agent latency breakdown & 10.4× speedup over Browser-Use.
5. **Open-SWE-Traces / OpenHands / SWE-bench:** Empirical trajectory analyses (58.2 thinking vs. 94.1 non-thinking turns, 230–320 assistant tokens/turn, ~27K–131K context lengths, 40%–80% read-only tool call share).
6. **Cloud GPU Rate Cards (2025–2026):** RunPod (Community & Secure Cloud), Lambda Labs, Modal serverless per-second pricing, AWS EC2 `p5.48xlarge`, Google Cloud `a3-highgpu-8g`.
7. **LLM API Rate Cards (2025–2026):** DeepInfra, Together AI, Fireworks AI (`Llama-3.1 8B/70B`, `Llama-4 Maverick 400B`); OpenAI (`GPT-4o / 4.1 / 5`), Anthropic (`Claude Sonnet / Opus / Haiku`), Google AI (`Gemini Pro / Flash`).
8. **Epoch AI Deflation & Efficiency Studies:**
   - Cottier, Snodin, Owen, Adamczewski (Epoch AI), *"LLM inference prices have fallen rapidly but unequally across tasks"* (9×–900×/yr, median 50×/yr, GPQA Diamond 40×/yr).
   - Epoch AI, *"Algorithmic Progress in Language Models"* (compute halving time ~8 months, 95% CI 5–14 months).
   - Epoch AI Capabilities Index (ECI) (3–4 month average open-weights lag behind closed frontier).
9. **Internal Locked Benchmarks:** [CostReport.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3-3/kv-prove/KVProve/CostReport.lean) (`ProverConfig.m32FullZK` Roofline) and [m45_online_optimality_and_ideation.md](file:///home/kasper/.gemini/antigravity-cli/brain/d77676b0-3a2e-4f4f-ae92-b1b0522596e1/m45_online_optimality_and_ideation.md).
