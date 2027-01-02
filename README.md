<p align="center">
  <img src="docs/spool.svg" width="235" alt="Spool">
</p>

# Spool

[Spool](#getting-started) is open-source Rust middleware for running AI agent swarms. Define a task in Python and switch protocols in YAML to study how communication affects the answer.

- [x] Bring your own question, evidence, tools and evaluator. [Task guide](#write-your-own-task)
- [x] Compare Peer-to-peer, Hierarchical, Debate, Recursive and Committee. [Protocols](#supported-protocols)
- [x] Control who can send messages and read shared boards. [Permissions](docs/protocols.md#configure-communication)
- [x] Connect [Codex](docs/clients.md#connect-codex), OpenCode, Pi, Hermes or OpenClaw over MCP. [Client setup](#connect-opencode-pi-hermes-or-openclaw)
- [x] Mix vLLM, llama.cpp and other OpenAI-compatible servers in one swarm. [Inference backends](#supported-inference-backends)
- [x] Run locally, on Vast.ai or on Hugging Face Jobs. [Compute options](#local-or-remote-gpu)
- [x] Ask a swarm about a live Polymarket contract and inspect the votes. [Chat](#chat-with-a-swarm)
- [x] Run 109,000 agents on one machine with eight H200s. [Results](#one-question-for-109000-agents)

![Spool Chat with an NVIDIA earnings question and five communication protocols](docs/chat.png)

[Get started](#getting-started) · [Watch the 20-second demo](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4) · [Compare GPU benchmarks](#how-many-agents-can-run-in-one-swarm)

## Documentation

### Getting Started

Run a checkout failure investigation on Linux with Python 3.12+, stable Rust and a C compiler. The first run needs **no GPU, model download or API key**.

```sh
git clone https://github.com/matt-quant-heads-io/spool.git
cd spool
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cargo build --locked
python -m examples.incident --offline
```

Look for `Agents: 7` and `Correct: True`. The [example](examples/incident.py) uses scripted model replies. The agents call a log reader and exchange reports through the Rust router. The lead submits a diagnosis for grading.

Try the [same investigation](examples/compose.py) with two different protocols. These offline runs let you see who votes under each set of rules.

```sh
python -m examples.compose --offline
python -m examples.compose --offline --recursive
```

For local inference on a Linux x86-64 CPU, run `python scripts/local_model.py` once, then omit `--offline`. Spool starts llama.cpp for you. A CPU run can take several minutes. If you already have a model server, [choose its backend](#supported-inference-backends).

[Python guide](docs/tasks.md) · [YAML reference](docs/protocols.md) · [Run the UI](#chat-with-a-swarm) · [Create a protocol](#build-a-communication-protocol)

## Community & Support

Anyone can contribute. Spool is available under the [MIT license](LICENSE).

- [Open an issue](https://github.com/matt-quant-heads-io/spool/issues) to report a bug or propose an experiment.
- [Read the contribution guide](CONTRIBUTING.md) to run the tests and submit a pull request.
- [Compare protocols](docs/roadmap.md) using a fixed question and compute budget.

## How it works

**Can one agent with the right evidence change a swarm’s mind?** Give one researcher a different [observation](docs/tasks.md#3-add-tools-and-an-evaluator), keep the question fixed and compare the votes under different protocols.

Python runs the agents and their tools. Rust enforces messaging permissions, routes model calls and records deliveries. The Python host checks the final votes against the log before it calls your evaluator.

```mermaid
flowchart LR
    T["Task"] --> S["Swarm"]
    S --> A["Python agents"]
    A <--> H["Harness tools"]
    A <--> R["Rust router"]
    R <--> B["Inboxes and boards"]
    R <--> M["Inference servers"]
    R --> L["Message log"]
    L --> V["Verify votes"]
```

| Component | What you control |
| --- | --- |
| [`Task`](docs/tasks.md) | The question, evidence, allowed answers and grading rule |
| [`Harness`](#extend-a-harness) | The tools and data each researcher can access |
| [Protocol](#supported-protocols) | Roles, prompts, communication rules and who votes |
| [Compute](docs/tasks.md#choose-a-harness-and-compute) | Where each model runs and which [inference backend](#supported-inference-backends) it uses |
| [`Swarm`](examples/compose.py) | The protocol, harness, models, population and compute for one run |

<details>
<summary>File structure</summary>

```text
spool/
├── src/          Rust router, delivery rules and inference gateway
├── spool/        Python tasks, harnesses, protocols and compute connectors
├── swarm.yaml    Roles, prompts, model assignments and communication rules
├── examples/     Incident investigation, NVIDIA replay and Relay protocol
├── web/          Chat and dashboard
├── bench/        Market snapshots and GPU measurements
├── scripts/      Model setup, MCP launcher, jobs and benchmarks
├── tests/        Protocol, integration and regression tests
├── docs/         Guides and experiment notes
└── media/        Demo film and rendering instructions
```

</details>

### Write your own task

Save this as `my_task.py` in the repository root. After [installing the local model](#getting-started), run `python my_task.py`.

```python
import asyncio

from spool import Debate, Harness, Local, Swarm, Task, tool


class ServiceLogs(Harness):
    @tool
    async def read_log(self):
        return "DNS and TLS passed. Postgres rejected new connections at 100/100."


class ResearchTask(Task):
    question = "Why did checkout start returning 503 errors?"
    evidence = "The errors began when checkout scaled from 4 to 12 replicas."
    choices = ("database limit", "DNS failure", "expired certificate")
    required_tools = ("read_log",)

    async def evaluate(self, answer):
        return answer == "database limit"


swarm = Swarm(
    agents=2,
    protocol=Debate(rounds=1),
    harness=ServiceLogs,
    model="Qwen/Qwen3.5-2B",
    compute=Local(),
)
result = asyncio.run(swarm.run(ResearchTask()))
print(result.answers)
print(result.answer, result.evaluation)
```

Each debater reads the log and challenges the other’s diagnosis. `result.answers` maps voter IDs to their answers. Spool picks the most common answer, breaks ties by voter ID and passes the result to `evaluate`. You can [change the voting rule](docs/tasks.md#4-choose-who-answers) or omit `choices` for free text.

To let a lead agent recruit a specialist, import `Recursive` and replace `Debate(rounds=1)` with `Recursive()`. Keep the task, tools and evaluator unchanged.

To [keep the message log](docs/tasks.md#5-keep-a-run), pass a new directory with `swarm.run(ResearchTask(), output="runs/checkout-01")`. By default Spool removes temporary files when the run ends.

### Supported protocols

All five work with custom Python tasks and the [Polymarket example](examples/nvda.py). The table shows the defaults in [swarm.yaml](swarm.yaml).

| Protocol | How agents work | Whose answer counts |
| --- | --- | --- |
| [**Peer-to-peer**](docs/protocols.md#peer-to-peer) | 16 agents share findings in groups of eight and message peers across groups. | All 16 peers |
| [**Hierarchical**](docs/protocols.md#hierarchical) | A 9B orchestrator briefs two 2B managers who supervise eight 0.6B workers. | The orchestrator |
| [**Debate**](docs/protocols.md#debate) | Two teams of four challenge and rebut each other's claims, then answer independently. | All eight debaters |
| [**Recursive**](docs/protocols.md#recursive) | A lead asks specialists for help when uncertain. Specialists can delegate again, up to seven agents in total. | The lead |
| [**Committee**](docs/protocols.md#committee) | Nine members work in three groups. Each delegate submits one conclusion to a judge. | The judge |

Use the YAML defaults or override individual settings in Python, for example `PeerToPeer(direct_messages=False)` or `Hierarchical(managers=3)`. [Compare answers on three tasks](docs/task-runs.md) or [configure roles and permissions](docs/protocols.md).

### Supported inference backends

Spool can [start llama.cpp locally](#getting-started) or connect to a running server. For an existing server, set `VLLM_BASE_URL` to its trusted `/v1` endpoint and choose the request format with `SPOOL_BACKEND`.

| Server | `SPOOL_BACKEND` | When to use it |
| --- | --- | --- |
| [vLLM](#local-or-remote-gpu) | `vllm` (default) | Your server supports vLLM’s `structured_outputs` for regex and JSON Schema. |
| [llama.cpp](docs/tasks.md#1-run-the-example) | `llama` | You run `llama-server` yourself. In Python, `Local()` starts it and selects this backend automatically. |
| OpenAI-compatible Chat Completions | `openai` | Your server accepts strict JSON Schema via `response_format`. Spool omits `seed` and `chat_template_kwargs`. |

If llama.cpp serves `Qwen/Qwen3.5-2B` on port 8080, try the checkout investigation with up to three agents. The lead can finish alone or recruit specialists.

```sh
VLLM_BASE_URL=http://127.0.0.1:8080/v1 SPOOL_BACKEND=llama \
  python -m examples.incident --agents 3
```

Use [`scripts.probe_server`](docs/protocols.md#check-a-server-before-a-run) to check JSON Schema support before a run. The [Strata walkthrough](docs/strata.md) shows a single-agent example using `openai`.

<details>
<summary>Mix vLLM and llama.cpp in a hierarchical swarm</summary>

Serve the 9B orchestrator and 2B managers on vLLM and the 0.6B workers on llama.cpp. Use the model IDs in [swarm.yaml](swarm.yaml). Adjust the ports below, launch Chat and select **Hierarchical**.

```sh
export VLLM_BASE_URL=http://127.0.0.1:18400/v1  # 2B managers
export SPOOL_BACKEND=vllm
export SPOOL_ORCHESTRATOR_URL=http://127.0.0.1:18401/v1
export SPOOL_WORKER_URL=http://127.0.0.1:18402/v1
export SPOOL_WORKER_BACKEND=llama
export SPOOL_IN_FLIGHT=3
python -m spool
```

Roles that share a model ID must use the same server pool and backend. See [role settings for Chat and MCP](docs/protocols.md#serve-the-models) or [per-model routing in Python](docs/tasks.md#model-selection-and-routing).

</details>

### Extend a harness

A `Harness` gives each researcher its own tools and a host-assigned ID. Add an async `@tool` to share it across tasks. Use [`for_task`](docs/tasks.md#choose-a-harness-and-compute) to load shared data once.

For a custom agent loop, subclass `PolymarketHarness` and use `swarm()` directly. Run `python -m examples.earnings` to see [one agent reply privately to the author of a board post](examples/earnings.py). This example uses recorded data and needs no model.

<details>
<summary>Read the bid-ask spread, post it to a board and send a private message</summary>

```python
import asyncio
from pathlib import Path

from spool import PolymarketHarness, swarm, tool
from spool.data import Replay


class EarningsHarness(PolymarketHarness):
    @tool
    async def get_spread(self):
        """Return the YES bid-ask spread in cents."""
        quote = await self.get_market_price()
        return round(100 * (quote["ask"] - quote["bid"]), 2)


async def main():
    data = Replay(Path("examples/nvda.json"))
    async with swarm(
        ["iris", "atlas", "delta"],
        harness=EarningsHarness,
        market=data.market,
        data=data,
    ) as agents:
        iris, atlas = agents["iris"], agents["atlas"]
        spread = await iris.call("get_spread")
        await iris.call("send_message", board="research", message=f"Spread is {spread:g}¢")
        await atlas.call("send_message", recipient_ids=["iris", "delta"], message="Check depth")
        print(await atlas.call("read_message_boards", board="research"))
        print(await iris.call("read_inbox"))


asyncio.run(main())
```

</details>

### Build a communication protocol

Start with [Relay](spool/relay.py). Two scouts each send a private report to one reviewer. Only the reviewers vote.

1. Define role prompts, models and permissions in [examples/relay.yaml](examples/relay.yaml).
2. Set delivery rules in `RelayNetwork.policy()` and order the turns in `Relay.execute()`.
3. Check the voters in `RelayProtocol.results()`. Register your protocol in [`PROTOCOLS`](spool/runner.py) and add it under `chat` in YAML.

Run `python -m unittest discover -s tests -p test_relay.py -v` offline. The [protocol tutorial](docs/protocols.md#extend-the-protocol) shows how to switch from private reports to shared boards, test blocked sends and add the protocol to Chat.

### Chat with a swarm

Chat accepts your own question and evidence or a Polymarket contract. To run all five protocols on a Linux x86-64 CPU, [complete setup](#getting-started), then download the local models (about 7.4 GB) and start Spool.

```sh
python scripts/local_model.py --hierarchical
python -m spool
```

Open [Chat](http://127.0.0.1:3000), pick a stock contract, choose a protocol and send a question. Spool shares one live snapshot with the agents. They can read your notes and check the order book, price and history. They cannot browse the web or place orders.

Set `chat.default_protocol` in [swarm.yaml](swarm.yaml) to `peer_to_peer`, `hierarchical`, `debate`, `recursive` or `committee`. Set `chat.allow_protocol_switch` to `false` to lock the choice, then restart Spool. Keep the single-user server on loopback because it has no authentication.

[Explore the dashboard](docs/guide.md#start-the-demo) · [Review a run](docs/research.md) · [Connect your own UI](#use-your-own-ui)

#### Use your own UI

With Spool running, call `GET /api/markets` to pick a contract, `POST /api/research` to start a run and `GET /api/research` to follow it. See the [API guide](docs/protocols.md#use-the-chat-api) for saved results and board search.

<details>
<summary>Submit the first available market from Python and print the verified votes</summary>

Run this in a second terminal with the virtual environment active. This starts inference on your configured models.

```python
import time
import httpx

with httpx.Client(base_url="http://127.0.0.1:3000/api/", timeout=60) as api:
    markets = api.get("markets").raise_for_status().json()
    if not markets:
        raise RuntimeError("No eligible markets are open")
    market = markets[0]
    payload = {"question": market["question"], "link": market["url"]}
    run = api.post("research", json=payload).raise_for_status().json()
    run_id = run["id"]
    while run["stage"] not in {"complete", "failed"}:
        time.sleep(1)
        run = api.get("research").raise_for_status().json()["run"]
        if not run or run["id"] != run_id:
            raise RuntimeError(f"Check history for run {run_id}")
    if run["stage"] == "failed":
        raise RuntimeError(run["error"])
    print(f"{run['stats']['count']} verified votes · {run['stats']['mean']:g}% YES")
```

</details>

### Connect OpenCode, Pi, Hermes or OpenClaw

Use the [Model Context Protocol bridge](docs/clients.md) to give an existing client an inbox, message boards and market tools. With `--protocols` the client can also ask a separate swarm to research a question. Set up [local models](#chat-with-a-swarm) or [connect a model server](#supported-inference-backends) first.

```sh
python -m pip install -r requirements-mcp.txt
python -m spool.bridge --protocols
```

The default bridge replays a [recorded market](examples/nvda.json). Add `--live` for fresh data while the contract is open. Omit `--protocols` to use only the messaging and market tools.

For **Codex**, [start the bridge with a Codex identity](docs/clients.md#connect-codex). The default list of clients does not include `codex`.

<details>
<summary>Configure OpenCode, Pi, Hermes Agent or OpenClaw</summary>

Use a second terminal in the same checkout. Replace `/absolute/path/spool` with the output of `pwd`, merge the entries into your existing configuration and reconnect the client.

**[OpenCode](https://opencode.ai/docs/mcp-servers/)** · Add a local server in `opencode.json`.

```json
{
  "mcp": {
    "servers": {
      "spool": {
        "type": "local",
        "command": ["/absolute/path/spool/scripts/spool-mcp", "opencode"]
      }
    }
  }
}
```

**[Pi](https://github.com/earendil-works/pi)** · Register the tools directly with Pi's built-in MCP support.

```sh
pi mcp add spool --exposure direct -- "$PWD/scripts/spool-mcp" pi
pi mcp list
```

**[Hermes Agent](https://github.com/NousResearch/hermes-agent)** · Add a server in `$HOME/.hermes/config.yaml`.

```yaml
mcp_servers:
  spool:
    command: /absolute/path/spool/scripts/spool-mcp
    args: [hermes]
```

**[OpenClaw](https://docs.openclaw.ai/cli/mcp/registry)** · Register and probe the server.

```sh
openclaw mcp add spool --command "$PWD/scripts/spool-mcp" --arg openclaw
openclaw mcp probe spool
```

</details>

Try this prompt in your client.

> Use Spool’s `ask_swarm` with protocol `debate`. Will NVIDIA (NVDA) Q4 Data Center revenue be above $125B? Call `swarm_result` with the returned ID until the run finishes. Give me the mean YES estimate for each team.

All **20 client and protocol combinations** passed with live Polymarket quotes and Qwen inference. A test adapter supplied the question, protocol and run ID. It limited each client to submitting a question, polling and reporting completion.

| [Client](docs/clients.md#check-a-connection) | Version | Peer-to-peer | Hierarchical | Debate | Recursive | Committee |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| OpenCode | 1.19.6 | ✓ | ✓ | ✓ | ✓ | ✓ |
| Pi | 1.12.0 | ✓ | ✓ | ✓ | ✓ | ✓ |
| Hermes Agent | 1.0.6 | ✓ | ✓ | ✓ | ✓ | ✓ |
| OpenClaw | 2026.12.23 | ✓ | ✓ | ✓ | ✓ | ✓ |

### Local or remote GPU

Use `VLLM_BASE_URL` to point Spool at a running server. Python tasks can use [`VLLM`, `Vast`, `HuggingFace`](docs/tasks.md#model-selection-and-routing) or [your own compute connector](docs/tasks.md#write-a-compute-connector). The GPU connectors start model servers on hardware you already have.

Custom task code runs in Python only. Select **Source → Custom task** in Chat or use the MCP [investigate tool](docs/clients.md#ask-a-swarm) to work from supplied evidence. `ask_swarm` and the Hugging Face launcher use the Polymarket workflow.

<details>
<summary>Serve Qwen3.5-2B on a GPU and connect Chat</summary>

For Peer-to-peer, Debate, Recursive and Committee, start the 2B model on the GPU machine in a separate [vLLM](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) environment. This example uses vLLM 0.22.1 on NVIDIA hardware.

```sh
vllm serve Qwen/Qwen3.5-2B --host 127.0.0.1 --port 18400 \
  --max-model-len 4096 --language-model-only --gdn-prefill-backend triton
```

For a **remote GPU**, keep this SSH tunnel open on the machine running Spool. Replace `user@gpu-host` with your SSH destination. Skip this step for a local GPU.

```sh
ssh -N -L 127.0.0.1:18400:127.0.0.1:18400 user@gpu-host
```

Back in your Spool environment, confirm that the model ID matches the YAML and start the UI.

```sh
curl -fsS http://127.0.0.1:18400/v1/models
VLLM_BASE_URL=http://127.0.0.1:18400/v1 python -m spool
```

For Hierarchical, also [configure the 9B orchestrator and 0.6B workers](docs/protocols.md#serve-the-models). The UI starts its own runs and uses the GPU host for inference.

</details>

#### Run on Hugging Face Jobs

We ran all five protocols on one RTX PRO 6000 Server Edition in a single job. The estimated cost was $0.43 for 558 seconds. Preview a job and its current hourly rate with the [Hugging Face launcher](docs/huggingface.md).

```sh
python -m pip install -r requirements-hf.txt
python -m scripts.hf_jobs --protocol recursive --protocol committee
```

Sign in with `hf auth login` and add `--submit` to start a **paid job**.

## One question for 109,000 agents

> Will NVIDIA (NVDA) Q4 Data Center revenue be above $125B?

We gave **109,000 Qwen3-0.6B agents** the same [Polymarket snapshot](bench/nvda-109k.json) and ran [`Swarm.run(PolymarketTask(...))`](examples/nvda.py) on **8 × H200**. Peers posted research in groups of eight, shared findings across groups and asked each other follow-up questions.

| Peer-to-peer run | Result |
| --- | ---: |
| Final votes verified against the message log | 109,000 of 109,000 |
| Direct messages | 327,000 |
| Board posts including the original question | 218,001 |
| Model calls | 545,000 |
| Time after model startup | 7 min 59 s |
| Prorated compute for the question | $4.20 |
| Estimated rental including setup and shutdown | $5.39 |

The mean YES estimate moved from **85.99% to 87.92%**. Of the 33,026 agents who revised their estimates, only two crossed 50%. The market midpoint was 50%. This replay measures how opinions changed. Forecast accuracy requires the resolved outcome.

Costs use the Vast.ai host rate of $31.61/hour and exclude transfers. The [launch film](media/README.md#what-the-numbers-measure) shows an earlier run of the same question.

<details>
<summary>Replay the question with 16 or 109,000 agents</summary>

Set `VLLM_BASE_URL` to a running Qwen3-0.6B server’s `/v1` endpoint and start with two groups of eight.

```sh
python -m examples.nvda --agents 16
```

On an already allocated Vast.ai host with eight H200s, follow the [host setup guide](docs/research.md#replay-the-109000-peer-experiment), then run the same example with the [full configuration](examples/nvda-109k.yaml).

```sh
SPOOL_BIN="$PWD/target/release/spool" python -m examples.nvda \
  --agents 109000 --vast-h200s 8 --output runs/nvda-109k
```

The command manages the eight vLLM replicas. You control the rental and its shutdown.

</details>

## How many agents can run in one swarm?

We confirmed each swarm size in three runs on a single machine. Each agent made two model calls in this benchmark and five in the earnings experiment above. The counts are measured lower bounds for the two-call workload.

| GPU host | Qwen3-0.6B | Qwen3.5-2B | Qwen3.5-9B |
| --- | ---: | ---: | ---: |
| 6000 PRO | 38,003 agents | 13,227 agents | 4,008 agents |
| H100 SXM | 19,496 agents | 12,144 agents | 5,975 agents |
| 8 × H200 | **109,925 agents** | **57,039 agents** | **50,167 agents** |

<details>
<summary>Median run times and benchmark conditions</summary>

We repeated the benchmark on [revision 5817e00](https://github.com/matt-quant-heads-io/spool/commit/5817e005d281704f865d54dbcfe7a38212c73efb). Each agent posted to a board, sent a private message to two neighbors and read both channels. Python scheduled the tools. All hosts used the same [recorded stock-price market](bench/market.json) and one BF16 vLLM replica per GPU.

| Median time per swarm | Qwen3-0.6B | Qwen3.5-2B | Qwen3.5-9B |
| --- | ---: | ---: | ---: |
| 6000 PRO | 327.3 s | 322.5 s | 328.3 s |
| H100 SXM | 262.6 s | 314.2 s | 419.8 s |
| 8 × H200 | 163.3 s | 141.7 s | 318.1 s |

Two initial trials timed out at six minutes. We kept the populations at 38,003 on the 6000 PRO and 5,975 on the H100, switched hosts and allowed twelve minutes. Only the H100 with the 9B model needed more than six minutes in the successful trials.

[Original benchmark and methodology](bench/vast/README.md) · [Original CSV](bench/vast/360s/confirmed.csv) · [Reproduce the workload](docs/guide.md#run-the-gpu-matrix)

</details>

## Badges

<p align="center">
  <a href="https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4"><img src="docs/badges/film.svg" height="28" alt="Watch the 20-second film"></a>
  <a href="docs/guide.md"><img src="docs/badges/guide.svg" height="28" alt="Setup guide"></a>
  <a href="#how-many-agents-can-run-in-one-swarm"><img src="docs/badges/results.svg" height="28" alt="GPU benchmark results"></a>
  <a href="CONTRIBUTING.md"><img src="docs/badges/prs.svg" height="28" alt="Pull requests welcome"></a>
  <a href="LICENSE"><img src="docs/badges/license.svg" height="28" alt="MIT license"></a>
</p>
