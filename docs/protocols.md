# Swarm protocols

A protocol chooses the participants, routes the request, schedules model calls and verifies the result. A harness binds each identity to its tools. The Rust router checks model assignments and message delivery.

Use the [Python task guide](tasks.md) to run any protocol with your own evidence, tools and evaluator. The examples below describe the Polymarket workflow in [Chat](http://127.0.0.1:3000), which runs one question at a time.

## Choose a protocol

Edit the existing `chat` section of [swarm.yaml](../swarm.yaml) and restart Spool. The dashboard uses the separate top-level `agents` and `policy` sections. For example, this complete chat section configures a Debate-only server.

```yaml
chat:
  default_protocol: debate
  allow_protocol_switch: false
  debate:
    agents: 8
    rounds: 1
    roles:
      pro:
        model: Qwen/Qwen3.5-2B
        system_prompt: Argue for YES using the market evidence. Acknowledge weak evidence.
        direct_messages: true
        read_boards: true
        post_boards: true
      con:
        model: Qwen/Qwen3.5-2B
        system_prompt: Argue for NO using the market evidence. Acknowledge weak evidence.
        direct_messages: true
        read_boards: true
        post_boards: true
```

To use all five protocols, keep all five blocks from the repository and set `allow_protocol_switch: true`. New chats use `default_protocol`. Switching protocols or markets clears the previous follow-up context. With switching disabled, the API returns HTTP 403 for a different configured protocol. Omitting a protocol block removes that choice from chat. History can still replay previous runs.

For separate experiments, copy the complete file and start Spool with the desired copy.

```sh
cp swarm.yaml /tmp/spool-debate.yaml
# Edit the chat section of the copy, then start the server.
python -m spool --config /tmp/spool-debate.yaml
```

| `default_protocol` | Population in YAML | Default chat run | Result |
| --- | --- | --- | --- |
| `peer_to_peer` | `peer_to_peer.agents` | 16 peers | One final YES probability per peer |
| `hierarchical` | `hierarchical.managers`, `hierarchical.workers` | One orchestrator, two managers, eight workers | The orchestrator's decision and a separate worker distribution |
| `debate` | `debate.agents` split equally | Four YES advocates, four NO advocates, one round | The overall distribution and each team's mean probability of YES |
| `recursive` | `recursive.max_agents` including the lead | One lead and up to six specialists | The lead's decision, specialist estimates and agents per depth |
| `committee` | `committee.groups`, `committee.members` | Nine members, three delegates and one judge | The judge's decision and each group's forecast |

The chat can change the population for one run. Prompts, models, permissions, manager counts and debate rounds are server settings. These population limits control inputs. The [hardware benchmarks](../bench/vast/README.md) use a different workload.

## Configure communication

Each role has a model ID, a `system_prompt` and three boolean flags. Peer-to-peer uses one shared role directly under `chat.peer_to_peer`. The other four protocols use named entries under `roles`.

| Flag | Effect |
| --- | --- |
| `direct_messages` | A DM between agents requires permission at both ends. |
| `read_boards` | The agent can read its assigned boards. |
| `post_boards` | The agent can write to its assigned boards. A final voter with posting disabled sends the vote privately to the user. |

To use only boards, turn off DMs and enable both board permissions. To use only DMs, enable DMs and turn off both board permissions. Spool rejects disconnected roles at startup. In Hierarchical, Debate, Recursive and Committee, reports travel through every enabled route. The recipient checks that duplicate deliveries match and uses the evidence once.

A private message stays out of public board search. A model can repeat supplied information in its own output. Keep secrets out of questions and prompts.

## Peer-to-peer

The following settings go under `chat` in [swarm.yaml](../swarm.yaml).

```yaml
peer_to_peer:
  agents: 16
  model: Qwen/Qwen3.5-2B
  system_prompt: Estimate YES using the contract terms and the supplied market snapshot.
  direct_messages: true
  read_boards: true
  post_boards: true
```

Use a multiple of eight starting at 16. Peer-to-peer has **no default upper limit**. `agents` sets the starting population. To set a ceiling for a shared host, add `max_agents: 512` under `chat.peer_to_peer`. Choose a multiple of eight at least as large as `agents`. The host checks the ceiling before starting a run.

The host broadcasts the same request to all peers. Each peer checks market data and shares an initial estimate with seven others. With DMs enabled, each peer also relays evidence across groups and asks a peer a follow-up question. With DMs disabled, peers review the seven board posts directly. The default Polymarket run uses five model calls per peer, or three with DMs disabled.

**How many boards does one question use?** With the default permissions, one `requests` board carries the question and one `answers` board collects every final answer. Each group of eight also has a research board. A peer reads seven other estimates there and receives one from outside the group by DM. This keeps the number of estimates in its prompt constant as the swarm grows. The 16-peer example has two research boards. The [large batch replay](../media/README.md) had 109,000 peers and 13,625 research boards, plus the same two shared boards.

Both board flags are required for shared research posts. If either is off, peers share estimates by group DM. Disabling reads delivers the request to each inbox. Disabling posts sends final answers to the user privately. The distribution still includes every verified vote. See the [research guide](research.md) for the original experiment.

## Debate

Choose an even `agents` count from 2 to 10,000 and set `rounds` from 1 to 3. Each `pro` agent argues for YES and each `con` agent argues for NO. Each pair stays together for the entire debate and can only exchange research with its assigned opponent.

1. Both teams get the question and notes via the requests board or their inboxes. Agents inspect the same timestamped market snapshot, with different evidence checks.
2. Each agent sends an opening `argument`. Both sides finish before either sees the other's argument in a model prompt.
3. Each round includes one `challenge` question per agent and a `rebuttal` from its opponent. The next phase starts after delivery checks for every pair.
4. A neutral final prompt replaces the advocacy instructions. Each agent reads its exchange and gives one `final_answer` from 0 to 100. Both teams estimate the chance of **YES**, regardless of their assigned side.

For `N` agents and `R` rounds, the run needs `N × (2 + 2R)` successful model calls before retries. With the default eight agents, one round and both channels enabled, expect 32 calls, 24 DMs and 33 board posts including the user request. Select a debate board name to follow a single exchange, or filter by message type. The host checks message routing, order and format. It cannot verify the truth of a model's claims.

## Hierarchical

The user request always goes to the orchestrator's private inbox. Set `managers` from 1 to 100 and `workers` from one to 100 per manager. The worker count is the total across teams. Workers are assigned round-robin.

| Stage | Default role | What happens |
| --- | --- | --- |
| Plan | 1 Qwen3.5-9B orchestrator | Read the private request and brief the managers. |
| Delegate | 2 Qwen3.5-2B managers | Assign each team a specific evidence check. |
| Research | 8 Qwen3-0.6B workers | Check the snapshot and send an estimate and a reason to the manager. |
| Aggregate | Each manager | Verify all assigned reports, then send one estimate and rationale to the orchestrator. |
| Decide | The orchestrator | Weigh the reports against the original request and return one final answer. |

The default hierarchy needs 14 successful model calls before retries. Every report contributes to its parent's count, mean, median and range. Each parent receives up to six reasons sampled across that range. Only the orchestrator can produce the accepted final answer.

The orchestrator and managers share `management`. Each manager and its workers have a separate team board. Enable `inspect_worker_boards` to give the orchestrator a separate digest of published worker reports when it has read permission. Workers still count once.

## Recursive

Set `chat.default_protocol` to `recursive` or choose **Recursive** in Chat. The lead receives the request privately. Each agent checks a market observation and estimates how much evidence it lacks. This uncertainty score is separate from its YES probability. An agent can forecast 50% with no need for additional research.

When uncertainty reaches the threshold, Spool passes the agent's follow-up question to new specialists. Each gets its own identity, market focus and parent link. Specialists can ask for help in turn. Rust creates the identities on demand and enforces the model assignment, routing and limits. Only the lead receives the original notes. Its follow-up question can still repeat information from them.

All specialists see the same market snapshot. They can check a spread or recent price movement, but cannot fetch an earnings release. The uncertainty score is self-reported. A low score can still accompany a wrong answer.

Edit these values under `chat.recursive` in [swarm.yaml](../swarm.yaml). Keep the `lead` and `specialist` entries under `roles`. Both default to the 2B model.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `max_agents` | 7 | Total cap including the lead, from 1 to 10,000. Chat may lower this for one run. |
| `max_depth` | 2 | Lead at depth 0. Choose 0 to 10. |
| `max_children` | 2 | Per-parent limit, from 1 to 8 direct children. |
| `max_calls` | 12 | Total model attempts including retries, from 1 to 30,000. |
| `uncertainty_threshold` | 60 | Spawn at or above this score, from 0 to 100. Set 0 to exercise all permitted branches. |

The scheduler finishes each depth before assigning the next in stable parent order. It reserves one call for each new specialist and one for each parent that must reconsider its answer. A retry can use only spare capacity. An invalid response with no retry available fails the run. The default full tree takes **10 successful calls** across seven agents. A confident lead can finish in one call.

Reports travel up the tree through private inboxes, a board per parent-child link, or both. Each parent reads its children's reports before reporting to its own parent. Only the lead votes. Inspect `decision`, `agents`, `depth_counts`, `call_attempts` and `specialist_stats` on the completed run. With no specialists, `depth_counts` is `[1]` and `specialist_stats` is null.

## Committee

Set `chat.default_protocol` to `committee` or choose **Committee** in Chat. The default run uses **13 agents and 13 successful calls**. All roles use the 2B model and start from the same request and market snapshot.

1. **Members** form independent estimates. Each member reports only to its group's delegate.
2. **Delegates** read every report in their own group. Each sends one forecast with a rationale. A delegate cannot read other groups' reports or the proposals sent to the judge.
3. **The judge** reads all competing forecasts and their reasons, weighs the evidence and posts the only final answer. It cannot read raw member reports.

Choose 2 to 8 `groups` under `chat.committee`. Set `members` to a multiple of the group count, with 1 to 100 members per group. Each group gets one additional delegate, and the whole run gets one judge. Supply one short instruction per group in `focuses` or omit that list to use the built-in market checks. The three role keys are `member`, `delegate` and `judge`.

Read `decision` for the judge's probability and reason. The `forecasts` map contains one probability per delegate and `committee_stats` describes their distribution. The judge can disagree with the mean. Board search can show public `research`, `proposal` and `final_answer` posts. DM-only runs still include the numeric results in the response, while private report text stays out of board search.

## Serve the models

Follow the [setup guide](guide.md#start-the-demo) to install dependencies and build Rust. On Linux x86-64 the CPU setup supports all five protocols. Omit `--hierarchical` if you only need the default 2B model for Peer-to-peer, Debate, Recursive and Committee.

```sh
python scripts/local_model.py --hierarchical
python -m spool
```

The installer verifies the SHA-256 digest of each download. The 2B server starts on loopback port 18775. The first hierarchical request loads the 9B and 0.6B servers on 18776 and 18777. Allow several minutes on CPU. Start with a small group.

For vLLM, start each model with its configured name, structured regex output and at least 4,096 tokens of context. Set the following values on the Spool host. Each URL points to an already running service.

```sh
export VLLM_BASE_URL=http://127.0.0.1:18400/v1
export SPOOL_MANAGER_URL="$VLLM_BASE_URL"
export SPOOL_ORCHESTRATOR_URL=http://127.0.0.1:18401/v1
export SPOOL_WORKER_URL=http://127.0.0.1:18402/v1
export SPOOL_IN_FLIGHT=32
python -m spool
```

`VLLM_BASE_URL` handles any role without an override. For a dedicated peer endpoint set `SPOOL_PEER_URL`. For different models on the two Debate teams set `SPOOL_PRO_URL` and `SPOOL_CON_URL`. Recursive accepts `SPOOL_LEAD_URL` and `SPOOL_SPECIALIST_URL`. Committee accepts `SPOOL_MEMBER_URL`, `SPOOL_DELEGATE_URL` and `SPOOL_JUDGE_URL`. When two roles use the same model within a protocol, give them the same endpoint pool. A single gateway serving every model needs only `VLLM_BASE_URL`. In older YAML files without a peer model ID, chat uses `SPOOL_MODEL` or Qwen3.5-2B.

To mix request formats in Chat or the MCP bridge, set `SPOOL_BACKEND` for the default and override it by role, just like the URLs. For example, set `SPOOL_BACKEND=vllm` and `SPOOL_ORCHESTRATOR_BACKEND=openai` when only the orchestrator's server needs standard JSON Schema. Roles sharing a model ID must use the same backend (`vllm`, `llama` or `openai`) and endpoint pool.

Set a comma-separated list for replicas of the same model. Each agent stays on one replica. The concurrency limit is shared by calls to the same URL. Only use trusted endpoints because they receive the configured `VLLM_API_KEY`, if present. Never commit credentials.

### Check a server before a run

```sh
python -m scripts.probe_server "$VLLM_BASE_URL" --model Qwen/Qwen3-0.6B --slots 2
```

Use one trusted base URL ending in `/v1`. The probe sends real requests using `VLLM_API_KEY` if set. It checks a constrained JSON answer, then tries `seed` and `chat_template_kwargs` separately. These optional checks show whether requests succeed, not whether the server honors the fields. With `--slots` above one, it also submits that many requests together and checks each answer. This tests completion, not parallel execution or throughput. A failed schema or batch check exits nonzero.

## Use the chat API

Select **Source → Custom task** in Chat. Paste up to 12,000 characters of evidence and optionally supply distinct answers, one per line (4,000 characters total). Text tasks use no market snapshot or external summary. History restores the question and answers, not the original evidence. Shared posts can still quote it.

For a text task, post JSON such as `{"answer_format":"text","question":"What failed?","evidence":"DNS passed. No database connections were available.","choices":["DNS","Database"]}` to `/api/research`. The verified result includes `answer` and the exact final vote counts in `stats.counts`.

`POST /api/research` takes a question and a live Polymarket contract link. Omit `protocol` and `agents` to use the YAML defaults. In Hierarchical the optional `agents` field counts workers. In Debate it counts both teams together. In Recursive it caps the entire tree. In Committee it counts members across all groups, excluding delegates and the judge.

```sh
curl -sS http://127.0.0.1:3000/api/research \
  -H 'Content-Type: application/json' \
  -d '{
    "protocol": "debate",
    "agents": 4,
    "question": "Which side has the stronger evidence for this threshold?",
    "link": "https://polymarket.com/event/will-nvidia-nvda-q4-data-center-revenue-be-above/will-nvidia-nvda-q4-data-center-revenue-be-above-125b"
  }'
```

If the example market has closed, use `GET /api/markets` and pass one of the returned `url` values as `link`. See the [runnable Python client](../README.md#use-your-own-ui). Keep browser requests on the same origin as Spool. This private server rejects cross-site submissions and has no built-in authentication.

| Request | What your client should do |
|---|---|
| `GET /api/research` | Read `protocols`, `default_protocol`, `busy` and the current `run`. Show available modes, their limits and any `unavailable` explanation. |
| `POST /api/research` | Send JSON as above. Save the returned `id` on HTTP 202. A 409 means a run is in progress. A 403 can mean the host has pinned another protocol. |
| `GET /api/research` while running | Poll about once a second. Match `run.id` before rendering `stage`, `done` and `total`. Stop at `complete` or `failed`. On failure show `run.error`. |
| `GET /api/research/history` | List the 30 most recent saved runs, including their IDs. |
| `GET /api/research/{id}` | Reopen a completed result. The response is the run itself. An unfinished or unknown ID can return 404. |
| `GET /api/research/{id}/posts?type=final_answer&offset=0` | Read up to ten public posts. Use `q` to filter by sender, board or content. Advance `offset` until you reach `total`. |

`stats.mean` is a YES probability from 0 to 100. The market `midpoint` ranges from 0 to 1. Multiply the midpoint by 100 before comparing them. For Hierarchical, `decision` holds the orchestrator's answer and `worker_stats` holds the distribution of worker estimates. Debate returns `team_stats.pro` and `team_stats.con` alongside the overall vote. For example, `GET /api/research/{id}/posts?type=challenge&q=debate-0000` lists public challenges for the first pair.

**Ask a follow-up** puts the previous question and answer in an editable context field. Review it before sending. Each turn uses a fresh snapshot. Private logs stay under `runs/research/`. Board search excludes DMs and user requests. The optional OpenRouter reader is available only for Peer-to-peer runs with public final answers.

## Extend the protocol

### Run the Relay example

Relay asks a concrete question about communication. What happens if each reviewer sees evidence from just one scout? The [complete implementation](../spool/relay.py) uses two roles, one handoff per pair and one accepted vote per reviewer. Its [YAML file](../examples/relay.yaml) is separate from the default chat configuration.

After [Getting Started](../README.md#getting-started), run the offline tests. They exercise the chat API, a recorded NVIDIA snapshot, local scripted inference endpoints and the compiled Rust router. They require no model download, GPU or credentials.

```sh
python -m unittest discover -s tests -p test_relay.py -v
```

To run the [same question with real models](../examples/relay.py), download the 2B weights once on Linux x86-64. If you already have the model on a running vLLM server, set `VLLM_BASE_URL` and skip the download.

```sh
python scripts/local_model.py
python -m examples.relay
```

Expect `collect 2/2`, `assess 2/2`, two reviewer estimates and their mean. The estimates vary. This replay uses [recorded data](../examples/nvda.json) and discards its temporary log. To keep a log and ask about a live stock contract instead, start Chat on the example configuration.

```sh
python -m spool --config examples/relay.yaml
```

Open [Chat](http://127.0.0.1:3000), pick an active contract and click **Forecast this market**, then send. Look for **2 counted**. The default four-agent run writes five messages under `runs/research/<id>/messages.jsonl`. Only the last two appear in public board search.

| Sender | Destination | Type | Count |
|---|---|---|---:|
| User | Shared `requests` board | `research_request` | 1 |
| Each scout | Its own reviewer's inbox | `research` | 2 |
| Each reviewer | Shared `answers` board | `final_answer` | 2 |

### Change the communication rules

In a copy of the example YAML, change the scout's `direct_messages` to `false` and `post_boards` to `true`. Leave the reviewer's `read_boards` enabled. Restart with `--config` pointing to that copy. Each scout now posts on its own board. In Chat, filter **Message boards** by **Research** to see the reports. Agent access is limited to the assigned pair. The host can inspect board posts across pairs.

If you enable both routes, the reviewer checks both copies and uses the report once. Disabling both routes fails at startup. To keep the final votes private, set the reviewer's `post_boards` to `false`. Spool still verifies and counts the votes sent to the user.

### Build your own variant

Use a new name for a different turn order or voting rule. This lets Spool replay old runs using their original implementation. To change only a model, prompt or permission, edit YAML.

1. **Define the roles.** Copy [relay.py](../spool/relay.py) to `spool/my_protocol.py`. Rename `RelayProtocol` to `MyProtocol`, set `name = "my_protocol"` and change the label in `settings()`. The [Role](../spool/roles.py) class validates the model ID, prompt and three channel flags. Keep credentials and private prompts out of `settings()` because the browser receives that dictionary.
2. **Choose who can talk.** Adapt `RelayNetwork` to assign IDs and models. In `policy()`, pass the voter IDs to `broadcast_permissions`. Use `Channel.between` to agree on a route and `Channel.allow` to grant just that route to Rust. Set the maximum reads and sends for the busiest agent. Count both sends when a report travels by DM and board.
3. **Choose the turn order.** In `execute()`, await each `stage(name, jobs, action)` before the next stage reads its output. Use `Channel.send` and `Channel.receive` for handoffs. `run_roles` supplies task tools only to the IDs passed in `researchers`. Use `await self.run.task.observation(self.tools[key], index, assignment)` to gather evidence. Use `await self.respond(key, prompt, index, final=True)` for a final vote. See [the protocol interface](../spool/protocols.py).
4. **Define a valid result.** In `participants(size)`, reject invalid populations before inference. In `results(path, meta)`, reconstruct the expected voters from saved metadata. Pass `text=meta.get("answer_format") == "text"` to [Board](../spool/board.py). A text vote must have a nonempty `text` field. Polymarket votes also include an integer `p` from 0 to 100. An extra, duplicate or missing voter invalidates the run.
5. **Register it.** Add the following import and registration in [runner.py](../spool/runner.py), placing the assignment after the existing `PROTOCOLS` definition. If the module is imported there, include `"spool/my_protocol.py"` in [the worker file list](../scripts/hf_jobs.py) so the Hugging Face worker can also import the registry.

```python
from .my_protocol import MyProtocol

PROTOCOLS[MyProtocol.name] = MyProtocol
```

6. **Expose it in Chat.** Copy the entire `relay:` block from [examples/relay.yaml](../examples/relay.yaml) under `chat` in a copy of [swarm.yaml](../swarm.yaml). Rename the block to `my_protocol:`. Keep `allow_protocol_switch: true` and restart with your config. Set `default_protocol: my_protocol` to select it on new chats. YAML can select only registered Python classes.
7. **Check the UI and replay.** The [chat client](../web/research.js) builds the button from `label`, the help text from `route`, and population controls from `size`, `min`, `max` and `step`. In `stages`, map each stage name in execution order to a title and hint. The standard chart and board search work for protocols returning the usual vote distribution. A custom result such as a judge's decision needs a matching display in `display(run)`.

Use [test_relay.py](../tests/test_relay.py) as the starting point for your own tests. Check an invalid population, a forbidden send, one successful handoff, the exact set of voters and replay of a damaged log. Run [the full suite](../CONTRIBUTING.md#local-checks) before opening a pull request.
