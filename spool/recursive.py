"""Expand uncertain branches on demand, then reconcile reports from leaves to root."""

import json
from dataclasses import asdict, dataclass, fields, replace

from .board import summarize
from .market_task import FOCI
from .protocols import RoleProtocol
from .reports import (
    ReportDiscussion,
    Transcript,
    digest,
    encode,
    estimate,
    request_text,
)
from .roles import Channel, delivery_policy, permissions


@dataclass(frozen=True)
class Limits:
    max_agents: int
    max_depth: int
    max_children: int
    max_calls: int
    uncertainty_threshold: int
    adaptive: bool = False

    def __post_init__(self):
        if type(self.adaptive) is not bool:
            raise ValueError("adaptive must be a boolean")
        for name, low, high in (
            ("max_agents", 1, 10000),
            ("max_depth", 0, 10),
            ("max_children", 1, 8),
            ("max_calls", 1, 30000),
            ("uncertainty_threshold", 0, 100),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Use {low} to {high} for {name}.")

    def fanout(self, uncertainty):
        if uncertainty < self.uncertainty_threshold:
            return 0
        if not self.adaptive:
            return self.max_children
        # Round to the nearest width, so two-child trees split at the midpoint.
        span = 100 - self.uncertainty_threshold
        if not span:
            return self.max_children
        offset = uncertainty - self.uncertainty_threshold
        return 1 + (offset * (self.max_children - 1) + span // 2) // span


@dataclass
class Budget:
    """Each new branch owes a child assessment and its parent's reconciliation."""

    limit: int
    reserved: int = 1  # The initial lead estimate.
    spent: int = 0

    @property
    def free(self):
        return self.limit - self.spent - self.reserved

    def charge(self, *, retry):
        if retry:
            if self.free < 1:
                raise ValueError("No model call budget left for a retry")
        else:
            if self.reserved < 1:
                raise ValueError("Unreserved model call")
            self.reserved -= 1
        self.spent += 1

    def expand(self, requested):
        children = min(requested, max(0, self.free - 1))
        if children:
            self.reserved += children + 1
        return children


def identity(index):
    return f"specialist-{index:05d}" if index else "lead"


def channels(settings, parent, child):
    senior = settings["specialist" if parent else "lead"]
    junior = settings["specialist"]
    board = f"branch-{child:05d}"
    return (
        Channel.from_settings(senior, junior, board),
        Channel.from_settings(junior, senior, board),
    )


class Branches:
    def __init__(self, roles, limits):
        self.limits = limits
        self.roles = {"lead": roles["lead"]}
        self.specialist = roles["specialist"]
        self.settings = {key: role.channels for key, role in roles.items()}
        self.parents = []
        self.children = {0: []}
        self.budget = Budget(limits.max_calls)

    def link(self, parent):
        down, up = channels(self.settings, parent, 1)
        return {
            "direct": down.direct,
            "down_board": bool(down.board),
            "up_board": bool(up.board),
        }

    def policy(self):
        access = permissions(self.roles)
        access["user"]["direct"].append("lead")
        if self.roles["lead"].post_boards:
            access["lead"]["post"].add("answers")
            access["user"]["read"].add("answers")
        else:
            access["lead"]["direct"].append("user")
        width = self.limits.max_children
        policy = delivery_policy(access, max_read=width + 1, max_sends=2 * (width + 1))
        policy["spawn"] = {
            "root": "lead",
            "model": self.specialist.model,
            "max_agents": self.limits.max_agents,
            "max_depth": self.limits.max_depth,
            "max_children": width,
            "max_calls": self.limits.max_calls,
            "first": self.link(0),
            "nested": self.link(1),
        }
        return policy

    async def spawn(self, parent, tools):
        index = len(self.roles)
        key = await tools.bus.request(identity(parent), "spawn")
        if key != identity(index):
            raise ValueError("Unexpected specialist identity")
        tools.bind(key, researcher=True)
        self.roles[key] = self.specialist
        self.parents.append(parent)
        self.children[parent].append(index)
        self.children[index] = []
        return index

    def edge(self, child):
        parent = self.parents[child - 1]
        down, up = channels(self.settings, parent, child)
        return identity(parent), down, up


class RecursiveProtocol(RoleProtocol):
    name = "recursive"

    def __init__(
        self,
        *,
        roles,
        max_agents,
        max_depth,
        max_children,
        max_calls,
        uncertainty_threshold,
        adaptive=False,
        routes=None,
    ):
        if set(roles) != {"lead", "specialist"}:
            raise ValueError("Configure a lead and a specialist.")
        super().__init__(roles, routes)
        self.limits = Limits(
            max_agents, max_depth, max_children, max_calls, uncertainty_threshold, adaptive
        )
        Branches(self.roles, self.limits).policy()

    def settings(self):
        return {
            "label": "Recursive",
            "size": self.limits.max_agents,
            "min": 1,
            "max": self.limits.max_agents,
            "step": 1,
            **asdict(self.limits),
            **self.role_settings(),
            "model": self.models["lead"],
            "route": "The lead can ask specialists to investigate gaps in the evidence.",
            "stages": {
                "assess": [
                    "Checking uncertainty",
                    "Agents request help only when their evidence is weak.",
                ],
                "resolve": [
                    "Reconciling findings",
                    "Each parent weighs its specialists’ reports before answering.",
                ],
            },
        }

    def participants(self, size):
        if type(size) is not int or not 1 <= size <= self.limits.max_agents:
            raise ValueError(f"Choose a limit of 1 to {self.limits.max_agents} agents.")
        return {
            **asdict(self.limits),
            "max_agents": size,
            "agents": 1,
            "models": self.models,
            "model": self.models["lead"],
        }

    async def run(self, request):
        self.participants(request.size)
        limits = replace(self.limits, max_agents=request.size)
        await self.run_roles(request, Branches(self.roles, limits), Recursive, {"lead"})

    @staticmethod
    def results(path, meta):
        prose = meta.get("answer_format") == "text"
        focuses = meta["focuses"] if prose else FOCI
        settings = {f.name: meta[f.name] for f in fields(Limits) if f.name != "adaptive"}
        limits = Limits(**settings, adaptive=meta.get("adaptive", False))
        parents = meta["parents"]
        n = meta["agents"]
        if (
            type(n) is not int
            or n != len(parents) + 1
            or not 1 <= n <= limits.max_agents
        ):
            raise ValueError("Invalid recursive population")
        trace = Transcript(path, meta)
        request, _ = trace.take(Channel(True, None), "user", "lead", "research_request")
        depths, widths, ready = [0], [0] * n, [request]
        scores_by_parent = {}
        for child, parent in enumerate(parents, 1):
            if type(parent) is not int or not 0 <= parent < child:
                raise ValueError("Invalid specialist parent")
            widths[parent] += 1
            depths.append(depths[parent] + 1)
            if depths[child] > limits.max_depth or widths[parent] > limits.max_children:
                raise ValueError("Recursive branch exceeds limits")
            down, _ = channels(meta["channels"], parent, child)
            sent, text = trace.take(
                down,
                identity(parent),
                identity(child),
                "assignment",
                after=ready[parent],
            )
            task = json.loads(text)
            if (
                type(task["uncertainty"]) is not int
                or not limits.uncertainty_threshold <= task["uncertainty"] <= 100
                or scores_by_parent.setdefault(parent, task["uncertainty"]) != task["uncertainty"]
                or widths[parent] > limits.fanout(task["uncertainty"])
                or not isinstance(task["question"], str)
                or not task["question"].strip()
                or task["focus"] != focuses[child % len(focuses)]
            ):
                raise ValueError("Invalid specialist assignment")
            ready.append(sent)

        attempts = meta["call_attempts"]
        required = n + sum(bool(count) for count in widths)
        if (
            type(attempts) is not int
            or not required <= meta["usage"]["calls"] <= attempts <= limits.max_calls
        ):
            raise ValueError("Invalid recursive model budget")
        scores = []
        for child in range(n - 1, 0, -1):
            parent = parents[child - 1]
            _, up = channels(meta["channels"], parent, child)
            sent, text = trace.take(
                up, identity(child), identity(parent), "research", after=ready[child]
            )
            ready[parent] = max(ready[parent], sent)
            scores.append(estimate(text, text=prose)["text" if prose else "p"])
        return trace.finish(
            meta,
            "lead",
            after=ready[0],
            public_types=("research",),
            **{k: v for k, v in asdict(limits).items() if k in meta},
            call_attempts=attempts,
            specialists=len(scores),
            depth_counts=[depths.count(d) for d in range(max(depths) + 1)],
            specialist_stats=summarize(scores, text=prose) if scores else None,
        )


class Recursive(ReportDiscussion):
    """Allocate in stable breadth-first order, regardless of which model replies first."""

    async def assess(self, index, _):
        net, key = self.network, identity(index)
        if index:
            parent, down, _ = net.edge(index)
            messages = await down.receive(self.tools[key], [parent], "assignment")
            task = json.loads(messages[parent])["question"]
        else:
            messages = await Channel(True, None).receive(
                self.tools[key], ["user"], "research_request"
            )
            task = messages["user"]
        self.tasks[index] = (
            f"Request: {task}\nObservation: {await self.observation(key, index, task)}"
        )
        self.initial[index] = await self.respond(
            key,
            self.tasks[index],
            index,
            assess=self.can_expand,
            budget=net.budget,
            final=index == 0,
        )

    async def expand(self, level):
        net = self.network
        children = []
        if net.limits.adaptive:
            level = sorted(level, key=lambda i: -self.initial[i]["uncertainty"])
        for parent in level:
            row = self.initial[parent]
            room = min(net.limits.fanout(row["uncertainty"]),
                       net.limits.max_agents - len(net.roles))
            for _ in range(net.budget.expand(room)):
                child = await net.spawn(parent, self.tools)
                sender, down, _ = net.edge(child)
                assignment = {
                    "question": row["question"],
                    "uncertainty": row["uncertainty"],
                    "focus": self.run.task.focus(child),
                }
                await down.send(
                    self.tools[sender],
                    [identity(child)],
                    "assignment",
                    encode(assignment),
                )
                children.append(child)
        return children

    async def resolve(self, index, _):
        net, key = self.network, identity(index)
        row = self.initial[index]
        answer = (
            {"text": row["text"]}
            if self.run.text
            else {"p": row["p"], "text": row["text"]}
        )
        if net.children[index]:
            reports = {}
            for child in net.children[index]:
                _, _, up = net.edge(child)
                reports.update(
                    await up.receive(self.tools[key], [identity(child)], "research")
                )
            answer = await self.respond(
                key,
                f"{self.tasks[index]}\nInitial answer: {encode(answer)}\n"
                f"Open question: {row['question']}\nWeigh the specialist reports and revise if justified.\n{digest(reports, text=self.run.text)}",
                net.limits.max_agents + index,
                budget=net.budget,
                final=index == 0,
            )
        if index:
            parent, _, up = net.edge(index)
            await up.send(self.tools[key], [parent], "research", encode(answer))
        else:
            await self.publish(key, answer)

    async def execute(self):
        net = self.network
        self.tasks, self.initial = {}, {}
        await self.tools["user"].call(
            "send_message",
            recipient_ids=["lead"],
            message_type="research_request",
            message=request_text(self.run.question, self.run.notes),
        )
        levels, level = [], [0]
        while level:
            depth = len(levels)
            levels.append(level)
            self.can_expand = (
                depth < net.limits.max_depth
                and len(net.roles) < net.limits.max_agents
                and net.budget.free >= 2
            )
            await self.stage(f"assess_{depth}", level, self.assess)
            level = await self.expand(level) if self.can_expand else []
        for depth in reversed(range(len(levels))):
            await self.stage(f"resolve_{depth}", levels[depth], self.resolve)
        return {
            "agents": len(net.roles),
            **({"focuses": self.run.task.focuses} if self.run.text else {}),
            "parents": net.parents,
            "call_attempts": net.budget.spent,
        }
