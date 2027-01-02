"""Typed overrides for one trusted YAML protocol. The catalog validates the result."""

from collections.abc import Mapping
from dataclasses import dataclass, fields


class Protocol:
    """A selection of an existing protocol. Unspecified settings come from YAML."""

    name: str
    population = "agents"

    def settings(self):
        return {
            field.name: value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }


@dataclass(frozen=True, kw_only=True)
class PeerToPeer(Protocol):
    name = "peer_to_peer"
    direct_messages: bool | None = None
    read_boards: bool | None = None
    post_boards: bool | None = None


@dataclass(frozen=True, kw_only=True)
class Hierarchical(Protocol):
    name = "hierarchical"
    population = "workers"
    managers: int | None = None
    inspect_worker_boards: bool | None = None


@dataclass(frozen=True, kw_only=True)
class Debate(Protocol):
    name = "debate"
    rounds: int | None = None


@dataclass(frozen=True, kw_only=True)
class Recursive(Protocol):
    name = "recursive"
    # Swarm.agents may lower the runtime budget, never raise the host's cap.
    population = None
    max_depth: int | None = None
    max_children: int | None = None
    max_calls: int | None = None
    adaptive: bool | None = None
    uncertainty_threshold: int | None = None


@dataclass(frozen=True, kw_only=True)
class Committee(Protocol):
    name = "committee"
    population = "members"
    groups: int | None = None


@dataclass(frozen=True, kw_only=True)
class Relay(Protocol):
    name = "relay"


def with_models(name, settings, model):
    """Apply role overrides before building permissions or looking up endpoints."""
    peer = name == PeerToPeer.name
    roles = {"peer": settings} if peer else settings["roles"]
    if isinstance(model, str):
        overrides = dict.fromkeys(roles, model)
    elif isinstance(model, Mapping) and model:
        overrides = model
    else:
        raise TypeError("Use a model name or a nonempty mapping of role to model.")
    for role in overrides:
        if role not in roles:
            raise ValueError(f"Unknown {name} role: {role}")
    updated = {
        role: {**values, "model": overrides[role]} if role in overrides else values
        for role, values in roles.items()
    }
    return updated["peer"] if peer else {**settings, "roles": updated}


def configure(chat, protocol, agents, model):
    """Copy only the selected protocol. Never mutate shared YAML or a selector."""
    name = chat["default_protocol"] if protocol is None else protocol
    if isinstance(protocol, Protocol):
        name = protocol.name
    if not isinstance(name, str) or name not in chat:
        raise ValueError("Unknown swarm protocol.")
    settings = chat[name]
    if isinstance(protocol, Protocol):
        settings = {**settings, **protocol.settings()}
        if agents is not None and protocol.population:
            settings[protocol.population] = agents
    if model is not None:
        settings = with_models(name, settings, model)
    return name, {**chat, name: settings}
