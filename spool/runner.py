"""Shared YAML protocol selection, execution and verified replay for chat and batch runs."""

import asyncio
import json
from pathlib import Path

from .committee import CommitteeProtocol
from .compute import Inference, remote_settings
from .data import Replay, Unavailable
from .debate import DebateProtocol
from .hierarchical import HierarchicalProtocol
from .models import model_settings
from .protocols import PeerToPeerProtocol, Run, SwarmProtocol
from .recursive import RecursiveProtocol
from .relay import RelayProtocol
from .roles import PeerRole

PROTOCOLS = {
    cls.name: cls
    for cls in (
        PeerToPeerProtocol,
        HierarchicalProtocol,
        DebateProtocol,
        RecursiveProtocol,
        CommitteeProtocol,
        RelayProtocol,
    )
}


def parse_input(payload, protocol=None):
    if not isinstance(payload, dict):
        raise TypeError("Enter a question and a Polymarket link.")
    protocol = protocol or PeerToPeerProtocol()
    count = payload.get("agents", protocol.settings()["size"])
    protocol.participants(count)
    q, link, notes = (payload.get(key, "") for key in ("question", "link", "notes"))
    if not all(isinstance(v, str) for v in (q, link, notes)):
        raise ValueError("The question, link and notes must be text.")
    if not q.strip() or len(q) > 300 or len(notes) > 550 or len(link) > 550:
        raise ValueError(
            "Include a question of up to 300 characters and notes of up to 550 characters."
        )
    return q.strip(), link.strip(), notes.strip(), count


def completed(path: Path):
    meta = json.loads((path / "metadata.json").read_text())
    domain = {}
    if "answer_format" not in meta:
        snapshot = Replay(path / "snapshot.json")
        domain = {
            "contract": snapshot.market["question"],
            "link": snapshot.market["url"],
            "midpoint": snapshot.snapshot["yes"],
            "as_of": snapshot.snapshot["as_of"],
        }
    elif meta["answer_format"] == "text":
        domain = {"answer_format": "text", "choices": meta.get("choices", [])}
    else:
        raise ValueError("Unsupported answer format")
    protocol = meta.get("protocol", "peer_to_peer")
    board, detail = PROTOCOLS[protocol].results(path, meta)
    if domain.get("choices") and any(
        value not in domain["choices"] for value in board.answers.values()
    ):
        raise ValueError("A final answer is outside the allowed choices")
    # Role protocols record the full verified result. Original peer logs predate
    # role settings, so compare only the fields those logs actually contain.
    if board.stats != meta["stats"] or any(
        meta[key] != value
        for key, value in detail.items()
        if key in meta or protocol != PeerToPeerProtocol.name
    ):
        raise ValueError("Answers do not match the saved run")
    return {
        **detail,
        "protocol": protocol,
        "id": path.name,
        "question": meta["question"],
        "notes": meta["notes"],
        "agents": meta["agents"],
        "model": meta["model"],
        "model_options": meta.get("model_options", {}),
        "completed": meta["completed"],
        "stage": "complete",
        "done": meta["agents"],
        **domain,
        "tools": meta["tools"],
        "duration": meta["clock_s"],
        "usage": meta.get("usage", {}),
        "stats": board.stats,
    }, board


class ProtocolCatalog:
    """The host chooses models, permissions and routes. Callers select enabled protocols."""

    def __init__(
        self,
        config,
        base_url=None,
        *,
        model=PeerRole.model,
        local=None,
        use_role_urls=True,
    ):
        self.base_url = base_url
        self.local = local
        self.default = config["default_protocol"]
        allow_switch = config.get("allow_protocol_switch", True)
        if type(allow_switch) is not bool:
            raise ValueError("chat.allow_protocol_switch must be a boolean")
        unknown = set(config) - {
            "default_protocol",
            "allow_protocol_switch",
            *PROTOCOLS,
        }
        if unknown:
            raise ValueError(f"Unknown chat setting: {next(iter(unknown))}")
        self.protocols: dict[str, SwarmProtocol] = {}
        for name, protocol_type in PROTOCOLS.items():
            if name not in config:
                continue
            settings = config[name]
            if not isinstance(settings, dict):
                raise TypeError(f"Expected a mapping under chat.{name}")
            if name == "peer_to_peer":
                settings = {"model": model, **settings}
            try:
                self.protocols[name] = protocol_type(**settings)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid chat.{name} configuration: {exc}") from exc
        if not isinstance(self.default, str) or self.default not in self.protocols:
            raise ValueError("Unknown default chat protocol")
        self.options = {}
        for name, protocol in self.protocols.items():
            options = self.options[name] = protocol.settings()
            if not allow_switch and name != self.default:
                options["disabled"] = True
                continue
            if local:
                models = set(protocol.models.values())
                if not all(local.available(model) for model in models):
                    options["unavailable"] = (
                        "Install local models with python scripts/local_model.py --hierarchical "
                        "or configure vLLM for custom models. Restart Spool afterwards."
                    )
                    continue
                protocol.routes = {model: local.url(model) for model in models}
            elif base_url is None:
                # Python runs acquire their compute only after validating the task.
                continue
            elif use_role_urls:
                protocol.routes = model_settings(protocol.models, "URL", base_url)
            else:
                protocol.routes = dict.fromkeys(protocol.models.values(), base_url)

    def select(self, name):
        if not isinstance(name, str) or name not in self.protocols:
            raise ValueError("Unknown swarm protocol.")
        options = self.options[name]
        if options.get("disabled"):
            raise PermissionError(
                "This protocol is disabled in the chat configuration."
            )
        if "unavailable" in options:
            raise Unavailable(options["unavailable"])
        return self.protocols[name]

    async def execute(
        self,
        protocol,
        size,
        path,
        data,
        question,
        notes,
        progress,
        *,
        seed=102729,
        researchers=None,
        inference=None,
    ):
        """Run a text task or a captured market and verify the log before returning."""
        if inference is None:
            backend, slots = (
                ("llama", 3) if self.local else remote_settings(protocol.models)
            )
            inference = Inference(
                protocol.routes
                or dict.fromkeys(protocol.models.values(), self.base_url),
                slots=slots,
                backend=backend,
            )
        inference.validate(protocol.models)
        backend = inference.backend
        await protocol.run(
            Run(
                data=data,
                directory=path,
                question=question,
                notes=notes,
                size=size,
                base_url=next(iter(inference.routes.values())),
                routes=dict(inference.routes),
                researchers=researchers,
                progress=progress,
                slots=inference.slots,
                backend=backend.copy() if isinstance(backend, dict) else backend,
                options=inference.options,
                seed=seed,
            )
        )
        return await asyncio.to_thread(completed, path)
