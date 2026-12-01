import re
import secrets
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import Any

import yaml

from inspect_ai._util.error import PrerequisiteError

from ..compose import ComposeConfig, is_dockerfile
from ..environment import SandboxEnvironmentConfigType
from .config import (
    COMPOSE_DOCKERFILE_YAML,
    auto_compose_file,
    ensure_auto_compose_file,
    find_compose_file,
    resolve_compose_file,
    sandbox_settings,
)
from .mounts import validate_generated_host_paths

logger = getLogger(__name__)

TRACE_DOCKER = "Docker"

# Lowercase Crockford base32 avoids ambiguous letters in user-facing names.
_PROJECT_ID_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"


@dataclass
class ComposeProject:
    name: str
    config: str | None
    sample_id: int | str | None
    epoch: int | None
    env: dict[str, str] | None

    @classmethod
    async def create(
        cls,
        name: str,
        config: SandboxEnvironmentConfigType | None,
        *,
        sample_id: int | str | None = None,
        epoch: int | None = None,
        env: dict[str, str] | None = None,
    ) -> "ComposeProject":
        import os

        # resolve config to full path if we have one
        config_path = None
        if isinstance(config, str):
            config_path = Path(config).resolve()
        elif isinstance(config, ComposeConfig):
            data = config.model_dump(mode="json", by_alias=True, exclude_none=True)
            validate_generated_host_paths(data)
            # serialize ComposeConfig to YAML and write to auto-compose file
            config_yaml = yaml.dump(data, default_flow_style=False, sort_keys=False)
            # Use project name for unique file, resolve paths against CWD
            config = auto_compose_file(config_yaml, name, base_dir=os.getcwd())
        elif config is not None:
            raise ValueError(
                f"Unsupported config type: {type(config)}. Expected str or ComposeConfig."
            )

        # if its a Dockerfile, then config is the auto-generated .compose.yaml
        if config_path and is_dockerfile(config_path.name):
            config = auto_compose_file(
                COMPOSE_DOCKERFILE_YAML.format(dockerfile=config_path.name),
                name,
                base_dir=config_path.parent.resolve().as_posix(),
            )

        # if its another config file, just take its path
        elif config_path:
            config = config_path.as_posix()

        # no config passed, look for 'auto-config' (compose.yaml, Dockerfile, etc.)
        elif config is None:
            config = resolve_compose_file(project_name=name)

        # this could be a cleanup where docker has tracked a .compose.yaml file
        # as part of its ConfigFiles and passed it back to us -- we in the
        # meantime have cleaned it up so we re-create it here as required
        ensure_auto_compose_file(config, name)

        # return project
        return ComposeProject(name, config, sample_id=sample_id, epoch=epoch, env=env)

    def __init__(
        self,
        name: str,
        config: str | None,
        sample_id: int | str | None,
        epoch: int | None,
        env: dict[str, str] | None,
    ) -> None:
        self.name = name
        self.config = config
        self.sample_id = sample_id
        self.epoch = epoch
        self.env = env

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ComposeProject):
            return NotImplemented
        else:
            return self.name == other.name


SANDBOX_SETTINGS_KEY = "x-inspect_docker_sandbox"


def load_sandbox_settings(
    config: SandboxEnvironmentConfigType | None,
) -> dict[str, Any] | None:
    """Load the x-inspect_docker_sandbox section of a sandbox config.

    Returns None for a bare Dockerfile, when no compose file is found, or when
    the config has no such section.
    """
    # compose config written in Python, already in memory
    if isinstance(config, ComposeConfig):
        raw = config.model_dump(mode="json", by_alias=True, exclude_none=True)
        return sandbox_settings(raw) if SANDBOX_SETTINGS_KEY in raw else None

    # a path the user gave us, or none given, so look in the cwd like Docker does
    path = config if isinstance(config, str) else find_compose_file()
    if path is None or is_dockerfile(Path(path).name) or not Path(path).exists():
        return None

    with open(path) as f:
        text = f.read()
    try:
        section = _construct_top_level_value(text, SANDBOX_SETTINGS_KEY)
    except yaml.constructor.ConstructorError as ex:
        raise PrerequisiteError(
            f"Compose tags such as !reset or !override can't be used inside "
            f"{SANDBOX_SETTINGS_KEY} ({path}). Give project_prefix and the "
            f"other settings plain values.\n\n{ex}"
        ) from ex
    if section is None:
        return None
    return sandbox_settings({SANDBOX_SETTINGS_KEY: section})


def _construct_top_level_value(text: str, key: str) -> Any:
    """Load the value of one top-level key of a YAML mapping, ignoring the rest.

    Docker Compose extends YAML with its own tags (`!reset`, `!override`) that
    `yaml.safe_load` rejects. Only `key` is loaded here, so tags elsewhere in
    the file are never interpreted (Docker parses them itself).

    `yaml.compose` parses the text into a tree of nodes (`MappingNode`,
    `SequenceNode`, `ScalarNode`) without interpreting any tag, so no tag can
    fail at this point; anchors and aliases (`&x` / `*x`) are already resolved
    in the tree. The value node for `key` is then serialized back to YAML and
    loaded with `yaml.safe_load`, so a tag inside that value still raises.

    A `key` brought in by a top-level merge key (`<<: *anchor`) is not found:
    merging is applied when a mapping is loaded, and the root isn't loaded.

    Returns None when the document isn't a mapping or has no `key`.

    Raises:
        yaml.YAMLError: The text isn't a single valid YAML document, or `key`'s
            value contains a tag `yaml.safe_load` can't load.
    """
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    if not isinstance(root, yaml.MappingNode):
        return None
    # a MappingNode's value is a list of (key node, value node) pairs
    for key_node, value_node in root.value:
        if isinstance(key_node, yaml.ScalarNode) and key_node.value == key:
            return yaml.safe_load(yaml.serialize(value_node))
    return None


def config_project_prefix(config: SandboxEnvironmentConfigType | None) -> str | None:
    """The project name prefix from x-inspect_docker_sandbox.project_prefix.

    Returns None when the config doesn't set one ("inspect" is then used).
    """
    settings = load_sandbox_settings(config)
    if settings is None:
        return None
    prefix = settings.get("project_prefix")
    if prefix is None:
        return None
    if not isinstance(prefix, str) or not re.fullmatch(r"[a-z\d][a-z\d\-_]*", prefix):
        raise PrerequisiteError(
            "x-inspect_docker_sandbox.project_prefix must be a literal string of "
            "lowercase letters, digits, '-' or '_', starting with a letter or digit."
        )
    return prefix


def task_project_name(task: str, prefix: str | None = None) -> str:
    """Name a Compose project with 80 random bits to avoid sandbox collisions."""
    # ensure that task conforms to docker project name constraints
    task = task.lower()
    task = re.sub(r"[^a-z\d\-_]", "-", task)
    task = re.sub(r"-+", "-", task)
    if len(task) == 0:
        task = "task"

    suffix = "".join(secrets.choice(_PROJECT_ID_ALPHABET) for _ in range(16))
    # _- breaks docker project name constraints so we strip trailing underscores.
    return f"{prefix or 'inspect'}-{task[:12].rstrip('_')}-i{suffix}"


def is_inspect_project(name: str, prefix: str = "inspect") -> bool:
    """Whether a Compose project name was generated by `task_project_name`."""
    pattern = rf"^{re.escape(prefix)}-[a-z\d\-_]*-i[a-z\d]{{6,}}$"
    return re.match(pattern, name) is not None
