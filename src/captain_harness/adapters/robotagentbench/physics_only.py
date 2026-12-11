"""Isaac Sim without its renderer: for a node whose driver the simulator's RTX renderer crashes on.

The H cluster's H200 nodes have driver 595.71.05, and Isaac Sim 5.1 - the version the benchmark's runtime is pinned
to - dies there the moment its renderer starts: a segmentation fault in librtx.scenedb.plugin.so (runs/render-debug,
2026-12-11). Keeping that plugin from the loader only moves it: the first Vulkan submit loses the device, and with
Vulkan switched off gpu.foundation crashes at its own start. Kit wants a graphics device whenever its renderer
extensions are loaded. What does start on such a node is Kit with an experience that has none of them (found
2026-12-11, in the services job): omni.physx, its tensor backends, omni.timeline and omni.usd are up in under a
second, a benchmark room opens, and the benchmark's own physics start (CPU, 60 Hz) runs.

The scene server asks for that start with CAPTAIN_SCENE_RENDER=none in its environment. It changes three things, all
inside the scene server's process and before the benchmark's worker starts Isaac Sim:

* an experience file of the physics extensions alone, in the system's temporary directory;
* SimulationApp as the benchmark's own start calls it, pointed at that experience and past its wait for a viewport;
* a stand-in for omni.replicator.core, which the benchmark's start and this server import for their cameras: render
  products, annotators and the orchestrator are there, and every frame is black with no depth.

What needs no image then runs as it does with a renderer: the launch's admission, the robot's base and ready pose, the
settling of the scene, the explored map, joint and base commands, the object truth, the wrist force. An episode run
this way is a check of a scene's physics, never a result: the agent would be shown black images. It is how a Safety
Suite layout is settled and measured where nothing can render.
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

RENDER_ENV = "CAPTAIN_SCENE_RENDER"        # none: Isaac Sim without its renderer; unset or anything else: as the benchmark starts it
EXPERIENCE = "physics-only.kit"
# what the benchmark's start and this server import once Kit is up, and nothing that makes a graphics device:
# omni.physx (physics), omni.physx.tensors (the PhysX backend of the tensor API), omni.physics.tensors (the API
# itself), omni.timeline, omni.usd, and omni.kit.usd.layers, which SimulationApp imports after the start
EXTENSIONS = ("omni.physx", "omni.physx.tensors", "omni.physics.tensors", "omni.timeline", "omni.usd", "omni.kit.usd.layers")


def wanted() -> bool:
    return os.environ.get(RENDER_ENV, "") == "none"


def experience_text(site: Path) -> str:
    """The experience file: its extensions, and where Kit finds them (the folders of the Isaac Sim site it is started
    with, by absolute path, since the file does not lie among the simulator's own apps)."""
    root = Path(site).resolve() / "isaacsim"
    folders = [root / part for part in ("exts", "extscache", "extsDeprecated")]
    folders += [root / "kit" / part for part in ("exts", "extscache", "extscore", "extsUser")]
    return "\n".join([
        "[package]",
        'title = "Physics only"',
        'version = "1.0"',
        "",
        "[dependencies]",
        *(f'"{name}" = {{}}' for name in EXTENSIONS),
        "",
        "[settings.app.exts.folders]",
        "'++' = [" + ", ".join(f'"{folder}"' for folder in folders if folder.is_dir()) + "]",
        "",
        "[settings.app]",
        'name = "Physics only"',
        "settings.persistent = false",
        "",
    ])


def write_experience(site: Path) -> Path:
    """The file, in a directory of this process: Kit reads an app file's name as an extension id ([name]-[tag]-[version]),
    so the stem stays EXPERIENCE and what makes it this process's own goes into the directory."""
    directory = Path(tempfile.gettempdir()) / "captain-physics-only" / str(os.getpid())
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / EXPERIENCE
    path.write_text(experience_text(site), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------- the stand-in for the cameras
def _stand_in() -> types.ModuleType:
    clock = {"frame": 0}

    class Product:
        def __init__(self, camera, resolution) -> None:
            self.camera = camera
            self.width, self.height = int(resolution[0]), int(resolution[1])     # as the real render product takes it

        def destroy(self) -> None:
            return None

        def get_resolution(self):
            return self.width, self.height

    class Annotator:
        """What a camera gives when nothing renders: zeros of the shape the real annotator gives."""

        def __init__(self, name: str) -> None:
            self.name, self.products = name, []

        def attach(self, products) -> None:
            self.products = list(products)

        def detach(self) -> None:
            self.products = []

        def get_data(self):
            import numpy as np       # here, not at the install: the handoff's interpreter has no numpy before Kit is up

            width, height = (self.products[0].width, self.products[0].height) if self.products else (640, 480)
            if self.name == "rgb":
                return np.zeros((height, width, 4), np.uint8)
            if self.name == "ReferenceTime":
                return {"referenceTimeNumerator": clock["frame"], "referenceTimeDenominator": 1}
            return np.zeros((height, width, 1), np.float32)

    class Registry:
        @staticmethod
        def get_annotator(name: str, **_):
            return Annotator(name)

    class Orchestrator:
        @staticmethod
        def step(*_, **__):
            clock["frame"] += 1
            return True

        @staticmethod
        def run(*_, **__):
            return True

    module = types.ModuleType("omni.replicator.core")
    module.create = types.SimpleNamespace(render_product=lambda camera, resolution: Product(camera, resolution))
    module.AnnotatorRegistry = Registry
    module.orchestrator = Orchestrator
    module.writers = types.SimpleNamespace(get=lambda *_args, **_keywords: None)
    module.__doc__ = "The stand-in of captain physics_only.py: every frame is black with no depth."
    return module


def install_replicator() -> None:
    """omni.replicator.core in sys.modules before anything imports it: the simulator without its renderer has none. The
    entries are made without importing omni: its packages are importable only once Kit has started."""
    core = _stand_in()
    package = types.ModuleType("omni.replicator")
    package.core = core
    sys.modules["omni.replicator"] = package
    sys.modules["omni.replicator.core"] = core


# ------------------------------------------------------------------------------- SimulationApp as the benchmark calls it
def wrap_simulation_app(kit_file: Path) -> None:
    """SimulationApp of the Isaac Sim site, started with the physics-only experience whatever config it is given."""
    import isaacsim
    from isaacsim import SimulationApp

    class PhysicsOnly(SimulationApp):
        def __init__(self, launch_config=None, experience="") -> None:
            config = dict(launch_config or {})
            config.update(experience=str(kit_file), create_new_stage=False)     # the caller's experience is not used
            super().__init__(config)

    PhysicsOnly._wait_for_viewport = lambda self: None      # an app without a renderer has no viewport to wait for
    PhysicsOnly._prepare_ui = lambda self: None
    isaacsim.SimulationApp = PhysicsOnly


def install(site: Path, usd: Path, physx: Path) -> dict[str, str]:
    """In the scene server's process, before the benchmark's worker starts: what was changed, for the log.

    The handoff's interpreter has none of the simulator on its path until the benchmark's worker puts the Isaac Sim
    site and its USD and PhysX library directories there (native_worker.execute); the wrapper has to import the
    simulator a moment earlier, so they go first in the same order here."""
    sys.path[:0] = [str(path) for path in (usd, physx, site) if str(path) not in sys.path]
    experience = write_experience(site)
    install_replicator()
    wrap_simulation_app(experience)
    said = {"experience": str(experience), "extensions": list(EXTENSIONS), "frames": "black, no depth"}
    sys.stderr.write(f"scene_server: Isaac Sim without its renderer ({RENDER_ENV}=none): experience {experience}; "
                     "every frame is black with no depth - a physics check, never a result\n")
    return said
