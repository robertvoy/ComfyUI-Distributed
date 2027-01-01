"""Load the real Ultimate SD Upscale Distributed modules on the CPU with ComfyUI stubbed.

Each call builds a private package (its own module objects, its own server event
loop thread), so tests never share state with each other or with other suites.
"""
import asyncio
import importlib
import itertools
import os
import sys
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_COUNTER = itertools.count()


class _Routes:
    def __getattr__(self, _method):
        return lambda *_a, **_k: (lambda fn: fn)


class Interrupted(Exception):
    """Stand-in for comfy.model_management.InterruptProcessingException."""


class Harness:
    def __init__(self, modules, loop, thread, prompt_server, model_management):
        self.modules = modules
        self.loop = loop
        self.prompt_server = prompt_server
        self.model_management = model_management
        self._thread = thread

    def __getitem__(self, name):
        return self.modules[name]

    def run(self, coro, timeout=10):
        """Run a coroutine on the harness server loop from the test thread."""
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(5)


def load(*names):
    """Import ``names`` (dotted, relative to the repository root) with ComfyUI stubbed."""
    pkg = f"dist_usdu_harness_{os.getpid()}_{id(_COUNTER)}_{next(_COUNTER)}"
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    prompt_server = types.SimpleNamespace(routes=_Routes(), loop=loop)
    interrupted = {"value": False}

    def _check_interrupt():
        if interrupted["value"]:
            raise Interrupted()

    model_management = types.SimpleNamespace(
        processing_interrupted=lambda: interrupted["value"],
        throw_exception_if_processing_interrupted=_check_interrupt,
        InterruptProcessingException=Interrupted,
        interrupted=interrupted,
    )
    comfy = types.ModuleType("comfy")
    comfy.model_management = model_management

    class _KSampler:
        SAMPLERS = ["euler"]
        SCHEDULERS = ["normal"]

    comfy.samplers = types.SimpleNamespace(KSampler=_KSampler)

    stubs = {
        "server": types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=prompt_server)),
        "execution": types.ModuleType("execution"),
        "comfy": comfy,
        "comfy.model_management": model_management,
        "comfy.samplers": comfy.samplers,
    }
    root = types.ModuleType(pkg)
    root.__path__ = [str(ROOT)]
    stubs[pkg] = root
    for sub in ("utils", "upscale", "upscale.modes", "nodes", "api"):
        module = types.ModuleType(f"{pkg}.{sub}")
        module.__path__ = [str(ROOT / sub.replace(".", "/"))]
        stubs[f"{pkg}.{sub}"] = module

    # Swap in only the stubs (not patch.dict over all of sys.modules): third-party
    # modules first imported while loading (torchvision, torch._dynamo, ...) must
    # stay cached, or a later re-import repeats their one-time registrations.
    # Other suites leave stand-in aiohttp modules behind; use the real package
    # while loading and put theirs back afterwards.
    saved = {name: module for name, module in sys.modules.items()
             if name.split(".")[0] == "aiohttp" and getattr(module, "__file__", None) is None}
    for name in saved:
        del sys.modules[name]
    for name in stubs:
        saved.setdefault(name, sys.modules.get(name))
    sys.modules.update(stubs)
    modules = {}
    try:
        for name in names:
            modules[name] = importlib.import_module(f"{pkg}.{name}")
        helpers = sys.modules.get(f"{pkg}.utils.async_helpers")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for name in [name for name in sys.modules if name.startswith(pkg + ".")]:
            del sys.modules[name]
    if helpers is not None:
        # get_server_loop() imports ``server`` at call time; point it at this loop.
        helpers.get_server_loop = lambda: loop
    return Harness(modules, loop, thread, prompt_server, model_management)
