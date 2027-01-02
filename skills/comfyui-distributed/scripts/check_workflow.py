#!/usr/bin/env python3
"""Check whether a ComfyUI can run the part of a workflow sent to a Serverless endpoint.

Use a running ComfyUI:      check_workflow.py workflow_api.json --url http://127.0.0.1:8188
Start one on the CPU first: check_workflow.py workflow_api.json --comfy /comfyui

Nothing is queued or generated. Exits with 1 if something is missing.
Needs only Python, so it can run inside a Docker build.
"""
import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

MODEL_TYPES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx"}
# Distributed replaces these with plain values before it sends the job.
VALUE_NODES = {"DistributedSeed", "DistributedValue", "DistributedModelName"}


def is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], (str, int)) and type(value[1]) is int


def endpoint_nodes(graph):
    """Return the nodes that run on the endpoint: everything feeding a Distributed Collector."""
    if not isinstance(graph, dict) or not graph or not all(
        isinstance(node, dict) and "class_type" in node for node in graph.values()
    ):
        raise ValueError("This isn't an API workflow. In ComfyUI, use File > Export (API).")
    for node_id, node in graph.items():
        name = node["class_type"].lower()
        if node["class_type"] not in VALUE_NODES | {"DistributedCollector"} and (
            "distributed" in name or "batchdivider" in name
        ):
            raise ValueError(f"Node {node_id} ({node['class_type']}) can't be used with a Serverless endpoint.")
    collectors = [node for node in graph.values() if node["class_type"] == "DistributedCollector"]
    if not collectors:
        raise ValueError("Add a Distributed Collector after VAE Decode, then export the workflow again.")
    pending = []
    for node in collectors:
        inputs = node.get("inputs", {})
        connected = [str(inputs[name][0]) for name in ("images", "audio") if is_link(inputs.get(name))]
        if not connected:
            raise ValueError("Connect images or audio to the Distributed Collector.")
        pending += connected
    needed = {}
    while pending:
        node_id = pending.pop()
        if node_id in needed:
            continue
        if node_id not in graph:
            raise ValueError(f"The workflow links to node {node_id}, which doesn't exist.")
        node = graph[node_id]
        if node["class_type"] == "DistributedCollector":
            raise ValueError("One Distributed Collector can't feed another.")
        if node["class_type"] in VALUE_NODES:
            continue
        needed[node_id] = node
        pending += [str(value[0]) for value in node.get("inputs", {}).values() if is_link(value)]
    return needed


def choices(spec):
    """Return a dropdown's options in either ComfyUI format, or None if it isn't a dropdown."""
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1].get("options"), list):
        return spec[1]["options"]
    return None


def check(graph, object_info, models_on_volume=False):
    """Return (custom node packs, files used, problems, things to check by hand)."""
    packs, files, problems, notes = {}, [], [], []
    for node_id, node in sorted(graph.items()):
        if node["class_type"] == "DistributedCollector":
            inputs = node.get("inputs", {})
            if is_link(inputs.get("audio")):
                notes.append(f"node {node_id}: returns audio; needs the Typed media v1 profile")
            if is_link(inputs.get("images")) and inputs.get("transfer_format") not in {"h264", "h265", "av1"}:
                notes.append(f"node {node_id}: if this workflow makes video, set transfer_format to h264")
    for node_id, node in sorted(endpoint_nodes(graph).items()):
        kind, inputs = node["class_type"], node.get("inputs", {})
        info = object_info.get(kind)
        label = f"node {node_id} ({kind})"
        if info is None:
            problems.append(f"{label}: this node isn't installed")
            continue
        module = info.get("python_module", "")
        if module.startswith("custom_nodes."):
            packs.setdefault(module.split(".")[1], set()).add(kind)
        elif module.startswith("comfy_api_nodes"):
            notes.append(f"{label}: uses a paid Comfy.org service and needs its own API key")
        required = info.get("input", {}).get("required") or {}
        specs = {**(info.get("input", {}).get("optional") or {}), **required}
        for name, spec in required.items():
            # COMFY_* inputs grow or change, so the workflow stores them under other names.
            if name not in inputs and not str(spec[0]).startswith("COMFY_"):
                problems.append(f"{label}: needs '{name}', so its version probably doesn't match")
        for name, value in inputs.items():
            if is_link(value):
                source = graph.get(str(value[0]), {}).get("class_type")
                if source in VALUE_NODES - {"DistributedSeed"}:
                    notes.append(f"{label}: {name} comes from {source}; check its values by hand")
                continue
            spec = specs.get(name)
            if spec is None:
                notes.append(f"{label}: couldn't check '{name}'")
                continue
            options = choices(spec)
            settings = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if settings.get("image_upload"):
                notes.append(f"{label}: {value} is sent with each job")
            elif any(key.endswith("_upload") and on is True for key, on in settings.items()):
                if kind in {"LoadAudio", "LoadVideo"}:
                    notes.append(f"{label}: {value} is sent with each job; needs the Typed media v1 profile")
                else:
                    problems.append(f"{label}: {value} can't be sent; use ComfyUI's own Load Image, Audio or Video")
            elif options is not None and not isinstance(value, list):
                is_model = isinstance(value, str) and Path(value).suffix.lower() in MODEL_TYPES
                if is_model:
                    files.append(f"{value}  ({kind}.{name})")
                if value not in options:
                    if is_model and models_on_volume:
                        notes.append(f"{label}: {value} must be on the network volume")
                    else:
                        problems.append(f"{label}: {name} '{value}' isn't available")
    return packs, files, problems, notes


def get(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def start_and_get(folder):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryFile("w+") as log:
        process = subprocess.Popen(
            [sys.executable, "main.py", "--cpu", "--disable-auto-launch", "--port", str(port)],
            cwd=folder, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.time() + 600
            while time.time() < deadline and process.poll() is None:
                try:
                    return get(f"http://127.0.0.1:{port}/object_info")
                except OSError:
                    time.sleep(1)
            log.seek(0)
            raise RuntimeError("ComfyUI didn't start:\n" + log.read()[-4000:])
        finally:
            # Custom node import errors are only in this log.
            log.seek(0)
            failed = [line.rstrip() for line in log if "IMPORT FAILED" in line or "ModuleNotFoundError" in line]
            if failed:
                print("From ComfyUI's startup log:", *failed, sep="\n  ")
            process.terminate()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workflow", type=Path)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--url", help="address of a running ComfyUI")
    where.add_argument("--comfy", type=Path, help="ComfyUI folder to start on the CPU")
    parser.add_argument("--models-on-volume", action="store_true",
                        help="list missing model files instead of failing, because they're on a network volume")
    args = parser.parse_args()
    try:
        graph = json.loads(args.workflow.read_text(encoding="utf-8"))
        endpoint_nodes(graph)
        object_info = get(args.url.rstrip("/") + "/object_info") if args.url else start_and_get(args.comfy)
        packs, files, problems, notes = check(graph, object_info, args.models_on_volume)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"FAILED: {error}")
        return 1
    for title, rows in (
        ("Custom node packs", [f"{name}: {', '.join(sorted(kinds))}" for name, kinds in sorted(packs.items())]),
        ("Model files", sorted(set(files))),
        ("Check by hand", notes),
        ("Missing", problems),
    ):
        if rows:
            print(f"{title}:", *rows, sep="\n  ")
    print(f"FAILED: {len(problems)} missing" if problems else "OK: this ComfyUI has every node and option it needs")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
