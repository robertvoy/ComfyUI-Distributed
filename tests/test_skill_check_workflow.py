"""The endpoint checker shipped with the agent skill."""
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "skills/comfyui-distributed/scripts/check_workflow.py"
_spec = importlib.util.spec_from_file_location("skill_check_workflow", _PATH)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)

INFO = {
    "Loader": {"python_module": "nodes", "input": {"required": {"ckpt_name": [["a.safetensors"]]}}},
    "Sampler": {"python_module": "nodes", "input": {"required": {
        "model": ["MODEL"], "seed": ["INT", {}], "mode": ["COMBO", {"options": ["fast"]}]}}},
    "Tint": {"python_module": "custom_nodes.TintPack", "input": {"required": {"image": ["IMAGE"]}}},
    "LoadImage": {"python_module": "nodes", "input": {"required": {"image": [["x.png"], {"image_upload": True}]}}},
    "LoadVideo": {"python_module": "nodes", "input": {"required": {"file": [["v.mp4"], {"video_upload": True}]}}},
    "OtherVideoLoader": {"python_module": "nodes", "input": {"required": {"file": [["v.mp4"], {"video_upload": True}]}}},
}


def workflow(**changes):
    graph = {
        "1": {"class_type": "Loader", "inputs": {"ckpt_name": "a.safetensors"}},
        "2": {"class_type": "Sampler", "inputs": {"model": ["1", 0], "seed": ["5", 0], "mode": "fast"}},
        "3": {"class_type": "Tint", "inputs": {"image": ["2", 0]}},
        "4": {"class_type": "DistributedCollector", "inputs": {"images": ["3", 0], "load_balance": False}},
        "5": {"class_type": "DistributedSeed", "inputs": {"seed": 1}},
        "6": {"class_type": "OnlyOnTheMaster", "inputs": {"images": ["4", 0]}},
    }
    graph.update(changes)
    return graph


def test_complete_workflow_lists_what_the_endpoint_needs():
    packs, files, problems, _ = checker.check(workflow(), INFO)
    assert packs == {"TintPack": {"Tint"}}
    assert files == ["a.safetensors  (Loader.ckpt_name)"]
    assert problems == []  # neither the seed node nor the downstream node runs remotely


@pytest.mark.parametrize("node, expected", [
    ({"1": {"class_type": "Loader", "inputs": {"ckpt_name": "b.safetensors"}}}, "b.safetensors"),
    ({"1": {"class_type": "Unknown", "inputs": {}}}, "isn't installed"),
    ({"1": {"class_type": "Loader", "inputs": {}}}, "needs 'ckpt_name'"),
    ({"1": {"class_type": "OtherVideoLoader", "inputs": {"file": "v.mp4"}}}, "can't be sent"),
])
def test_missing_requirements_are_reported(node, expected):
    problems = checker.check(workflow(**node), INFO)[2]
    assert len(problems) == 1 and expected in problems[0]


def test_models_on_a_volume_are_listed_but_other_problems_still_fail():
    graph = workflow(**{"1": {"class_type": "Loader", "inputs": {"ckpt_name": "b.safetensors"}},
                        "3": {"class_type": "Unknown", "inputs": {"image": ["2", 0]}}})
    _, files, problems, notes = checker.check(graph, INFO, models_on_volume=True)
    assert files == ["b.safetensors  (Loader.ckpt_name)"] and any("network volume" in note for note in notes)
    assert len(problems) == 1 and "isn't installed" in problems[0]


def test_new_style_dropdowns_are_checked():
    bad = {"2": {"class_type": "Sampler", "inputs": {"model": ["1", 0], "seed": 1, "mode": "slow"}}}
    assert "'slow'" in checker.check(workflow(**bad), INFO)[2][0]


def test_input_images_do_not_need_to_be_in_the_image():
    graph = workflow(**{"1": {"class_type": "LoadImage", "inputs": {"image": "mine.png"}}})
    _, _, problems, notes = checker.check(graph, INFO)
    assert problems == [] and any("mine.png is sent with each job" in note for note in notes)


def test_video_and_audio_workflows_name_the_settings_they_need():
    graph = workflow(**{"1": {"class_type": "LoadVideo", "inputs": {"file": "v.mp4"}}})
    graph["4"]["inputs"]["audio"] = ["1", 1]
    _, _, problems, notes = checker.check(graph, INFO)
    text = " ".join(notes)
    assert problems == [] and "Typed media v1" in text and "h264" in text
    graph["4"]["inputs"]["transfer_format"] = "h264"
    assert "set transfer_format" not in " ".join(checker.check(graph, INFO)[3])
    del graph["4"]["inputs"]["images"]
    assert set(checker.endpoint_nodes(graph)) == {"1"}


@pytest.mark.parametrize("graph, expected", [
    ({"nodes": [], "links": []}, "API workflow"),
    ({"1": {"class_type": "Loader", "inputs": {}}}, "Add a Distributed Collector"),
    (workflow(**{"7": {"class_type": "UltimateSDUpscaleDistributed", "inputs": {}}}), "can't be used"),
    (workflow(**{"4": {"class_type": "DistributedCollector",
                       "inputs": {"load_balance": False}}}), "Connect images or audio"),
])
def test_unsupported_workflows_are_refused(graph, expected):
    with pytest.raises(ValueError, match=expected):
        checker.endpoint_nodes(graph)
