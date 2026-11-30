"""Offline outfit checks. Both model doubles and encoded fixtures stay in test directories."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from pipeline import install, models, orchestrator, outfit, outfit_assets, preflight, workflows
from pipeline.common import ROOT, atomic_json, config, load_data, paths, sha256
from pipeline.logging import Operation
from scripts import cli
from test_orchestrator import encode_test_video


@pytest.fixture
def job_path(tmp_path):
    folder = tmp_path / "jobs"
    folder.mkdir()
    job = {"prompt": "人物缓慢转身，保持全身入镜。"}
    for role in outfit.ROLES:
        job[role] = f"{role}.png"
        image = Image.new("RGB", (64, 96), "steelblue" if role == "background" else "red")
        image.save(folder / job[role])
    path = folder / "job.json"
    atomic_json(path, job)
    return path


def test_job_dry_run_works_outside_manifest_directory_and_leaves_runtime_unwritten(tmp_path, job_path):
    runtime = tmp_path / "runtime"
    command = [sys.executable, str(ROOT / "scripts/cli.py"), "--dry-run", "--job", str(job_path),
               "--set", f"workspace_root={runtime.as_posix()}"]
    options = {"cwd": tmp_path, "capture_output": True, "encoding": "utf-8", "env": {**os.environ, "PYTHONUTF8": "1"}}
    result = subprocess.run(command, **options)
    assert result.returncode == 0, result.stderr
    assert "480x832, 49 frames, 16 FPS" in result.stdout
    assert "bottom first" in result.stdout
    assert "人物缓慢转身" in result.stdout
    assert "GPU E2E: NOT RUN" in result.stdout
    assert not runtime.exists()

    (job_path.parent / "bottom.png").write_bytes(b"broken PNG")
    invalid = subprocess.run(command, **options)
    assert invalid.returncode != 0 and "bottom: invalid JPEG/PNG" in invalid.stderr
    assert not runtime.exists()


def test_job_and_original_workflows_deploy_separately(tmp_path, job_path):
    c = config(outfit=True)
    c["outfit_job"] = outfit.load_job(job_path)
    items = models.specifications(video_only=True)
    manifest = tmp_path / "wan.json"
    atomic_json(manifest, {"models": items})
    assert models.specifications(manifest, video_only=True) == items
    with pytest.raises(ValueError, match="exactly SDXL"):
        models.specifications(manifest)
    api = tmp_path / "api"
    workflows.prepare(config(), models.specifications(), tmp_path / "ui", api_destination=api)
    workflows.prepare(c, items, tmp_path / "ui", api_destination=api)
    assert sorted(p.name for p in api.glob("*.json")) == ["01_sdxl_txt2img_api.json", "02_wan22_i2v_api.json"]
    assert [p.name for p in (api / "outfit").glob("*.json")] == ["02_wan22_i2v_api.json"]
    assert load_data(api / "outfit/02_wan22_i2v_api.json")["8"]["inputs"]["height"] == 832


@pytest.mark.parametrize(("first", "portrait"), [("bottom", False), ("top", False), ("bottom", True)])
def test_worker_uses_previous_try_on_result_and_composites_real_png(tmp_path, job_path, monkeypatch, first, portrait):
    calls = []

    class Pose:
        def __init__(self, *, checkpoints_dir, device):
            assert Path(checkpoints_dir).name == "dwpose" and device == "cpu"

        def __call__(self, image, *, single):
            assert image.shape == (96, 64, 3) and not single
            landmarks = np.full((68, 2), -1.0)
            landmarks[36:42] = (0.40, 0.23)
            landmarks[42:48] = (0.60, 0.23)
            return {"bodies": {"subset": [list(range(18))]}, "faces": [landmarks]}

    class Parser:
        def __init__(self, *, model_id, device):
            assert Path(model_id).name == "human-parser" and device == "cuda"

        def predict(self, image):
            mask = np.zeros((image.height, image.width), dtype=np.uint8)
            mask[8:88, 18:46] = 1
            mask[16:32, 22:42] = 2
            return mask

    class TryOn:
        def __init__(self, *, weights_dir, device):
            self._setup_pose_model()
            self._setup_hp_model()

        def __call__(self, *, person_image, garment_image, category, garment_photo_type, num_timesteps, seed):
            assert garment_photo_type == "flat-lay" and num_timesteps == 30
            calls.append((category, person_image.getpixel((30, 40)), seed))
            color = "lime" if category == "tops" else "yellow"
            return SimpleNamespace(images=[Image.new("RGB", person_image.size, color)])

    monkeypatch.setitem(sys.modules, "fashn_vton", SimpleNamespace(TryOnPipeline=TryOn))
    monkeypatch.setitem(sys.modules, "fashn_vton.dwpose", SimpleNamespace(DWposeDetector=Pose))
    monkeypatch.setitem(sys.modules, "fashn_human_parser", SimpleNamespace(FashnHumanParser=Parser, LABELS_TO_IDS={"background": 0, "face": 2}))
    settings = config(outfit=True)["outfit"]
    settings["first"] = first
    output, request = tmp_path / "start.png", tmp_path / "outfit-request.json"
    data = {"images": outfit.load_job(job_path)["images"], "settings": settings,
            "weights": str(tmp_path / "weights"), "size": [64, 96], "output": str(output)}
    if portrait:
        reference = tmp_path / "body-reference.png"
        Image.new("RGB", (64, 96), "blue").save(reference)
        data["body_reference"] = {"path": str(reference), "sha256": sha256(reference)}
    atomic_json(request, data)
    outfit.render(request)
    other = "top" if first == "bottom" else "bottom"
    first_color = (255, 255, 0) if first == "bottom" else (0, 255, 0)
    first_input = (0, 0, 255) if portrait else (255, 0, 0)
    assert calls == [(f"{first}s", first_input, settings[f"{first}_seed"]),
                     (f"{other}s", first_color, settings[f"{other}_seed"])]
    with Image.open(output) as image:
        assert image.size == (64, 96)
        assert image.getpixel((0, 0)) == (70, 130, 180)
        assert image.getpixel((32, 48)) == ((0, 255, 0) if other == "top" else (255, 255, 0))
    assert all(stage["status"] == "PASSED" for stage in load_data(tmp_path / "outfit-stages.json").values())
    if portrait:
        with Image.open(tmp_path / "outfit-portrait.png") as image:
            assert image.getpixel((32, 24)) == (255, 0, 0)
            assert image.getpixel((32, 50)) == (0, 255, 0)


def test_pose_check_requires_one_person_and_lower_body():
    valid = list(range(18))
    outfit.require_full_person([valid])
    for subset in ([], [valid, valid]):
        with pytest.raises(ValueError, match="one visible person"):
            outfit.require_full_person(subset)
    for index in (8, 11, 9, 12):
        valid[index] = -1
    with pytest.raises(ValueError, match="lower body"):
        outfit.require_full_person([valid])


@pytest.mark.parametrize("portrait", [False, True])
def test_outfit_failure_resume_reuses_exact_opening_image(tmp_path, job_path, monkeypatch, portrait):
    workspace = tmp_path / "runtime"
    c = config(overrides=[f"workspace_root={workspace.as_posix()}", "video.width=64", "video.height=32",
                          "video.frames=5"], outfit=True)
    if portrait:
        atomic_json(job_path, {**load_data(job_path), "person_mode": "portrait"})
    c["outfit_job"] = outfit.load_job(job_path)
    c["outfit_identity"] = outfit_assets.identity()
    c["video"]["prompt"] = c["outfit_job"]["prompt"]
    items = models.specifications(video_only=not portrait)
    monkeypatch.setattr(outfit_assets, "verify", lambda _: {"packages": {"fake": "test"}})
    monkeypatch.setattr(orchestrator.preflight, "host", lambda *a, **kw: {"gpu": {"name": "OFFLINE"}})
    monkeypatch.setattr(orchestrator.preflight, "cuda", lambda: {"torch": "OFFLINE"})
    monkeypatch.setattr(orchestrator.server, "owned", lambda _: {"pid": 123})
    monkeypatch.setattr(orchestrator.server, "healthy", lambda _: True)

    class Monitor:
        peak, samples = None, 0

        def __init__(self, pid): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass

    monkeypatch.setattr(orchestrator, "MemoryMonitor", Monitor)
    real_validate = workflows.validate

    def validate(graph, info=None, **kwargs):
        if info and graph["7"]["class_type"] == "SaveImage":
            return
        real_validate({"7": graph["7"]} if info else graph, info, **kwargs)

    monkeypatch.setattr(workflows, "validate", validate)
    calls = {"body": 0, "render": 0, "video": 0, "cancel": 0}

    def render(settings, run_dir, image_path, state):
        calls["render"] += 1
        if portrait:
            assert state["body_reference"]["status"] == "PASSED"
            reference = state["body_reference"]["artifact"]
            assert Path(reference["path"]).name == "body-reference.png"
            assert sha256(reference["path"]) == reference["sha256"]
        outfit.save_png(Image.new("RGB", (64, 32), "red"), image_path)

    monkeypatch.setattr(orchestrator, "render_outfit", render)

    class Client:
        def __init__(self, settings): pass
        def require_idle(self): pass
        def free(self): pass
        def info(self):
            return {"LoadImage": {"input": {"required": {"image": [[]]}}, "output": ["IMAGE", "MASK"]}}

        def upload(self, image, subfolder):
            folder = workspace / "ComfyUI/input" / subfolder
            folder.mkdir(parents=True, exist_ok=True)
            (folder / image.name).write_bytes(image.read_bytes())
            return {"name": image.name, "subfolder": subfolder}

        def submit(self, graph):
            if graph["7"]["class_type"] == "SaveImage":
                assert portrait
                calls["body"] += 1
                self.body_prefix = graph["7"]["inputs"]["filename_prefix"]
                return "offline-body"
            assert graph["7"]["class_type"] == "LoadImage"
            assert graph["7"]["inputs"]["image"].endswith("/start.png")
            assert graph["5"]["inputs"]["text"] == c["outfit_job"]["prompt"]
            assert graph["8"]["inputs"]["start_image"] == ["7", 0]
            self.prefix = graph["12"]["inputs"]["filename_prefix"]
            calls["video"] += 1
            return "offline-video"

        def wait(self, prompt):
            if prompt == "offline-body":
                path = workspace / "output" / (self.body_prefix + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (768, 1344)).save(path)
                return {"outputs": {"7": {"images": [{"filename": path.name, "type": "output",
                            "subfolder": path.parent.relative_to(workspace / "output").as_posix()}]}}}
            if calls["video"] == 1:
                raise TimeoutError("synthetic video timeout")
            output = workspace / "output" / (self.prefix + ".mp4")
            encode_test_video(output)
            return {"outputs": {"12": {"images": [{"filename": output.name, "type": "output",
                        "subfolder": output.parent.relative_to(workspace / "output").as_posix()}]}}}

        def cancel(self, prompt):
            calls["cancel"] += 1
            return "interrupted"

        def request(self, method, route): return {}

    monkeypatch.setattr(orchestrator, "ComfyClient", Client)
    with pytest.raises(TimeoutError, match="synthetic video timeout"):
        orchestrator.execute(c, items)
    latest = workspace / "output/reports/e2e_report.json"
    before = load_data(latest)
    assert before["image"]["status"] == "PASSED" and before["video"]["status"] == "FAILED"
    image = Path(before["image"]["artifact"]["path"])
    original = image.read_bytes()
    image.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Saved image changed"):
        orchestrator.execute(c, items, before["run_id"])
    image.write_bytes(original)
    altered = deepcopy(c)
    altered["outfit_job"]["images"]["top"]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="configuration/models"):
        orchestrator.execute(altered, items, before["run_id"])
    state = orchestrator.execute(c, items, before["run_id"])
    assert state["status"] == "PASSED" and state["video"]["artifact"]["fully_decoded"]
    assert state["image"]["artifact"]["sha256"] == sha256(image) == before["image"]["artifact"]["sha256"]
    assert calls == {"body": int(portrait), "render": 1, "video": 2, "cancel": 1}


def test_asset_preparation_uses_pinned_revision_and_checks_hash(tmp_path, monkeypatch):
    c = config(overrides=[f"workspace_root={tmp_path.as_posix()}"])
    target = outfit_assets.asset_root(c) / "tryon" / "tiny.bin"
    payload = b"weights"
    asset = {"directory": "tryon", "file": "tiny.bin", "repo": "example/fixture", "revision": "a" * 40,
             "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    monkeypatch.setattr(outfit_assets, "assets", lambda: [asset])
    monkeypatch.setattr(outfit_assets, "package_versions", lambda: {"offline": "fixture"})
    commands, downloads = [], []
    monkeypatch.setattr(outfit_assets, "run", commands.append)

    def fetch(**kwargs):
        downloads.append(kwargs)
        target.parent.mkdir(parents=True)
        target.write_bytes(payload)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fetch))
    outfit_assets.prepare(c)
    outfit_assets.prepare(c)
    assert len(commands) == 3 and len(downloads) == 1
    assert downloads[0]["revision"] == asset["revision"] and not downloads[0]["token"]
    assert outfit_assets.verify(c)["packages"] == {"offline": "fixture"}
    target.write_bytes(b"changes")
    with pytest.raises(RuntimeError, match="Missing or changed outfit asset"):
        outfit_assets.verify(c)


@pytest.mark.parametrize("prepare_only", [True, False])
def test_outfit_cli_preparation_and_gpu_stages(tmp_path, job_path, monkeypatch, prepare_only):
    workspace = tmp_path / "runtime"
    commands, cuda_requirements = [], []

    class Child:
        stdout = []

        def __init__(self, command, **kwargs):
            commands.append(command)

        def wait(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", Child)
    monkeypatch.setattr(preflight, "host", lambda c, *, check_space, require_gpu: cuda_requirements.append(require_gpu))
    monkeypatch.setattr(install, "install", lambda c, *, require_cuda: cuda_requirements.append(require_cuda))
    monkeypatch.setattr(models, "verify_available", lambda c, items: None)
    c = config(overrides=[f"workspace_root={workspace.as_posix()}"], outfit=not prepare_only)
    if prepare_only:
        args = cli.parser().parse_args(["--prepare-outfit"])
    else:
        args = cli.parser().parse_args(["--gpu-validate", "--job", str(job_path), "--skip-download"])
        c["outfit_job"] = outfit.load_job(job_path)
    with Operation(workspace / "logs", "offline-test") as operation:
        cli.operate(args, c, models.specifications(video_only=not prepare_only), paths(c), operation)
    stages = [command[command.index("--stage") + 1] for command in commands]
    assert cuda_requirements == [not prepare_only, not prepare_only]
    if prepare_only:
        assert stages == ["outfit-assets"] and "--cuda" not in commands[0]
    else:
        assert stages == ["preflight", "outfit-assets", "download", "prepare", "start", "e2e"]
        assert all("--skip-download" in command for command in commands)
        assert "--cuda" in commands[0]
