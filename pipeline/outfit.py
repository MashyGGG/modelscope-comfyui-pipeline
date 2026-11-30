"""Load a four-image job and render the Wan start image in a separate process."""
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import time
import uuid

from .common import atomic_json, load_data


ROLES = ("background", "person", "top", "bottom")
MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 24_000_000


def source_bytes(path, role):
    try:
        if not path.is_file():
            raise ValueError("expected a regular image file")
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"{role}: could not read {path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{role}: {path}: {exc}") from exc
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError(f"{role}: expected a nonempty image of at most {MAX_BYTES // 1024**2} MiB")
    return data


def load_job(path):
    path = Path(path).resolve()
    try:
        job = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load outfit job {path}: {exc}") from exc
    if not isinstance(job, dict):
        raise ValueError("Outfit job must be a JSON object")
    fields = set((*ROLES, "prompt"))
    missing, unknown = fields - job.keys(), job.keys() - fields - {"person_mode"}
    if missing or unknown:
        raise ValueError(f"Outfit job fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
    for name, value in job.items():
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"{name}: expected a nonempty string")
    mode = job.get("person_mode", "full_body")
    if mode not in ("full_body", "portrait"):
        raise ValueError("person_mode must be full_body or portrait")
    images = {}
    for role in ROLES:
        source = (path.parent / job[role]).resolve()
        images[role] = {"path": str(source), "sha256": hashlib.sha256(source_bytes(source, role)).hexdigest()}
    result = {"images": images, "prompt": job["prompt"].strip()}
    if mode == "portrait":
        result["person_mode"] = mode
    return result


def uses_portrait(c):
    return c.get("outfit_job", {}).get("person_mode") == "portrait"


def validate_settings(settings):
    if not isinstance(settings, dict) or settings.keys() != {"first", "bottom_seed", "top_seed", "steps", "person_scale", "feather"}:
        raise ValueError("Invalid outfit settings; see config/outfit.defaults.yaml")
    if settings["first"] not in ("bottom", "top"):
        raise ValueError("outfit.first must be bottom or top")
    for name, minimum, maximum in (("bottom_seed", 0, 2**32 - 1), ("top_seed", 0, 2**32 - 1), ("steps", 2, 100)):
        value = settings[name]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"outfit.{name} must be an integer in {minimum}..{maximum}")
    for name, minimum, maximum in (("person_scale", 0.4, 0.92), ("feather", 0, 8)):
        value = settings[name]
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            raise ValueError(f"outfit.{name} must be in {minimum}..{maximum}")


def load_image(entry, role):
    try:
        from PIL import Image, ImageCms, ImageOps
    except ImportError as exc:
        raise RuntimeError("Outfit image validation requires Pillow==11.3.0; use the prepared Python or install Pillow") from exc

    data = source_bytes(Path(entry["path"]), role)
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"{role}: source image changed after job validation")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"exceeds {MAX_PIXELS:,} decoded pixels")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("expected a still image")
            image.verify()
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            oriented = ImageOps.exif_transpose(image)
            rgba = oriented.convert("RGBA")
            alpha = rgba.getchannel("A")
            if not alpha.getbbox():
                raise ValueError("image is fully transparent")
            rgb = rgba.convert("RGB")
            if profile := oriented.info.get("icc_profile"):
                colors = oriented if oriented.mode in ("RGB", "L", "CMYK") else rgb
                rgb = ImageCms.profileToProfile(colors, BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB")
            canvas = Image.new("RGB", rgb.size, "white")
            canvas.paste(rgb, mask=alpha)
            return canvas
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, ImageCms.PyCMSError) as exc:
        raise ValueError(f"{role}: invalid JPEG/PNG {entry['path']}: {exc}") from exc


def save_png(image, path):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        image.save(temp, format="PNG")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def compose(background, person, mask, size, settings):
    from PIL import Image, ImageChops, ImageFilter, ImageOps

    box = mask.getbbox()
    if not box:
        raise ValueError("person: empty foreground mask after try-on")
    person, mask = person.crop(box), mask.crop(box)
    width, height = size
    scale = min(height * settings["person_scale"] / person.height, width * 0.9 / person.width)
    subject_size = (max(1, round(person.width * scale)), max(1, round(person.height * scale)))
    foreground = person.resize(subject_size, Image.Resampling.LANCZOS)
    mask = mask.resize(subject_size, Image.Resampling.LANCZOS)
    position = ((width - foreground.width) // 2, round(height * 0.95) - foreground.height)
    canvas = ImageOps.fit(background, size, Image.Resampling.LANCZOS)
    feather = settings["feather"]
    if feather:
        # Soften inwards to keep the old background outside the silhouette.
        border = math.ceil(feather * 3)
        blurred = ImageOps.expand(mask, border).filter(ImageFilter.GaussianBlur(feather))
        mask = ImageChops.multiply(mask, blurred.crop((border, border, border + mask.width, border + mask.height)))
    canvas.paste(foreground, position, mask)
    return canvas


def require_full_person(subset):
    rows = [row for row in subset if sum(point >= 0 for point in row) >= 4]
    if len(rows) != 1:
        raise ValueError(f"person: expected one visible person, found {len(rows)}")
    body = rows[0]
    groups = ((0, 14, 15, 16, 17), (2, 5), (8, 11), (9, 12))
    if not all(any(body[index] >= 0 for index in group) for group in groups):
        raise ValueError("person: face, shoulders, hips and lower body must be visible")


def detect_pose(detector, image):
    import numpy as np

    preview = image.copy()
    preview.thumbnail((1024, 1024))
    return detector(np.asarray(preview)[..., ::-1], single=False)


def face_eyes(poses, size, label):
    width, height = size
    faces = []
    for face in poses["faces"]:
        eyes = []
        for eye in (face[36:42], face[42:48]):
            valid = [complex(float(x) * width, float(y) * height) for x, y in eye if 0 <= x <= 1 and 0 <= y <= 1]
            if len(valid) >= 3:
                eyes.append(sum(valid) / len(valid))
        if len(eyes) == 2 and abs(eyes[1] - eyes[0]) >= 4:
            faces.append(eyes)
    if len(faces) != 1:
        raise ValueError(f"{label}: expected one visible face with both eyes")
    return faces[0]


def apply_portrait(portrait, portrait_mask, person, person_mask, source_eyes, target_eyes):
    from PIL import Image, ImageChops, ImageFilter

    if not portrait_mask.getbbox():
        raise ValueError("person: no face region found in the portrait")
    # Map each output pixel back into the portrait, matching position, scale and tilt at the eyes.
    factor = (source_eyes[1] - source_eyes[0]) / (target_eyes[1] - target_eyes[0])
    offset = source_eyes[0] - factor * target_eyes[0]
    transform = (factor.real, -factor.imag, offset.real, factor.imag, factor.real, offset.imag)
    face = portrait.transform(person.size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC)
    alpha = portrait_mask.transform(person.size, Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR)
    if not ImageChops.multiply(alpha, person_mask).getbbox():
        raise ValueError("person: portrait face could not be aligned to the try-on result")
    feather = max(1, round(abs(target_eyes[1] - target_eyes[0]) * 0.06))
    alpha = ImageChops.multiply(alpha.filter(ImageFilter.GaussianBlur(feather)), person_mask)
    return Image.composite(face, person, alpha)


def render(request_path):
    request = load_data(request_path)
    evidence = request_path.with_name("outfit-stages.json")
    stages = {}

    @contextmanager
    def stage(name):
        started = time.monotonic()
        record = stages[name] = {"status": "RUNNING"}
        atomic_json(evidence, stages)
        print(f"[START] Outfit {name}", flush=True)
        try:
            yield record
        except BaseException as exc:
            record.update(status="FAILED", error=str(exc) or type(exc).__name__)
            raise
        else:
            record["status"] = "PASSED"
            print(f"[PASS] Outfit {name}", flush=True)
        finally:
            record["seconds"] = round(time.monotonic() - started, 3)
            atomic_json(evidence, stages)

    with stage("input"):
        images = {role: load_image(entry, role) for role, entry in request["images"].items()}
        portrait = images["person"] if "body_reference" in request else None
        person = load_image(request["body_reference"], "body reference") if portrait is not None else images["person"]
    with stage("pose"):
        from fashn_vton.dwpose import DWposeDetector

        weights = Path(request["weights"])
        pose = DWposeDetector(checkpoints_dir=str(weights / "tryon/dwpose"), device="cpu")
        require_full_person(detect_pose(pose, person)["bodies"]["subset"])
        if portrait is not None:
            portrait = portrait.copy()
            portrait.thumbnail((1024, 1024))
            source_eyes = face_eyes(detect_pose(pose, portrait), portrait.size, "portrait")
    with stage("models"):
        from fashn_vton import TryOnPipeline
        from fashn_human_parser import FashnHumanParser, LABELS_TO_IDS

        class LocalTryOn(TryOnPipeline):
            def _setup_pose_model(self):
                self.pose_model = pose

            def _setup_hp_model(self):
                self.hp_model = FashnHumanParser(model_id=str(weights / "human-parser"), device="cuda")

        pipeline = LocalTryOn(weights_dir=str(weights / "tryon"), device="cuda")
    settings = request["settings"]
    order = ("bottom", "top") if settings["first"] == "bottom" else ("top", "bottom")
    for role in order:
        with stage(role) as result:
            result.update(seed=settings[f"{role}_seed"], category=f"{role}s")
            person = pipeline(person_image=person, garment_image=images[role], category=result["category"],
                              garment_photo_type="flat-lay", num_timesteps=settings["steps"],
                              seed=result["seed"]).images[0]
            path = request_path.with_name(f"outfit-{role}.png")
            save_png(person, path)
            result["path"] = str(path)
    with stage("mask") as result:
        from PIL import Image

        labels = pipeline.hp_model.predict(person)
        mask = Image.fromarray((labels != LABELS_TO_IDS["background"]).astype("uint8") * 255)
        path = request_path.with_name("outfit-mask.png")
        save_png(mask, path)
        result["path"] = str(path)
    if portrait is not None:
        with stage("portrait") as result:
            target_eyes = face_eyes(detect_pose(pose, person), person.size, "try-on result")
            face = pipeline.hp_model.predict(portrait) == LABELS_TO_IDS["face"]
            face_mask = Image.fromarray(face.astype("uint8") * 255)
            person = apply_portrait(portrait, face_mask, person, mask, source_eyes, target_eyes)
            path = request_path.with_name("outfit-portrait.png")
            save_png(person, path)
            result["path"] = str(path)
    with stage("composite") as result:
        start = compose(images["background"], person, mask, request["size"], settings)
        save_png(start, Path(request["output"]))
        result["path"] = request["output"]


if __name__ == "__main__":
    render(Path(sys.argv[1]))
