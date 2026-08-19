import hashlib
import json
import math
import re
from collections import Counter
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()


REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = {
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
}

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")

MODEL_CARD_PREFIX = "<!-- tds-model-card "
MODEL_CARD_SUFFIX = "-->"


def utf8_bytes(value: Any):
    """
    Convert a JSON string into its exact UTF-8 bytes.

    Returns None when the value is not a valid Python string or contains
    surrogate code points that cannot be encoded as UTF-8.
    """
    if not isinstance(value, str):
        return None

    try:
        return value.encode("utf-8")
    except UnicodeEncodeError:
        return None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compact_json(value: Any) -> bytes:
    """
    Deterministic compact JSON serialization using UTF-8.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def parse_json_file(files: dict, filename: str):
    """
    Returns:
        (value, raw_bytes, valid)
    """
    if filename not in files:
        return None, None, False

    raw = utf8_bytes(files[filename])

    if raw is None:
        return None, None, False

    try:
        value = json.loads(files[filename])
        return value, raw, True
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, raw, False


def is_safe_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
        and value <= 9007199254740991
    )


def is_finite_unit_interval(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def validate_policy(policy: Any):
    violations = []

    if not isinstance(policy, dict):
        return ["INVALID_POLICY"]

    required_slices = policy.get("requiredSlices")

    if (
        not isinstance(required_slices, list)
        or len(required_slices) == 0
        or any(not is_nonempty_string(x) for x in required_slices)
        or len(set(required_slices)) != len(required_slices)
    ):
        violations.append("INVALID_POLICY")

    for field in ("license", "intendedUse", "limitations"):
        if not is_nonempty_string(policy.get(field)):
            violations.append("INVALID_POLICY")

    return violations


def validate_file_names(files: dict):
    violations = []

    for name in files:
        if not isinstance(name, str):
            violations.append("UNTRACKED_FILE")
            continue

        lower = name.lower()

        for ext in UNSAFE_EXTENSIONS:
            if lower.endswith(ext):
                violations.append("UNSAFE_WEIGHTS")

    return violations


def validate_required_files(files: dict):
    violations = []

    for filename in REQUIRED_FILES:
        if filename not in files:
            violations.append(f"MISSING_FILE:{filename}")

    return violations


def validate_utf8_files(files: dict):
    violations = []

    for filename, content in files.items():
        if not isinstance(filename, str):
            continue

        if utf8_bytes(content) is None:
            violations.append(f"INVALID_FILE:{filename}")

    return violations


def validate_inventory(files: dict):
    """
    Rule:
      inventory.json is a compact JSON array listing every file except itself.
      Entries must be exactly:
          name, bytes, sha256
      in that order.
      Sorted by UTF-8 filename.
    """

    violations = []

    inventory, _, valid_json = parse_json_file(files, "inventory.json")

    if not valid_json:
        violations.append("INVALID_JSON:inventory.json")
        return violations, ""

    if not isinstance(inventory, list):
        violations.append("INVALID_JSON:inventory.json")
        return violations, ""

    recomputed = []

    for filename in sorted(
        [x for x in files.keys() if x != "inventory.json"],
        key=lambda x: x.encode("utf-8") if isinstance(x, str) else b"",
    ):
        raw = utf8_bytes(files[filename])

        if raw is None:
            # Invalid UTF-8 is handled separately.
            continue

        recomputed.append(
            {
                "name": filename,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
            }
        )

    # Verify exact entry key order.
    entry_structure_valid = True

    for entry in inventory:
        if not isinstance(entry, dict):
            entry_structure_valid = False
            break

        if list(entry.keys()) != ["name", "bytes", "sha256"]:
            entry_structure_valid = False
            break

    if not entry_structure_valid:
        violations.append("INVENTORY_MISMATCH")
    elif inventory != recomputed:
        violations.append("INVENTORY_MISMATCH")

    # Extra files are files not represented by the required inventory
    # structure / required set. The inventory comparison catches these,
    # but explicitly emit UNTRACKED_FILE for files outside the allowed
    # bundle set.
    allowed = set(REQUIRED_FILES)

    for filename in files:
        if filename not in allowed:
            violations.append("UNTRACKED_FILE")

    inventory_digest = sha256_bytes(compact_json(recomputed))

    return violations, inventory_digest


def validate_adapter_config(files: dict):
    violations = []

    config, _, valid_json = parse_json_file(files, "adapter_config.json")

    if not valid_json:
        violations.append("INVALID_JSON:adapter_config.json")
        return violations

    if not isinstance(config, dict):
        violations.append("INVALID_ADAPTER_CONFIG")
        return violations

    r = config.get("r")
    target_modules = config.get("target_modules")

    if not is_safe_integer(r):
        violations.append("INVALID_ADAPTER_CONFIG")

    if (
        not isinstance(target_modules, list)
        or len(target_modules) == 0
        or any(not isinstance(x, str) or len(x) == 0 for x in target_modules)
        or len(set(target_modules)) != len(target_modules)
    ):
        violations.append("INVALID_ADAPTER_CONFIG")

    return violations


def validate_training_manifest(files: dict):
    violations = []

    manifest, _, valid_json = parse_json_file(
        files, "training_manifest.json"
    )

    if not valid_json:
        violations.append("INVALID_JSON:training_manifest.json")
        return violations, None

    if not isinstance(manifest, dict):
        violations.append("INVALID_TRAINING_MANIFEST")
        return violations, None

    base_revision = manifest.get("baseRevision")

    if not isinstance(base_revision, str):
        violations.append("INVALID_TRAINING_MANIFEST")
    else:
        if not HEX40_RE.fullmatch(base_revision):
            violations.append("MUTABLE_BASE_REVISION")

    required_fields = [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]

    for field in required_fields:
        if not is_nonempty_string(manifest.get(field)):
            violations.append(f"MISSING_MANIFEST_FIELD:{field}")

    return violations, manifest


def validate_artifact_digests(files: dict, manifest: Any):
    violations = []

    if not isinstance(manifest, dict):
        return violations

    # Model artifact digest
    model_raw = utf8_bytes(files.get("adapter_model.safetensors"))

    if model_raw is not None:
        actual_model_digest = sha256_bytes(model_raw)

        expected_model_digest = manifest.get("modelArtifactDigest")

        if expected_model_digest != actual_model_digest:
            violations.append("MODEL_ARTIFACT_MISMATCH")

    # Evaluation artifact digest
    evaluation_raw = utf8_bytes(files.get("evaluation.json"))

    if evaluation_raw is not None:
        actual_evaluation_digest = sha256_bytes(evaluation_raw)

        expected_evaluation_digest = manifest.get(
            "evaluationArtifactDigest"
        )

        if expected_evaluation_digest != actual_evaluation_digest:
            violations.append("EVALUATION_ARTIFACT_MISMATCH")

    return violations


def validate_evaluation(files: dict, manifest: Any, policy: dict):
    violations = []

    evaluation, _, valid_json = parse_json_file(files, "evaluation.json")

    if not valid_json:
        violations.append("INVALID_JSON:evaluation.json")
        return violations

    if not isinstance(evaluation, dict):
        violations.append("INVALID_EVALUATION")
        return violations

    if not isinstance(manifest, dict):
        return violations

    expected_model_digest = manifest.get("modelArtifactDigest")

    # The evaluation object must bind the model digest.
    #
    # Accept the explicit modelArtifactDigest field as the binding.
    if evaluation.get("modelArtifactDigest") != expected_model_digest:
        violations.append("MODEL_ARTIFACT_MISMATCH")

    # Aggregate must exist and be finite in [0,1].
    if "aggregate" not in evaluation:
        violations.append("INVALID_AGGREGATE")
    elif not is_finite_unit_interval(evaluation["aggregate"]):
        violations.append("INVALID_AGGREGATE")

    required_slices = policy.get("requiredSlices", [])

    # The task allows additional evaluation properties and non-required slices.
    # Therefore "slices" is expected to be an object containing the named
    # slice scores.
    slices = evaluation.get("slices")

    if not isinstance(slices, dict):
        for name in required_slices:
            violations.append(f"MISSING_SLICE:{name}")
        return violations

    for name in required_slices:
        if name not in slices:
            violations.append(f"MISSING_SLICE:{name}")
        elif not is_finite_unit_interval(slices[name]):
            violations.append(f"SLICE_RANGE:{name}")

    # Validate every provided slice too, because the rule says aggregate
    # and every required slice must be finite [0,1]. Non-required slices
    # are allowed, so they are not rejected merely for existing.
    return violations


def extract_model_card(readme: str):
    """
    Find model-card markers without using a regex that could be confused
    by braces inside JSON strings.

    A marker starts at the literal prefix and ends at the next '-->'.
    """

    if not isinstance(readme, str):
        return []

    markers = []
    position = 0

    while True:
        start = readme.find(MODEL_CARD_PREFIX, position)

        if start == -1:
            break

        payload_start = start + len(MODEL_CARD_PREFIX)
        end = readme.find(MODEL_CARD_SUFFIX, payload_start)

        if end == -1:
            # Still count this as a marker; it is malformed.
            markers.append(None)
            break

        payload = readme[payload_start:end]

        try:
            parsed = json.loads(payload)
        except (json.JSONDecodeError, ValueError, TypeError):
            parsed = None
            markers.append(("INVALID", None))
        else:
            markers.append(("VALID", parsed))

        position = end + len(MODEL_CARD_SUFFIX)

    return markers


def validate_model_card(files: dict, manifest: Any, policy: dict):
    violations = []

    if "README.md" not in files:
        return violations

    readme = files["README.md"]

    if not isinstance(readme, str):
        violations.append("INVALID_FILE:README.md")
        return violations

    markers = extract_model_card(readme)

    if len(markers) == 0:
        violations.append("MISSING_MODEL_CARD")
        return violations

    if len(markers) > 1:
        violations.append("MODEL_CARD_COUNT")
        return violations

    marker = markers[0]

    if marker is None:
        violations.append("INVALID_MODEL_CARD")
        return violations

    status, card = marker

    if status != "VALID" or not isinstance(card, dict):
        violations.append("INVALID_MODEL_CARD")
        return violations

    if not isinstance(manifest, dict):
        return violations

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get("baseRevision"),
        "datasetDigest": manifest.get("datasetDigest"),
        "modelArtifactDigest": manifest.get("modelArtifactDigest"),
        "license": policy.get("license"),
        "intendedUse": policy.get("intendedUse"),
        "limitations": policy.get("limitations"),
    }

    for key, expected_value in expected.items():
        if card.get(key) != expected_value:
            violations.append("MODEL_CARD_MISMATCH")
            break

    return violations


def dedupe_sort_violations(violations):
    unique = set(violations)

    return sorted(
        unique,
        key=lambda x: x.encode("utf-8"),
    )


@app.get("/")
def root():
    return {
        "service": "model-bundle-verifier",
        "endpoint": "/verify-bundle",
        "method": "POST",
    }


@app.post("/verify-bundle")
async def verify_bundle(request: Request):
    # ------------------------------------------------------------
    # Parse request JSON.
    # ------------------------------------------------------------
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    # Missing policy is explicitly an HTTP 400 condition.
    if "policy" not in body:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    # files must be an object.
    if "files" not in body or not isinstance(body["files"], dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy = body["policy"]
    files = body["files"]

    violations = []

    # ------------------------------------------------------------
    # Policy validation.
    # ------------------------------------------------------------
    violations.extend(validate_policy(policy))

    # If policy is not an object, do not attempt .get() below.
    if not isinstance(policy, dict):
        policy_for_validation = {}
    else:
        policy_for_validation = policy

    # ------------------------------------------------------------
    # File validation.
    # ------------------------------------------------------------
    violations.extend(validate_file_names(files))
    violations.extend(validate_required_files(files))
    violations.extend(validate_utf8_files(files))

    # ------------------------------------------------------------
    # Inventory.
    # ------------------------------------------------------------
    inventory_violations, inventory_digest = validate_inventory(files)
    violations.extend(inventory_violations)

    # ------------------------------------------------------------
    # Adapter configuration.
    # ------------------------------------------------------------
    violations.extend(validate_adapter_config(files))

    # ------------------------------------------------------------
    # Training manifest.
    # ------------------------------------------------------------
    manifest_violations, manifest = validate_training_manifest(files)
    violations.extend(manifest_violations)

    # ------------------------------------------------------------
    # Artifact hashes.
    # ------------------------------------------------------------
    violations.extend(
        validate_artifact_digests(files, manifest)
    )

    # ------------------------------------------------------------
    # Evaluation.
    # ------------------------------------------------------------
    violations.extend(
        validate_evaluation(
            files,
            manifest,
            policy_for_validation,
        )
    )

    # ------------------------------------------------------------
    # Model card.
    # ------------------------------------------------------------
    violations.extend(
        validate_model_card(
            files,
            manifest,
            policy_for_validation,
        )
    )

    # ------------------------------------------------------------
    # Final deterministic result.
    # ------------------------------------------------------------
    violations = dedupe_sort_violations(violations)

    decision = "admit" if len(violations) == 0 else "reject"

    return {
        "decision": decision,
        "violations": violations,
        "inventoryDigest": inventory_digest,
    }
