"""Publish the prepared v0015 Gradio Space after the revised evaluation completes."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, SpaceHardware
from huggingface_hub.errors import HfHubHTTPError

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "deployment" / "huggingface-space"
PROTOCOL_ID = "revised_seven_category_english_test_v1"
CAMPAIGN_ID = "phase25-model-training-01"


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    space_id = os.environ.get("HF_SPACE_ID", "").strip()
    if not token:
        raise SystemExit("Set HF_TOKEN in the network-enabled terminal.")
    if not space_id or "/" not in space_id:
        raise SystemExit("Set HF_SPACE_ID to your Hugging Face owner/space-name.")

    report_path = ROOT / "reports" / "final.json"
    if not report_path.is_file():
        raise SystemExit(
            "The revised final report is missing; run the seven-category evaluation first."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    completed = report.get("campaigns", {}).get(CAMPAIGN_ID)
    scope = completed.get("evaluation_scope", {}) if isinstance(completed, dict) else {}
    evaluation = completed.get("evaluation", {}) if isinstance(completed, dict) else {}
    if (
        completed is None
        or completed.get("status") != "completed"
        or scope.get("protocol_id") != PROTOCOL_ID
        or scope.get("sample_count") != 700
        or scope.get("full_eight_category_evaluation") is not False
        or evaluation.get("sample_count") != 700
    ):
        raise SystemExit(
            "Refusing deployment without completed 700-document revised evaluation evidence."
        )

    manifest = json.loads(
        (ROOT / "registry" / "v0015" / "manifest.json").read_text(encoding="utf-8")
    )
    artifact = ROOT / "registry" / "v0015" / "artifacts" / "model.joblib"
    expected = manifest["files"]["model.joblib"]["sha256"]
    actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit("The v0015 artifact does not match its integrity manifest.")
    staged = STAGE / "registry" / "v0015" / "artifacts" / "model.joblib"
    if hashlib.sha256(staged.read_bytes()).hexdigest() != expected:
        raise SystemExit("The staged v0015 artifact does not match its integrity manifest.")
    if not (ROOT / "reports" / "app_check.txt").is_file():
        raise SystemExit("Run the local app startup check before publishing the Space.")

    api = HfApi(endpoint="https://huggingface.co", token=token)
    user = api.whoami()
    owner = user["name"]
    pro = user.get("isPro")
    if pro is None:
        pro = api.get_user_overview(owner).is_pro
    role = user.get("auth", {}).get("accessToken", {}).get("role")
    print(f"Account {owner}, PRO {pro}, token role {role}, target {space_id}")
    if pro is not True or space_id.split("/")[0] != owner:
        raise SystemExit("Verify PRO and use the authenticated personal namespace.")
    if role not in {"write", "fineGrained"}:
        raise SystemExit("A token with Space creation and write permissions is required.")
    if api.repo_exists(space_id, repo_type="space"):
        runtime = api.get_space_runtime(space_id)
        if any(
            h not in (None, "cpu-basic") for h in (runtime.hardware, runtime.requested_hardware)
        ):
            raise SystemExit("Existing Space is not CPU Basic. No changes made.")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=SpaceHardware.CPU_BASIC,
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(STAGE),
        allow_patterns=[
            "README.md",
            "app.py",
            "requirements.txt",
            "configs/base.yaml",
            "agentsfer/*.py",
            "agentsfer/models/*.py",
            "registry/v0015/manifest.json",
            "registry/v0015/metadata.json",
            "registry/v0015/artifacts/model.joblib",
        ],
        commit_message="Deploy frozen v0015 with seven-category evaluation disclosure",
    )
    for key, value in (
        ("AGENTSFER_CONFIG", "configs/base.yaml"),
        ("AGENTSFER_MODEL_VERSION", "v0015"),
        ("AGENTSFER_REGISTRY_DIRECTORY", "registry"),
        ("GRADIO_SERVER_NAME", "0.0.0.0"),
        ("GRADIO_SERVER_PORT", "7860"),
    ):
        api.add_space_variable(repo_id=space_id, key=key, value=value, token=token)
    print(f"Upload and variable writes succeeded on https://huggingface.co/spaces/{space_id}")
    for _ in range(60):
        runtime = api.get_space_runtime(space_id)
        print(runtime.stage, runtime.hardware, flush=True)
        if runtime.stage == "RUNNING" and runtime.hardware == "cpu-basic":
            return
        if runtime.stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            raise SystemExit("Check Space build and runtime logs.")
        time.sleep(10)
    raise SystemExit("CPU Basic startup unconfirmed after ten minutes.")


if __name__ == "__main__":
    try:
        main()
    except HfHubHTTPError as exc:
        request_id = exc.response.headers.get("x-request-id", "unavailable")
        raise SystemExit(f"HTTP {exc.response.status_code}, request ID {request_id}") from None
