"""Run the local Gradio startup check and write text-free deployment evidence."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from agentsfer.predictor import Predictor
    from app import classify

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("AGENTSFER__") and key != "HF_TOKEN"
    }
    env.update(
        {
            "AGENTSFER_CONFIG": str(ROOT / "configs" / "base.yaml"),
            "AGENTSFER_MODEL_VERSION": "v0015",
            "AGENTSFER_REGISTRY_DIRECTORY": str(ROOT / "registry"),
            "GRADIO_SERVER_NAME": "127.0.0.1",
            "GRADIO_SERVER_PORT": str(port),
        }
    )
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "app.py")],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            ready = False
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                try:
                    with urlopen(f"http://127.0.0.1:{port}/", timeout=1) as response:
                        ready = response.status == 200
                    if ready:
                        break
                except Exception:
                    time.sleep(0.25)
            log.seek(0)
            lines = log.read().splitlines()
            startup = next(
                (line for line in lines if line.startswith("agentsfer serving v0015 from ")),
                None,
            )
            if not ready or startup is None:
                raise RuntimeError("Local Gradio startup check failed; see captured process log")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    predictor = Predictor.from_environment(
        {
            "AGENTSFER_CONFIG": str(ROOT / "configs" / "base.yaml"),
            "AGENTSFER_MODEL_VERSION": "v0015",
            "AGENTSFER_REGISTRY_DIRECTORY": str(ROOT / "registry"),
        }
    )
    sample = (
        "INVOICE\nInvoice number INV-2042\nExample supplier\n"
        "Total due: 42.00 USD\nPayment terms: net 30 days."
    )
    success = classify(sample, predictor).splitlines()[0]
    empty_error = classify("", predictor)
    type_error = classify(None, predictor)
    if not success.startswith("Suggested label: "):
        raise RuntimeError("Successful prediction check did not return a label")
    if "Enter document text" not in empty_error or "must be a string" not in type_error:
        raise RuntimeError("Input error checks did not return the expected messages")

    output = ROOT / "reports" / "app_check.txt"
    output.write_text(
        "Local Gradio startup: PASS\n"
        f"Startup line: {startup}\n"
        f"HTTP root: PASS (200), port={port}\n"
        f"Verified model: {predictor.version}\n"
        f"Synthetic sample: {success}\n"
        f"Empty input: {empty_error}\n"
        f"Non-string input: {type_error}\n"
        "Submitted sample text was not written to this report.\n"
        f"Checked at UTC: {datetime.now(UTC).isoformat()}\n",
        encoding="utf-8",
    )
    print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
