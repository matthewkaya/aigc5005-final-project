"""Gradio entry point for a human-reviewed document-label suggestion."""

from __future__ import annotations

import os
from collections.abc import Mapping

import gradio as gr
from agentsfer.predictor import Predictor, PredictorError


def classify(text: object, predictor: Predictor) -> str:
    """Return a suggestion or a short error. The submitted text is not logged."""

    try:
        return predictor.describe(text)
    except PredictorError as exc:
        return str(exc)


def build_demo(predictor: Predictor) -> gr.Blocks:
    """Build the text form. It loads whichever registry version the caller named."""

    def respond(text: str) -> str:
        return classify(text, predictor)

    with gr.Blocks(title="Agentsfer") as demo:
        gr.Markdown(
            "Agentsfer suggests one document label for a person to review. "
            "Do not submit confidential documents. "
            "The frozen eight-label classifier was evaluated on seven categories; "
            "work_order generalization has not been verified. "
            "This does not route, pay, or approve anything."
        )
        document = gr.Textbox(label="Document text", lines=8)
        suggest = gr.Button("Suggest a label")
        suggestion = gr.Textbox(label="Suggestion")
        suggest.click(respond, inputs=document, outputs=suggestion)
    return demo


def listen_address(environ: Mapping[str, str] | None = None) -> tuple[str, int]:
    """Use the Space bind when Gradio sets it, and localhost otherwise."""

    env = os.environ if environ is None else environ
    return (
        env.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        int(env.get("GRADIO_SERVER_PORT", "7860")),
    )


def main() -> None:
    """Start the local app for the explicitly selected model version."""

    try:
        predictor = Predictor.from_environment()
    except PredictorError as exc:
        print(str(exc), flush=True)
        raise SystemExit(1) from exc
    server_name, server_port = listen_address()
    print(
        f"agentsfer serving {predictor.version} from {predictor.root} "
        f"at http://{server_name}:{server_port}",
        flush=True,
    )
    build_demo(predictor).launch(server_name=server_name, server_port=server_port, inbrowser=False)


if __name__ == "__main__":
    main()
