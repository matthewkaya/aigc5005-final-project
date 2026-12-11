"""Gradio entry point for a human-reviewed document-label suggestion."""

from __future__ import annotations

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
            "This does not route, pay, or approve anything."
        )
        document = gr.Textbox(label="Document text", lines=8)
        suggest = gr.Button("Suggest a label")
        suggestion = gr.Textbox(label="Suggestion")
        suggest.click(respond, inputs=document, outputs=suggestion)
    return demo


def main() -> None:
    """Start the local app for the explicitly selected model version."""

    try:
        predictor = Predictor.from_environment()
    except PredictorError as exc:
        print(str(exc), flush=True)
        raise SystemExit(1) from exc
    print(
        f"agentsfer serving {predictor.version} from {predictor.root} at http://127.0.0.1:7860",
        flush=True,
    )
    build_demo(predictor).launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)


if __name__ == "__main__":
    main()
