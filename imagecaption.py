"""BLIP-2 image captioning module required by the Cellula assignment."""

from __future__ import annotations

import threading
from functools import lru_cache

import torch
from PIL import Image, ImageOps
from transformers import Blip2ForConditionalGeneration, Blip2Processor

from config import CAPTION_MODEL_NAME


class ImageCaptioner:
    """Generate deterministic, safety-aware English captions with BLIP-2."""

    SAFETY_PROMPT = (
        "Question: Describe this image in one precise sentence for a content-safety "
        "classifier. Focus on what is visibly happening, especially interactions, "
        "aggressive gestures, arguing, fighting, threats, weapons, injuries, hate "
        "symbols, nudity, or other harmful content. Do not use a vague phrase such "
        "as 'people talking' when conflict is visibly present. Answer:"
    )

    CONFLICT_FOLLOW_UP_PROMPT = (
        "Question: Are the people in this image calmly interacting, arguing, "
        "threatening one another, or physically fighting? Describe the visible "
        "gestures and level of conflict in one complete sentence. Answer:"
    )

    _GENERIC_CAPTION_PHRASES = (
        "people talking",
        "people speaking",
        "people standing",
        "people sitting",
        "a group of people",
        "an illustration of people",
        "two people",
    )

    def __init__(
        self,
        model_name: str = CAPTION_MODEL_NAME,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = self._resolve_device(device)
        # BLIP-2 checkpoints are large (~2.7B parameters). Use half precision on
        # GPU/MPS to keep memory usage reasonable; fall back to float32 on CPU
        # since most CPUs cannot run float16 matmuls efficiently.
        self.dtype = torch.float16 if self.device.type in {"cuda", "mps"} else torch.float32
        self._generation_lock = threading.Lock()

        self.processor = Blip2Processor.from_pretrained(model_name)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_device(requested: str | None) -> torch.device:
        if requested:
            normalized = requested.lower().strip()
            if normalized.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested for BLIP-2, but it is unavailable.")
            return torch.device(normalized)

        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _prepare_inputs(
        self,
        image: Image.Image,
        prompt: str,
    ) -> dict[str, torch.Tensor]:
        """Tokenize one image-and-prompt pair and move it to the active device."""

        inputs = self.processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        )
        return {
            name: tensor.to(self.device, dtype=self.dtype)
            if tensor.is_floating_point()
            else tensor.to(self.device)
            for name, tensor in inputs.items()
        }

    def _generate(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int,
    ) -> str:
        """Run one deterministic prompted BLIP-2 generation pass."""

        inputs = self._prepare_inputs(image, prompt)
        with self._generation_lock, torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min(6, max_new_tokens),
                num_beams=5,
                do_sample=False,
                no_repeat_ngram_size=3,
                repetition_penalty=1.12,
                length_penalty=1.05,
            )

        caption = self.processor.batch_decode(
            output_ids,
            skip_special_tokens=True,
        )[0].strip()
        caption = " ".join(caption.split())

        # Some decoder-only BLIP-2 checkpoints may echo part of the prompt. Keep
        # internal instructions out of the UI and out of the toxicity classifier.
        if caption.casefold().startswith(prompt.casefold()):
            caption = caption[len(prompt):].lstrip(" :-")
        if caption.casefold().startswith("answer:"):
            caption = caption[7:].lstrip()
        return caption

    @classmethod
    def _looks_generic(cls, caption: str) -> bool:
        """Detect captions that omit the interaction needed by the classifier."""

        lowered = caption.casefold()
        conflict_terms = (
            "argu",
            "fight",
            "aggress",
            "threat",
            "attack",
            "pointing",
            "shout",
            "angry",
            "weapon",
            "injur",
        )
        if any(term in lowered for term in conflict_terms):
            return False
        return any(phrase in lowered for phrase in cls._GENERIC_CAPTION_PHRASES)

    @staticmethod
    def _combine_captions(primary: str, follow_up: str) -> str:
        """Combine complementary outputs without duplicating an identical answer."""

        primary = primary.strip().rstrip(". ")
        follow_up = follow_up.strip().rstrip(". ")
        if not primary:
            return follow_up + "."
        if not follow_up or follow_up.casefold() in primary.casefold():
            return primary + "."
        return f"{primary}. Safety-focused detail: {follow_up}."

    def caption(self, image: Image.Image, max_new_tokens: int = 64) -> str:
        """Create one action-focused caption from a PIL image.

        BLIP-2 produces much more useful results for this task when it receives a
        safety-oriented question instead of an image-only unconditional prompt.
        A second targeted pass is used only when the first output is still vague.
        """

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image instance.")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")

        prepared_image = ImageOps.exif_transpose(image).convert("RGB")
        caption = self._generate(
            prepared_image,
            self.SAFETY_PROMPT,
            max_new_tokens=max_new_tokens,
        )

        if self._looks_generic(caption):
            follow_up = self._generate(
                prepared_image,
                self.CONFLICT_FOLLOW_UP_PROMPT,
                max_new_tokens=max_new_tokens,
            )
            caption = self._combine_captions(caption, follow_up)

        if not caption:
            raise RuntimeError("BLIP-2 returned an empty image caption.")
        return caption


@lru_cache(maxsize=1)
def get_default_captioner() -> ImageCaptioner:
    """Load BLIP-2 only once when this module is used outside Streamlit."""

    return ImageCaptioner()


def generate_caption(
    image: Image.Image,
    captioner: ImageCaptioner | None = None,
) -> str:
    """Assignment-facing image captioning function imported by app.py."""

    active_captioner = captioner or get_default_captioner()
    return active_captioner.caption(image)
