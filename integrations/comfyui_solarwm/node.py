"""Declarative ComfyUI node for opening the SolarWM interactive viewer."""

from __future__ import annotations

import json
import os

from .camera_path import CAMERA_PATH_SCHEMA

CAMERA_PATH_TYPE = "SOLARWM_CAMERA_PATH"


def camera_path_from_widget(path_json: str, extent: float) -> dict:
    """Scale the canvas path (``[-1, 1]``, W up, D right) to model-space units."""

    try:
        points = json.loads(path_json or "{}").get("points", [])
    except (AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("camera path widget does not hold valid path JSON") from exc
    scale = float(extent)
    return {
        "schema": CAMERA_PATH_SCHEMA,
        "points": [[float(x) * scale, float(y) * scale] for x, y in points],
    }


class SolarWMCameraPath:
    """Top-down canvas for drawing a planar W/A/S/D camera trajectory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "extent": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 20.0,
                        "step": 0.1,
                        "tooltip": "Model-space units from the canvas centre to its edge",
                    },
                ),
                "path_json": ("STRING", {"default": '{"points": []}'}),
            }
        }

    RETURN_TYPES = (CAMERA_PATH_TYPE,)
    RETURN_NAMES = ("camera_path",)
    FUNCTION = "build_path"
    CATEGORY = "SolarWM/Interactive"

    def build_path(self, extent: float, path_json: str):
        return (camera_path_from_widget(path_json, extent),)


class SolarWMInteractive:
    """Create a viewer configuration without owning model/session state."""

    _ATTENTION_BACKENDS = ["sdpa", "sageattnv1", "sageattnv2"]
    _LINEAR_QUANTS = [
        "full_precision",
        "svdquant_k1",
        "svdquant_k2",
        "svdquant_k4",
    ]
    _VAE_QUANTS = ["full_precision", "quarot_w8a8"]
    _CAMERA_MOTIONS = [
        "straight_about_turn_10s",
        "circle_twice_10s",
        "dataset_trajectory",
        "manual_only",
    ]
    _DISPLAY_SCALES = ["1x", "2x", "fit"]
    _DISPLAY_FPS = [4, 8, 12, 16, 24, 30]
    _RESOLUTIONS = ["480p (480x864)", "360p (320x576)"]

    @staticmethod
    def _image_options() -> tuple[list[str], dict[str, object]]:
        """Expose images currently available in ComfyUI's input directory."""
        default = "assets/eastshade.webp"
        image_suffixes = {".png", ".jpg", ".jpeg", ".webp"}
        try:
            import folder_paths

            input_root = os.path.abspath(folder_paths.get_input_directory())
            options = sorted(
                os.path.relpath(path, input_root).replace(os.sep, "/")
                for root, _, filenames in os.walk(input_root, followlinks=False)
                for filename in filenames
                if os.path.splitext(filename)[1].lower() in image_suffixes
                for path in [os.path.join(root, filename)]
            )
        except (ImportError, OSError, AttributeError):
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
            assets_root = os.path.join(repo_root, "assets")
            options = sorted(
                os.path.relpath(os.path.join(root, filename), repo_root).replace(
                    os.sep, "/"
                )
                for root, _, filenames in os.walk(assets_root)
                for filename in filenames
                if os.path.splitext(filename)[1].lower() in image_suffixes
            )
        if default not in options:
            default = options[0] if options else default
        if default not in options:
            options.insert(0, default)
        return options, {"default": default, "image_upload": True}

    @classmethod
    def INPUT_TYPES(cls):
        image_options, image_options_config = cls._image_options()
        return {
            "required": {
                "config_path": (
                    "STRING",
                    {
                        "default": (
                            "configs/examples/wan22_ti2v_5b/"
                            "infer_stage2_sgf_interactive.yaml"
                        )
                    },
                ),
                "initial_image": (
                    image_options,
                    {
                        **image_options_config,
                        "tooltip": "Upload or choose the local anchor image",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": (
                            "Walk slowly straight ahead for 4 seconds, take an about turn, "
                            "and walk back."
                        ),
                        "multiline": True,
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 2**63 - 1,
                        "control_after_generate": True,
                    },
                ),
                "max_latent_frames": ("INT", {"default": 120, "min": 2, "max": 900}),
                "attention_backend": (
                    "COMBO",
                    {"options": cls._ATTENTION_BACKENDS, "default": "sdpa"},
                ),
                "linear_quant": (
                    "COMBO",
                    {"options": cls._LINEAR_QUANTS, "default": "full_precision"},
                ),
                "svdquant_weights_root": (
                    "STRING",
                    {
                        "default": (
                            "models/SolarWM-5B-sgf-stage2-81f/"
                            "svdquant_int4"
                        ),
                        "tooltip": "Root containing <attention_backend>_<k> SVDQuant weights",
                    },
                ),
                "stage2_vae_quant": (
                    "COMBO",
                    {"options": cls._VAE_QUANTS, "default": "full_precision"},
                ),
                "camera_motion": (
                    "COMBO",
                    {"options": cls._CAMERA_MOTIONS, "default": "straight_about_turn_10s"},
                ),
                "translation_speed": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 20.0}),
                "rotation_speed": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 6.28}),
                "display_scale": (
                    "COMBO",
                    {"options": cls._DISPLAY_SCALES, "default": "2x"},
                ),
                "display_fps": (
                    "COMBO",
                    {"options": cls._DISPLAY_FPS, "default": 8},
                ),
                "resolution": (
                    "COMBO",
                    {"options": cls._RESOLUTIONS, "default": "480p (480x864)"},
                ),
            },
            "optional": {
                "camera_path": (
                    CAMERA_PATH_TYPE,
                    {"tooltip": "Drawn W/A/S/D path; replaces camera_motion when connected"},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("SOLARWM_SESSION_CONFIG",)
    FUNCTION = "build_config"
    CATEGORY = "SolarWM/Interactive"
    OUTPUT_NODE = True

    def build_config(
        self,
        config_path: str,
        initial_image: str,
        prompt: str,
        seed: int,
        max_latent_frames: int,
        attention_backend: str,
        linear_quant: str,
        svdquant_weights_root: str,
        stage2_vae_quant: str,
        camera_motion: str = "straight_about_turn_10s",
        translation_speed: float = 0.1,
        rotation_speed: float = 0.1,
        display_scale: str = "2x",
        display_fps: int = 8,
        resolution: str = "480p (480x864)",
        control_after_generate: str = "fixed",
        camera_path: dict | None = None,
        **kwargs,
    ):
        payload = {
            "schema": "solarwm.comfyui.interactive-config.v1",
            "config_path": str(config_path),
            "initial_image": str(initial_image),
            "prompt": str(prompt),
            "seed": int(seed),
            "control_after_generate": str(control_after_generate),
            "max_latent_frames": int(max_latent_frames),
            "attention_backend": str(attention_backend),
            "linear_quant": str(linear_quant),
            "svdquant_weights_root": str(svdquant_weights_root),
            "stage2_vae_quant": str(stage2_vae_quant),
            "camera_motion": str(camera_motion),
            "translation_speed": float(translation_speed),
            "rotation_speed": float(rotation_speed),
            "display_scale": str(display_scale),
            "display_fps": int(display_fps),
            "resolution": str(resolution),
            "controls": "keyboard-free-fly-v1",
        }
        if camera_path is not None:
            payload["camera_motion"] = "dataset_trajectory"
            payload["camera_path"] = camera_path
        return (json.dumps(payload, sort_keys=True),)


NODE_CLASS_MAPPINGS = {
    "SolarWMInteractive": SolarWMInteractive,
    "SolarWMCameraPath": SolarWMCameraPath,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SolarWMInteractive": "SolarWM Interactive Camera",
    "SolarWMCameraPath": "SolarWM Camera Path",
}
