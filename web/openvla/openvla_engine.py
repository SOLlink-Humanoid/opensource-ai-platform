"""OpenVLA loader. Prefers the bundled action regression head when present."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from shared.action_layout import load_action_layout

from .action_parser import PHASE_TAIL_SCALE, phase_text_from_action_tail
from .openvla_offline import ensure_custom_code, ensure_model_root
from .openvla_section_bundle import (
    adapter_key,
    initial_active_section,
    is_paired_adapter_path,
    is_section_bundle,
    list_section_ids,
    manifest_uses_paired_adapters,
    normalize_section_id,
    paired_section_dirs,
    resolve_bundle_manifest,
)

_log = logging.getLogger(__name__)

_PROMPT = "In: What action should the robot take to {instruction}?\nOut:"
_G2_UNNORM_KEY = "agibot_g2_full_body"
_PROMPT_MAX_LENGTH = 512
# OpenVLA was pretrained with this token between "Out:" and the action tokens.
_EMPTY_TOKEN_ID = 29871
# Values openvla-model-factory writes to action_regression_config.json for heads trained on the
# OpenVLA prompt and pooled at the last text token. Heads saved without them use the older input.
_POOLING_LAST_TEXT_TOKEN = "last_text_token"
_PROMPT_OPENVLA = "openvla"


@dataclass(frozen=True)
class _HeadInput:
    """The input a regression head was trained on, and the unit of its phase tail."""

    openvla_prompt: bool = False
    last_text_token: bool = False
    # Phase id = tail * tail_scale. Older datasets stored phase / 10 in the tail.
    tail_scale: float = PHASE_TAIL_SCALE


def _head_input(model_dir: Path) -> _HeadInput:
    cfg_path = model_dir / "action_regression_config.json"
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _HeadInput()
    if not isinstance(raw, dict):
        return _HeadInput()
    last_text_token = raw.get("pooling") == _POOLING_LAST_TEXT_TOKEN
    # The factory does not record the tail unit. Heads in the newer format were all trained
    # after the dataset switched to whole phase ids, so default to 1 unless the config says.
    default_scale = 1.0 if last_text_token else PHASE_TAIL_SCALE
    try:
        tail_scale = float(raw.get("phase_tail_scale", default_scale))
    except (TypeError, ValueError):
        tail_scale = default_scale
    return _HeadInput(
        openvla_prompt=raw.get("prompt") == _PROMPT_OPENVLA,
        last_text_token=last_text_token,
        tail_scale=tail_scale,
    )


def build_inference_prompt(
    instruction: str,
    *,
    unnorm_key: str,
    regression_head: bool,
    openvla_prompt: bool = False,
) -> str:
    """Older G2 regression / full-body SFT heads use the raw instruction string."""
    text = instruction.strip()
    if openvla_prompt:
        # Same normalisation as build_regression_prompt in openvla-model-factory.
        return _PROMPT.format(instruction=text.lower().rstrip(".?! "))
    if regression_head or unnorm_key == _G2_UNNORM_KEY:
        return text
    return _PROMPT.format(instruction=text)


def pool_last_token(hidden_states, attention_mask, *, after_image_patches: bool = False):
    """Pool one position per row for the regression head.

    The model inserts the image patches after the first text token, so hidden_states is longer
    than attention_mask. Older heads were trained on the mask's own last index, which lands on an
    image patch. after_image_patches shifts it to the last text token, as newer heads expect.
    """
    import torch

    if attention_mask is None:
        return hidden_states[:, -1, :]
    last_idx = attention_mask.long().sum(dim=1) - 1
    last_idx = last_idx.clamp(min=0)
    if after_image_patches:
        last_idx = last_idx + (hidden_states.shape[1] - attention_mask.shape[1])
    batch_idx = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    return hidden_states[batch_idx, last_idx, :]


@dataclass(frozen=True)
class OpenVLAInference:
    joint_values: list[float]
    phase_text: str | None
    section: str | None = None
    phase_values: list[float] | None = None


def _regression_action_dim(model_dir: Path, head_path: Path) -> int:
    cfg_path = model_dir / "action_regression_config.json"
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            dim = int(raw.get("action_dim", 0))
            if dim > 0:
                return dim
        except (OSError, ValueError, TypeError) as exc:
            _log.warning("Could not parse %s: %s", cfg_path.name, exc)
    from safetensors import safe_open

    with safe_open(str(head_path), framework="pt") as tensors:
        for key in tensors.keys():
            if key.endswith("weight") and tensors.get_tensor(key).ndim == 2:
                return int(tensors.get_tensor(key).shape[0])
    return load_action_layout().openvla_dim


class _ActionHead:
    def __init__(
        self,
        path: Path,
        *,
        action_dim: int,
        hidden_size: int = 4096,
        head_layers: int = 2,
        input_format: _HeadInput = _HeadInput(),
    ):
        import torch
        from torch import nn

        self._torch = torch
        self.action_dim = action_dim
        self.input_format = input_format
        if head_layers < 1:
            raise ValueError("head_layers must be >= 1")
        if head_layers == 1:
            self.net: nn.Module = nn.Linear(hidden_size, action_dim)
        else:
            layers: list[nn.Module] = []
            for _ in range(head_layers - 1):
                layers.extend([nn.Linear(hidden_size, hidden_size), nn.GELU()])
            layers.append(nn.Linear(hidden_size, action_dim))
            self.net = nn.Sequential(*layers)
        from safetensors.torch import load_file

        state = load_file(str(path))
        self.net.load_state_dict(state)
        self.net.eval()

    def to(self, device: str):
        self.net.to(device=device, dtype=self._torch.float32)
        return self

    def __call__(self, hidden):
        return self.net(hidden.float())


@dataclass
class _PairedSection:
    section_id: str
    joints_adapter: str
    phase_adapter: str
    joints_head: _ActionHead
    phase_head: _ActionHead


class OpenVLAEngine:
    def __init__(
        self,
        root: Path | None,
        *,
        default_unnorm_key: str,
        mock: bool,
        device_preference: str,
        default_section: str = "1",
    ) -> None:
        self._root = Path(root) if root is not None else None
        self._unnorm_key = default_unnorm_key
        self._mock = mock
        self._preference = device_preference or "cpu"
        self._default_section = str(default_section).strip() or "1"
        self._model = None
        self._processor = None
        self._head: _ActionHead | None = None
        self._section_bundle = False
        self._bundle_sections: list[str] = []
        self._section_heads: dict[str, _ActionHead] = {}
        self._paired_sections: dict[str, _PairedSection] = {}
        self._paired_bundle = False
        self._bundle_active_on_load: str | None = None
        self._active_section: str | None = None
        self._loaded_version: str | None = None
        self._load_lock = threading.RLock()
        self.device = device_preference or "cpu"
        self.last_error: str | None = None
        if not mock and self._root is not None:
            try:
                ensure_model_root(self._root)
            except FileNotFoundError as exc:
                _log.warning("OpenVLA custom code bootstrap: %s", exc)

    @property
    def ready(self) -> bool:
        return self._mock or self._model is not None

    @property
    def loaded_version(self) -> str | None:
        return self._loaded_version

    @property
    def section_bundle(self) -> bool:
        return self._section_bundle

    @property
    def available_sections(self) -> list[str]:
        return list(self._bundle_sections)

    @property
    def active_section(self) -> str | None:
        return self._active_section

    def set_active_section(self, section: str) -> None:
        if self._mock:
            self._active_section = str(section).strip()
            return
        with self._load_lock:
            if not self._section_bundle:
                raise RuntimeError("OpenVLA model is not a section bundle")
            self._activate_section_locked(section)
            self._default_section = self._active_section or self._default_section

    def _resolve_device(self) -> str:
        import torch

        pref = self._preference
        if pref == "cuda" and torch.cuda.is_available():
            return "cuda"
        if pref == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        if pref not in {"cpu", "cuda", "mps"}:
            return "cpu"
        if pref == "cuda":
            _log.warning("CUDA requested but torch.cuda.is_available() is false; using CPU")
        return "cpu" if pref == "cuda" else pref

    def _version_dir(self, version: str) -> Path:
        if self._root is None:
            raise FileNotFoundError("OPENVLA_MODEL_ROOT is not set")
        model_dir = self._root / version / "model"
        if (model_dir / "config.json").is_file() or is_section_bundle(model_dir):
            return model_dir
        raise FileNotFoundError(f"OpenVLA checkpoint not found: {model_dir}")

    def _load_action_head(self, adapter_dir: Path) -> _ActionHead:
        head_path = adapter_dir / "action_regression_head.safetensors"
        if not head_path.is_file():
            raise FileNotFoundError(f"Missing regression head in {adapter_dir}")
        hidden_size = 4096
        head_layers = 2
        cfg_path = adapter_dir / "action_regression_config.json"
        if cfg_path.is_file():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                hidden_size = int(raw.get("hidden_size", hidden_size))
                head_layers = int(raw.get("head_layers", head_layers))
            except (OSError, ValueError, TypeError):
                pass
        action_dim = _regression_action_dim(adapter_dir, head_path)
        return _ActionHead(
            head_path,
            action_dim=action_dim,
            hidden_size=hidden_size,
            head_layers=head_layers,
            input_format=_head_input(adapter_dir),
        ).to(self.device)

    def _known_section(self, section: str | None) -> str | None:
        requested = normalize_section_id(str(section or "").strip())
        if not requested or not self._bundle_sections:
            return requested or None
        if requested in self._bundle_sections:
            return requested
        key = adapter_key(requested)
        for sid in self._bundle_sections:
            if adapter_key(sid) == key:
                return sid
        if requested.isdigit():
            prefix = f"{requested}-"
            matches = [sid for sid in self._bundle_sections if sid.startswith(prefix)]
            if len(matches) == 1:
                return matches[0]
            for suffix in ("big", "small"):
                candidate = f"{requested}-{suffix}"
                if candidate in matches:
                    return candidate
        return None

    def _fallback_section(self, section: str | None) -> str:
        """Use the requested adapter when it exists, otherwise the first one in the bundle."""
        requested = normalize_section_id(str(section or "").strip())
        chosen = self._known_section(section)
        if chosen:
            return chosen
        if (
            self._bundle_active_on_load
            and self._bundle_active_on_load in self._bundle_sections
        ):
            if requested:
                _log.warning(
                    "OpenVLA section %r is not in this bundle; using manifest active_on_load %r",
                    requested,
                    self._bundle_active_on_load,
                )
            return self._bundle_active_on_load
        if self._bundle_sections:
            if requested:
                _log.warning(
                    "OpenVLA section %r is not in this bundle; using first section %r",
                    requested,
                    self._bundle_sections[0],
                )
            return self._bundle_sections[0]
        return (section or self._default_section or "1").strip() or "1"

    def _resolve_active_section_id(self, section: str) -> str:
        text = normalize_section_id(str(section).strip())
        chosen = self._known_section(text)
        if chosen:
            return chosen
        if text in self._bundle_sections:
            return text
        key = adapter_key(text)
        for sid in self._bundle_sections:
            if adapter_key(sid) == key:
                return sid
        if self._paired_bundle and text in self._paired_sections:
            return text
        raise KeyError(f"Unknown section {section!r}")

    def _activate_section_locked(self, section: str) -> None:
        section_id = self._resolve_active_section_id(section)
        if self._paired_bundle:
            if section_id not in self._paired_sections:
                known = ", ".join(self._bundle_sections)
                raise KeyError(f"Unknown section {section!r}; available: {known}")
            self._active_section = section_id
            self._head = None
            return
        name = adapter_key(section_id)
        if name not in self._section_heads:
            known = ", ".join(self._bundle_sections) or ", ".join(self._section_heads)
            raise KeyError(f"Unknown section {section!r}; available: {known}")
        if hasattr(self._model, "set_adapter"):
            self._model.set_adapter(name)
        self._head = self._section_heads[name]
        self._active_section = section_id

    def _pool_forward(self, moved: dict[str, Any], *, last_text_token: bool = False):
        outputs = self._model(
            input_ids=moved.get("input_ids"),
            attention_mask=moved.get("attention_mask"),
            pixel_values=moved.get("pixel_values"),
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]
        return pool_last_token(
            hidden, moved.get("attention_mask"), after_image_patches=last_text_token
        )

    def _predict_paired_heads(self, moved: dict[str, Any]) -> OpenVLAInference:
        assert self._active_section is not None
        pair = self._paired_sections[self._active_section]
        if hasattr(self._model, "set_adapter"):
            self._model.set_adapter(pair.joints_adapter)
        joint_values = [
            float(v) for v in pair.joints_head(self._pool_forward(moved))[0].float().cpu().tolist()
        ]
        if hasattr(self._model, "set_adapter"):
            self._model.set_adapter(pair.phase_adapter)
        phase_values = [
            float(v) for v in pair.phase_head(self._pool_forward(moved))[0].float().cpu().tolist()
        ]
        phase_text = (
            phase_text_from_action_tail(phase_values) if phase_values else None
        )
        return OpenVLAInference(
            joint_values=joint_values,
            phase_text=phase_text,
            phase_values=phase_values,
            section=self._active_section,
        )

    def _load_paired_section_bundle(
        self, version: str, bundle_dir: Path, manifest: dict[str, Any]
    ) -> None:
        from peft import PeftModel
        from transformers import AutoModelForVision2Seq, AutoProcessor

        import torch

        adapters = list(manifest.get("adapters") or [])
        if not adapters:
            raise ValueError(f"No adapters in {bundle_dir}")
        ensure_custom_code(bundle_dir / "base")
        self.device = self._resolve_device()
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        low_cpu_mem = self.device != "cuda"
        local_only = True
        processor = AutoProcessor.from_pretrained(
            str(bundle_dir / "base"),
            trust_remote_code=True,
            local_files_only=local_only,
        )
        model = AutoModelForVision2Seq.from_pretrained(
            str(bundle_dir / "base"),
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=low_cpu_mem,
            local_files_only=local_only,
        )
        peft_entries: list[tuple[str, Path]] = []
        paired_sections: dict[str, _PairedSection] = {}
        for item in adapters:
            rel = str(item.get("path") or "").strip()
            section = str(item.get("section") or "").strip()
            if not rel or not section:
                continue
            adapter_dir = bundle_dir / rel
            sub = paired_section_dirs(adapter_dir)
            if sub is None:
                raise ValueError(f"Expected joints/phase pair under {adapter_dir}")
            joints_dir, phase_dir = sub
            joints_name = f"{adapter_key(section)}-joints"
            phase_name = f"{adapter_key(section)}-phase"
            peft_entries.append((joints_name, joints_dir))
            peft_entries.append((phase_name, phase_dir))
            paired_sections[section] = _PairedSection(
                section_id=section,
                joints_adapter=joints_name,
                phase_adapter=phase_name,
                joints_head=self._load_action_head(joints_dir),
                phase_head=self._load_action_head(phase_dir),
            )
        if not peft_entries:
            raise ValueError(f"No paired adapters in {bundle_dir}")
        first_name, first_path = peft_entries[0]
        peft = PeftModel.from_pretrained(
            model,
            str(first_path),
            adapter_name=first_name,
            is_trainable=False,
        )
        for name, path in peft_entries[1:]:
            peft.load_adapter(str(path), adapter_name=name, is_trainable=False)
        peft.to(self.device)
        peft.eval()
        self._processor = processor
        self._model = peft
        self._paired_sections = paired_sections
        self._paired_bundle = True
        self._section_heads = {}
        self._head = None
        self._section_bundle = True
        self._bundle_sections = list_section_ids(manifest)
        self._bundle_active_on_load = initial_active_section(manifest)
        if not self._bundle_sections:
            raise ValueError(f"No section ids in {bundle_dir}")
        self._loaded_version = version
        self._default_section = self._fallback_section(self._default_section)
        self._activate_section_locked(self._default_section)
        self.last_error = None
        _log.info(
            "Loaded paired section bundle %s (sections=%s, active=%s)",
            version,
            ",".join(self._bundle_sections),
            self._active_section,
        )

    def _load_section_bundle(self, version: str, bundle_dir: Path) -> None:
        from peft import PeftModel
        from transformers import AutoModelForVision2Seq, AutoProcessor

        import torch

        ensure_custom_code(bundle_dir / "base")
        manifest = resolve_bundle_manifest(bundle_dir)
        if manifest_uses_paired_adapters(manifest, bundle_dir):
            self._load_paired_section_bundle(version, bundle_dir, manifest)
            return
        adapters = list(manifest.get("adapters") or [])
        if not adapters:
            raise ValueError(f"No adapters in {bundle_dir}")
        base_dir = bundle_dir / "base"
        self.device = self._resolve_device()
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        low_cpu_mem = self.device != "cuda"
        local_only = True
        processor = AutoProcessor.from_pretrained(
            str(base_dir),
            trust_remote_code=True,
            local_files_only=local_only,
        )
        model = AutoModelForVision2Seq.from_pretrained(
            str(base_dir),
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=low_cpu_mem,
            local_files_only=local_only,
        )
        first = adapters[0]
        peft = PeftModel.from_pretrained(
            model,
            str(bundle_dir / str(first["path"])),
            adapter_name=str(first["name"]),
            is_trainable=False,
        )
        for item in adapters[1:]:
            peft.load_adapter(
                str(bundle_dir / str(item["path"])),
                adapter_name=str(item["name"]),
                is_trainable=False,
            )
        peft.to(self.device)
        peft.eval()
        section_heads: dict[str, _ActionHead] = {}
        for item in adapters:
            adapter_dir = bundle_dir / str(item["path"])
            section_heads[str(item["name"])] = self._load_action_head(adapter_dir)

        self._processor = processor
        self._model = peft
        self._section_heads = section_heads
        self._paired_sections = {}
        self._paired_bundle = False
        self._section_bundle = True
        self._bundle_sections = list_section_ids(manifest)
        self._bundle_active_on_load = initial_active_section(manifest)
        if not self._bundle_sections:
            raise ValueError(f"No section ids in {bundle_dir}")
        self._loaded_version = version
        self._default_section = self._fallback_section(self._default_section)
        self._activate_section_locked(self._default_section)
        self.last_error = None
        _log.info(
            "Loaded section bundle %s (sections=%s, active=%s)",
            version,
            ",".join(self._bundle_sections),
            self._active_section,
        )

    def load(self, version: str) -> None:
        if self._mock:
            self._loaded_version = version
            return
        with self._load_lock:
            if self._loaded_version == version and self._model is not None:
                return
            model_dir = self._version_dir(version)
            if is_section_bundle(model_dir):
                try:
                    self._load_section_bundle(version, model_dir)
                except Exception as exc:
                    self._processor = None
                    self._model = None
                    self._head = None
                    self._loaded_version = None
                    self.last_error = str(exc)
                    raise
                return
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor

            ensure_custom_code(model_dir)
            self.device = self._resolve_device()
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            _log.info("Loading OpenVLA %s on %s (%s)", version, self.device, dtype)
            local_only = True
            # low_cpu_mem_usage=True leaves weights on the meta device; model.to(cuda) then
            # fails on recent transformers (NotImplementedError: Cannot copy out of meta tensor).
            low_cpu_mem = self.device != "cuda"
            try:
                processor = AutoProcessor.from_pretrained(
                    str(model_dir),
                    trust_remote_code=True,
                    local_files_only=local_only,
                )
                model = AutoModelForVision2Seq.from_pretrained(
                    str(model_dir),
                    trust_remote_code=True,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=low_cpu_mem,
                    local_files_only=local_only,
                )
                model.to(self.device)
                model.eval()
                head_path = model_dir / "action_regression_head.safetensors"
                head = None
                if head_path.is_file():
                    hidden_size = 4096
                    head_layers = 2
                    cfg_path = model_dir / "action_regression_config.json"
                    if cfg_path.is_file():
                        try:
                            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                            hidden_size = int(raw.get("hidden_size", hidden_size))
                            head_layers = int(raw.get("head_layers", head_layers))
                        except (OSError, ValueError, TypeError):
                            pass
                    action_dim = _regression_action_dim(model_dir, head_path)
                    head = _ActionHead(
                        head_path,
                        action_dim=action_dim,
                        hidden_size=hidden_size,
                        head_layers=head_layers,
                        input_format=_head_input(model_dir),
                    ).to(self.device)
                    _log.info(
                        "Loaded action regression head (%s, action_dim=%s, head_layers=%s)",
                        head_path.name,
                        action_dim,
                        head_layers,
                    )
                self._processor = processor
                self._model = model
                self._head = head
                self._section_bundle = False
                self._bundle_sections = []
                self._section_heads = {}
                self._paired_sections = {}
                self._paired_bundle = False
                self._active_section = None
                self._loaded_version = version
                self.last_error = None
            except Exception as exc:
                self._processor = None
                self._model = None
                self._head = None
                self._loaded_version = None
                self.last_error = str(exc)
                raise

    def warmup(self, version: str, *, unnorm_key: str | None = None) -> None:
        self.load(version)
        if self._mock:
            return
        image = Image.new("RGB", (224, 224), color=(0, 0, 0))
        self.predict(image, "stay still", version=version, unnorm_key=unnorm_key or self._unnorm_key)

    def predict(
        self,
        image: Image.Image,
        instruction: str,
        *,
        version: str,
        unnorm_key: str | None = None,
        section: str | None = None,
    ) -> OpenVLAInference:
        if self._mock:
            use_section = self._fallback_section(section or self._default_section)
            layout = load_action_layout()
            return OpenVLAInference(
                joint_values=[0.0] * layout.vector_dim,
                phase_text="1",
                phase_values=[0.1],
                section=use_section,
            )
        self.load(version)
        use_section = self._fallback_section(section or self._default_section)
        assert self._model is not None and self._processor is not None
        import torch

        with self._load_lock:
            if self._section_bundle:
                self._activate_section_locked(use_section)

        unnorm_key = unnorm_key or self._unnorm_key
        # Paired (joints/phase) bundles keep _head unset but are still regression heads,
        # so they must use the raw instruction prompt they were trained with.
        use_regression = self._head is not None or self._paired_bundle
        head_input = self._head.input_format if self._head is not None else _HeadInput()
        prompt = build_inference_prompt(
            instruction,
            unnorm_key=unnorm_key,
            regression_head=use_regression,
            openvla_prompt=head_input.openvla_prompt,
        )
        inputs = self._processor(
            text=prompt,
            images=image,
            return_tensors="pt",
            truncation=True,
            max_length=_PROMPT_MAX_LENGTH,
        )
        if not use_regression or head_input.openvla_prompt:
            input_ids = inputs["input_ids"]
            if not torch.all(input_ids[:, -1] == _EMPTY_TOKEN_ID):
                empty = torch.tensor([[_EMPTY_TOKEN_ID]], dtype=input_ids.dtype)
                inputs["input_ids"] = torch.cat((input_ids, empty), dim=1)
                if "attention_mask" in inputs:
                    mask = inputs["attention_mask"]
                    extra = torch.ones((mask.shape[0], 1), dtype=mask.dtype)
                    inputs["attention_mask"] = torch.cat((mask, extra), dim=1)
        model_dtype = next(self._model.parameters()).dtype
        moved = {}
        for key, value in inputs.items():
            if not hasattr(value, "to"):
                moved[key] = value
                continue
            if value.dtype.is_floating_point:
                moved[key] = value.to(self.device, dtype=model_dtype)
            else:
                moved[key] = value.to(self.device)

        with torch.inference_mode():
            if self._paired_bundle:
                return self._predict_paired_heads(moved)
            if self._head is not None:
                pooled = self._pool_forward(moved, last_text_token=head_input.last_text_token)
                action = self._head(pooled)[0].float().cpu().tolist()
                values = [float(v) for v in action]
                layout = load_action_layout()
                if len(values) == layout.openvla_dim:
                    # Everything downstream multiplies the tail by PHASE_TAIL_SCALE to get the
                    # phase id, so report it in that unit whatever unit the head was trained on.
                    values[-1] *= head_input.tail_scale / PHASE_TAIL_SCALE
                phase = (
                    phase_text_from_action_tail(values)
                    if len(values) == layout.openvla_dim
                    else None
                )
                phase_values = (
                    [float(values[-1])]
                    if phase is not None and len(values) == layout.openvla_dim
                    else None
                )
                return OpenVLAInference(
                    joint_values=values,
                    phase_text=phase,
                    phase_values=phase_values,
                    section=self._active_section if self._section_bundle else None,
                )

            key = unnorm_key or self._unnorm_key
            try:
                actions = self._model.predict_action(**moved, unnorm_key=key, do_sample=False)
            except AssertionError:
                actions = self._model.predict_action(**moved, unnorm_key=None, do_sample=False)
        values = [float(v) for v in actions.tolist()]
        return OpenVLAInference(
            joint_values=values,
            phase_text=None,
            section=self._active_section if self._section_bundle else None,
        )
