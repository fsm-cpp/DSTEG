import json
import os
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F
from momentfm import MOMENTPipeline
from peft import LoraConfig, TaskType, get_peft_model

from layers.StandardNorm import Normalize


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MOMENT_MODEL_NAME = os.path.join(PROJECT_ROOT, "pretrained", "MOMENT-1-small")


def pad_to_multiple(x, multiple=512):
    orig_len = x.shape[1]
    pad_len = (multiple - orig_len % multiple) % multiple

    if pad_len > 0:
        tail = x[:, -1:, :].repeat(1, pad_len, 1)
        x_pad = torch.cat([x, tail], dim=1)
    else:
        x_pad = x

    return x_pad, orig_len, pad_len


def split_chunks(x_pad, chunk_len=512):
    bsz, t_pad, channels = x_pad.shape
    if t_pad % chunk_len != 0:
        raise ValueError(f"T_pad={t_pad} must be divisible by chunk_len={chunk_len}.")
    n_chunks = t_pad // chunk_len
    return x_pad.view(bsz, n_chunks, chunk_len, channels)


def validate_expert_channel_mode(model_comment, enc_in, requested_mode):
    mode = str(requested_mode or "all12").strip().lower()
    if mode not in {"all12", "physical4"}:
        raise ValueError(f"Unsupported expert channel mode: {requested_mode!r}")
    if mode == "physical4" and (
        str(model_comment).upper() != "FLYWHEEL" or int(enc_in) != 12
    ):
        raise ValueError(
            "physical4 expert computation is only valid for FLYWHEEL enc_in=12"
        )
    return mode


def assemble_physical4_reconstruction(x_hat_physical, x_norm_full, denormalize):
    """Restore a differentiable physical reconstruction to the 12-D API."""
    if x_hat_physical.shape[-1] != 4 or x_norm_full.shape[-1] != 12:
        raise ValueError(
            "physical4 assembly expects [B,T,4] and [B,T,12] tensors"
        )
    auxiliary_norm = torch.zeros_like(x_norm_full[..., 4:])
    x_hat_norm_full = torch.cat((x_hat_physical, auxiliary_norm), dim=-1)
    x_hat_full = denormalize(x_hat_norm_full)
    return torch.cat(
        (
            x_hat_full[..., :4],
            torch.zeros_like(x_hat_full[..., 4:]),
        ),
        dim=-1,
    )


def boundary_continuity_loss(x_hat, chunk_len=512, mask=None):
    _, total_len, _ = x_hat.shape
    losses = []
    for boundary in range(chunk_len, total_len, chunk_len):
        boundary_error = torch.abs(
            x_hat[:, boundary - 1 : boundary, :]
            - x_hat[:, boundary : boundary + 1, :]
        )
        if mask is not None:
            if mask.shape[-1] == 4 and boundary_error.shape[-1] >= 4:
                boundary_error = boundary_error[..., :4]
            boundary_mask = (
                mask[:, boundary - 1 : boundary, :]
                * mask[:, boundary : boundary + 1, :]
            ).to(boundary_error.dtype)
            valid = boundary_mask.sum()
            if float(valid.detach().item()) <= 0.0:
                continue
            losses.append((boundary_error * boundary_mask).sum() / valid)
        else:
            losses.append(boundary_error.mean())
    if not losses:
        return x_hat.new_tensor(0.0)
    return torch.stack(losses).mean()


def extract_moment_features(moment_out):
    if hasattr(moment_out, "embeddings"):
        z = moment_out.embeddings
    elif hasattr(moment_out, "enc_out"):
        z = moment_out.enc_out
    elif hasattr(moment_out, "last_hidden_state"):
        z = moment_out.last_hidden_state
    elif isinstance(moment_out, dict):
        z = None
        for key in ("embeddings", "enc_out", "last_hidden_state", "hidden_states"):
            if key in moment_out:
                z = moment_out[key]
                break
        if z is None:
            raise RuntimeError(f"Unknown MOMENT output keys: {list(moment_out.keys())}")
    else:
        z = moment_out

    if z.dim() == 4:
        if z.shape[1] == 1:
            z = z.squeeze(1)
        else:
            z = z.reshape(z.shape[0], -1, z.shape[-1])
    if z.dim() == 2:
        z = z.unsqueeze(1)
    if z.dim() == 3 and z.shape[1] > z.shape[2]:
        z = z.transpose(1, 2)
    if z.dim() != 3:
        raise RuntimeError(f"Unsupported MOMENT feature shape: {tuple(z.shape)}")
    return z


class MomentLocalEncoder(nn.Module):
    def __init__(
        self,
        model_name=DEFAULT_MOMENT_MODEL_NAME,
        num_experts=1,
        use_lora=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        freeze_if_lora_fails=True,
        target_modules=("q", "v"),
    ):
        super().__init__()
        self.model_name = model_name
        self.num_experts = int(num_experts)
        self.freeze_if_lora_fails = freeze_if_lora_fails
        self.target_modules = self._normalize_target_modules(target_modules)
        self.adapter_names = [self._adapter_name(expert_idx) for expert_idx in range(self.num_experts)]

        self.moment = MOMENTPipeline.from_pretrained(
            model_name,
            model_kwargs={"task_name": "embedding"},
        )
        self.moment.init()
        self.patch_len = int(getattr(self.moment, "patch_len", 8))
        self.d_model = int(getattr(self.moment.config, "d_model", 512))

        self._disable_gradient_checkpointing()
        for param in self.moment.parameters():
            param.requires_grad = False

        self.use_lora = False
        if use_lora:
            self._prepare_config_for_peft()
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=list(self.target_modules),
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            try:
                self.moment = get_peft_model(self.moment, lora_config, adapter_name=self.adapter_names[0])
                for adapter_name in self.adapter_names[1:]:
                    self.moment.add_adapter(adapter_name, lora_config)
                self.moment.set_adapter(self.adapter_names[0])
                self.use_lora = True
                self._disable_gradient_checkpointing()
                print("[MOMENT] LoRA enabled.")
                self.print_trainable_parameters()
            except Exception as exc:
                print(f"[MOMENT] LoRA injection failed: {exc}")
                print("[MOMENT] Available Linear module suffixes:")
                self.print_linear_module_suffixes(self.moment)

                if freeze_if_lora_fails:
                    print("[MOMENT] Falling back to frozen backbone.")
                    for param in self.moment.parameters():
                        param.requires_grad = False
                    self.use_lora = False
                else:
                    raise

    @staticmethod
    def _normalize_target_modules(target_modules):
        if isinstance(target_modules, str):
            return tuple(module.strip() for module in target_modules.split(",") if module.strip())
        return tuple(target_modules)

    @staticmethod
    def _adapter_name(expert_idx):
        return f"expert_{int(expert_idx)}"

    def _get_adapter_name(self, expert_idx):
        expert_idx = int(expert_idx)
        if expert_idx < 0 or expert_idx >= self.num_experts:
            raise IndexError(f"expert_idx={expert_idx} is out of range for num_experts={self.num_experts}.")
        return self.adapter_names[expert_idx]

    def _prepare_config_for_peft(self):
        if not hasattr(self.moment.config, "get"):
            setattr(
                self.moment.config,
                "get",
                lambda key, default=None: getattr(self.moment.config, key, default),
            )

    def _disable_gradient_checkpointing(self):
        encoder = getattr(self.moment, "encoder", None)
        if encoder is not None and hasattr(encoder, "gradient_checkpointing_disable"):
            encoder.gradient_checkpointing_disable()

    def print_linear_module_suffixes(self, model):
        suffixes = set()
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                suffixes.add(name.split(".")[-1])
        print(sorted(list(suffixes)))

    def print_trainable_parameters(self):
        trainable = sum(param.numel() for param in self.parameters() if param.requires_grad)
        total = sum(param.numel() for param in self.parameters())
        print(f"[MOMENT] Trainable params: {trainable:,}/{total:,} ({100 * trainable / total:.4f}%)")

    def forward(self, x_chunks_flat, expert_idx=0):
        if self.use_lora and hasattr(self.moment, "set_adapter"):
            self.moment.set_adapter(self._get_adapter_name(expert_idx))
        moment_in = x_chunks_flat.unsqueeze(1)
        moment_out = self.moment(x_enc=moment_in, reduction="none")
        z = extract_moment_features(moment_out)
        return z

    def save_pretrained(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        metadata = {
            "model_name": os.path.abspath(self.model_name) if os.path.exists(self.model_name) else self.model_name,
            "use_lora": bool(self.use_lora),
            "target_modules": list(self.target_modules),
            "patch_len": int(self.patch_len),
            "d_model": int(self.d_model),
            "num_experts": int(self.num_experts),
            "adapter_names": list(self.adapter_names),
        }
        if self.use_lora and self.num_experts == 1 and hasattr(self.moment, "save_pretrained"):
            adapter_dir = os.path.join(save_dir, "adapter")
            self.moment.save_pretrained(adapter_dir)
            metadata["adapter_dir"] = "adapter"
        with open(os.path.join(save_dir, "metadata.json"), "w", encoding="utf-8") as file_obj:
            json.dump(metadata, file_obj, ensure_ascii=False, indent=2)

    def save_expert_adapter(self, save_dir, expert_idx):
        if not self.use_lora or not hasattr(self.moment, "save_pretrained"):
            return
        adapter_name = self._get_adapter_name(expert_idx)
        os.makedirs(save_dir, exist_ok=True)
        self.moment.save_pretrained(save_dir, selected_adapters=[adapter_name])
        nested_dir = os.path.join(save_dir, adapter_name)
        if os.path.isdir(nested_dir):
            for filename in os.listdir(nested_dir):
                shutil.move(os.path.join(nested_dir, filename), os.path.join(save_dir, filename))
            shutil.rmtree(nested_dir)


class InterChunkGlobalTransformer(nn.Module):
    def __init__(
        self,
        in_dim=None,
        d_model=256,
        n_heads=4,
        num_layers=2,
        dropout=0.1,
        max_chunks=16,
        max_tokens_per_chunk=128,
    ):
        super().__init__()
        self.max_chunks = max_chunks
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.input_proj = nn.LazyLinear(d_model) if in_dim is None else nn.Linear(in_dim, d_model)

        self.token_pos_embedding = nn.Embedding(max_tokens_per_chunk, d_model)
        self.chunk_embedding = nn.Embedding(max_chunks, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z_local):
        bc_size, n_chunks, n_tokens, hidden_dim = z_local.shape
        if n_chunks > self.max_chunks:
            raise ValueError(f"Chunk count {n_chunks} exceeds max_chunks={self.max_chunks}.")
        if n_tokens > self.max_tokens_per_chunk:
            raise ValueError(
                f"Tokens per chunk {n_tokens} exceed max_tokens_per_chunk={self.max_tokens_per_chunk}."
            )

        z = z_local.reshape(bc_size, n_chunks * n_tokens, hidden_dim)
        z = self.input_proj(z)

        device = z.device
        token_ids = torch.arange(n_tokens, device=device).view(1, 1, n_tokens).expand(bc_size, n_chunks, n_tokens)
        chunk_ids = torch.arange(n_chunks, device=device).view(1, n_chunks, 1).expand(bc_size, n_chunks, n_tokens)

        pos = self.token_pos_embedding(token_ids.reshape(bc_size, n_chunks * n_tokens))
        chk = self.chunk_embedding(chunk_ids.reshape(bc_size, n_chunks * n_tokens))

        z = z + pos + chk
        z = self.encoder(z)
        z = self.norm(z)
        return z


class PatchConvReconstructionDecoder(nn.Module):
    def __init__(
        self,
        d_model=256,
        patch_len=8,
        hidden_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.to_patch = nn.Linear(hidden_dim, patch_len)

    def forward(self, z_global):
        hidden = z_global.transpose(1, 2).contiguous()
        hidden = self.conv(hidden).transpose(1, 2).contiguous()
        patches = self.to_patch(hidden)
        return patches.reshape(z_global.shape[0], -1)


class MomentLinearGate(nn.Module):
    """Independent source-tuned MOMENT encoder with a K-way linear head."""

    def __init__(
        self,
        num_experts,
        model_name=DEFAULT_MOMENT_MODEL_NAME,
        chunk_len=512,
        dropout=0.1,
        use_lora=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=("q", "v"),
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.chunk_len = int(chunk_len)
        self.encoder = MomentLocalEncoder(
            model_name=model_name,
            num_experts=1,
            use_lora=bool(use_lora),
            lora_r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=target_modules,
        )
        self.feature_dim = int(self.encoder.d_model)
        self.feature_norm = nn.LayerNorm(self.feature_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.feature_dim, self.num_experts)

    def prepare_source_training(self):
        for parameter in self.feature_norm.parameters():
            parameter.requires_grad = True
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    def encode_features(self, x):
        x = x.to(torch.float32)
        x = (x - x.mean(dim=1, keepdim=True)) / x.std(
            dim=1,
            keepdim=True,
            unbiased=False,
        ).clamp_min(1e-6)
        x_pad, _, _ = pad_to_multiple(x, self.chunk_len)
        batch_size, total_len, channels = x_pad.shape
        chunk_count = total_len // self.chunk_len
        chunks = split_chunks(x_pad, self.chunk_len)
        chunks = chunks.permute(0, 3, 1, 2).contiguous()
        chunks_flat = chunks.view(
            batch_size * channels * chunk_count,
            self.chunk_len,
        )
        encoded = self.encoder(chunks_flat, expert_idx=0)
        pooled = encoded.mean(dim=1)
        pooled = pooled.view(batch_size, channels, chunk_count, self.feature_dim)
        pooled = pooled.mean(dim=(1, 2))
        return self.feature_norm(pooled)

    def freeze_encoder_for_target(self):
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        for parameter in self.feature_norm.parameters():
            parameter.requires_grad = False
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    def source_trainable_parameters(self):
        return (
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def target_trainable_parameters(self):
        return self.classifier.parameters()

    def forward_from_features(self, features, training=True, return_features=False):
        """Run only the trainable gate head on already encoded features.

        The encoder and ``feature_norm`` are deliberately outside this method.
        During target adaptation they are frozen, so callers may reuse their
        output while retaining the exact classifier/dropout semantics of
        :meth:`forward`.  No state-dict or normalization behavior changes.
        """

        features = features.to(torch.float32)
        logits = self.classifier(self.dropout(features) if training else features)
        probabilities = F.softmax(logits, dim=-1)
        head_directions = F.normalize(self.classifier.weight, p=2, dim=1)
        if return_features:
            if training:
                return probabilities, head_directions, F.normalize(features, p=2, dim=1)
            return probabilities, F.normalize(features, p=2, dim=1)
        if training:
            return probabilities, head_directions
        return probabilities

    def forward(self, x, training=True, return_features=False):
        features = self.encode_features(x)
        return self.forward_from_features(
            features,
            training=training,
            return_features=return_features,
        )


class MomentHierarchicalGenerator(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.model_comment = str(
            getattr(configs, "model_comment", "")
        ).upper()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.num_experts = int(getattr(configs, "num_experts", 1))
        self.router_top_k = min(int(getattr(configs, "router_top_k", 1)), self.num_experts)
        self.gate_recon_ste = bool(int(getattr(configs, "gate_recon_ste", 1)))
        self.forecast_tasks = {"long_term_forecast", "short_term_forecast"}

        self.chunk_len = int(getattr(configs, "moment_chunk_len", 512))
        self.patch_len = int(getattr(configs, "moment_patch_len", 8))
        self.routing_mode = getattr(configs, "moment_routing_mode", "top1")
        requested_expert_channels = validate_expert_channel_mode(
            self.model_comment,
            self.enc_in,
            getattr(configs, "flywheel_expert_channels", None),
        )
        self.flywheel_expert_channels = requested_expert_channels
        self.expert_computed_channels = (
            4 if requested_expert_channels == "physical4" else int(self.enc_in)
        )

        self.normalize_layers = nn.ModuleList(
            [Normalize(configs.enc_in, affine=False) for _ in range(self.num_experts)]
        )
        self.local_encoder = MomentLocalEncoder(
            model_name=getattr(configs, "moment_model_name", DEFAULT_MOMENT_MODEL_NAME),
            num_experts=self.num_experts,
            use_lora=bool(int(getattr(configs, "moment_use_lora", 1))),
            lora_r=int(getattr(configs, "moment_lora_r", 8)),
            lora_alpha=int(getattr(configs, "moment_lora_alpha", 16)),
            lora_dropout=float(getattr(configs, "moment_lora_dropout", 0.05)),
            freeze_if_lora_fails=bool(int(getattr(configs, "moment_lora_fallback_freeze", 1))),
            target_modules=getattr(configs, "moment_lora_target_modules", "q,v"),
        )

        if self.patch_len != self.local_encoder.patch_len:
            print(
                f"[MOMENT] moment_patch_len={self.patch_len} does not match backbone patch_len={self.local_encoder.patch_len}. "
                f"Using backbone patch_len={self.local_encoder.patch_len}."
            )
            self.patch_len = self.local_encoder.patch_len

        if self.chunk_len % self.patch_len != 0:
            raise ValueError(
                f"moment_chunk_len={self.chunk_len} must be divisible by patch_len={self.patch_len}."
            )

        self.global_encoders = nn.ModuleList(
            [
                InterChunkGlobalTransformer(
                    in_dim=self.local_encoder.d_model,
                    d_model=int(getattr(configs, "moment_global_dim", 256)),
                    n_heads=int(getattr(configs, "moment_global_heads", 4)),
                    num_layers=int(getattr(configs, "moment_global_layers", 2)),
                    dropout=float(getattr(configs, "dropout", 0.1)),
                    max_chunks=int(getattr(configs, "moment_max_chunks", 16)),
                    max_tokens_per_chunk=int(getattr(configs, "moment_max_tokens_per_chunk", 128)),
                )
                for _ in range(self.num_experts)
            ]
        )

        self.expert_decoders = nn.ModuleList(
            [
                PatchConvReconstructionDecoder(
                    d_model=int(getattr(configs, "moment_global_dim", 256)),
                    patch_len=self.patch_len,
                    hidden_dim=int(getattr(configs, "moment_decoder_hidden", 256)),
                    dropout=float(getattr(configs, "dropout", 0.1)),
                )
                for _ in range(self.num_experts)
            ]
        )

        gate_arch = str(getattr(configs, "gate_arch", "moment_linear")).strip().lower()
        if gate_arch != "moment_linear":
            raise ValueError(
                "The v8 formal protocol requires gate_arch=moment_linear; "
                "legacy physical/router gates are no longer part of the mainline."
            )
        self.gate = MomentLinearGate(
            num_experts=self.num_experts,
            model_name=getattr(configs, "moment_gate_model_name", getattr(
                configs,
                "moment_model_name",
                DEFAULT_MOMENT_MODEL_NAME,
            )),
            chunk_len=int(getattr(configs, "moment_gate_chunk_len", self.chunk_len)),
            dropout=float(getattr(configs, "moment_gate_dropout", getattr(configs, "dropout", 0.1))),
            use_lora=bool(int(getattr(configs, "moment_gate_use_lora", 1))),
            lora_r=int(getattr(configs, "moment_gate_lora_r", 8)),
            lora_alpha=int(getattr(configs, "moment_gate_lora_alpha", 16)),
            lora_dropout=float(getattr(configs, "moment_gate_lora_dropout", 0.05)),
            target_modules=getattr(configs, "moment_gate_lora_target_modules", "q,v"),
        )

        self.shared_state_prefixes = []
        self.expert_state_prefixes = [
            "global_encoders",
            "expert_decoders",
            "normalize_layers",
        ]

    def _trim_output(self, x_hat):
        if self.task_name in self.forecast_tasks:
            return x_hat[:, -self.pred_len :, :]
        return x_hat

    def _run_expert(self, expert_idx, x_enc_sub):
        x_norm = self.normalize_layers[expert_idx](x_enc_sub, "norm")
        if self.flywheel_expert_channels == "physical4":
            # Normalize with the original 12-channel statistics first, then
            # send only physical channels through the expensive MOMENT /
            # global-transformer / decoder path.  The auxiliary channels are
            # deliberately not copied into the returned reconstruction.
            x_work = x_norm[..., :4]
        else:
            x_work = x_norm
        batch_size, _, n_channels = x_work.shape

        x_pad, orig_len, pad_len = pad_to_multiple(x_work, self.chunk_len)
        _, total_pad_len, _ = x_pad.shape
        n_chunks = total_pad_len // self.chunk_len

        chunks = split_chunks(x_pad, self.chunk_len)
        chunks = chunks.permute(0, 3, 1, 2).contiguous()
        chunks_flat = chunks.view(batch_size * n_channels * n_chunks, self.chunk_len)

        z_local = self.local_encoder(chunks_flat, expert_idx=expert_idx)
        n_tokens, hidden_dim = z_local.shape[1], z_local.shape[2]
        z_local = z_local.view(batch_size * n_channels, n_chunks, n_tokens, hidden_dim)

        z_global = self.global_encoders[expert_idx](z_local)
        x_hat_flat = self.expert_decoders[expert_idx](z_global)
        if x_hat_flat.shape[1] < total_pad_len:
            raise RuntimeError(
                f"Decoder output length {x_hat_flat.shape[1]} is shorter than padded length {total_pad_len}."
            )
        if x_hat_flat.shape[1] > total_pad_len:
            x_hat_flat = x_hat_flat[:, :total_pad_len]

        x_hat = x_hat_flat.view(batch_size, n_channels, total_pad_len).permute(0, 2, 1).contiguous()
        if pad_len > 0:
            x_hat = x_hat[:, :orig_len, :]

        if self.flywheel_expert_channels == "physical4":
            # Denormalization layers own statistics for all 12 channels.  Use
            # zero normalized placeholders to invoke the original first-four
            # channel statistics, then make the eight auxiliary outputs
            # explicit zero placeholders in the public [B,T,12] interface.
            x_hat = assemble_physical4_reconstruction(
                x_hat,
                x_norm,
                lambda values: self.normalize_layers[expert_idx](
                    values,
                    "denorm",
                ),
            )
        else:
            x_hat = self.normalize_layers[expert_idx](x_hat, "denorm")
        return self._trim_output(x_hat)

    def run_expert_subset(self, expert_idx, x_enc_sub):
        return self._run_expert(expert_idx, x_enc_sub.to(torch.float32))

    def reconstruct_all_experts(self, x_enc):
        recons = [self.run_expert_subset(expert_idx, x_enc) for expert_idx in range(self.num_experts)]
        return torch.stack(recons, dim=1)

    def _route_and_reconstruct(self, x_enc_raw):
        if self.training:
            gate_weights, protos_norm = self.gate(x_enc_raw, training=True)
        else:
            gate_weights = self.gate(x_enc_raw, training=False)
            protos_norm = None

        top1_weights, top1_indices = torch.max(gate_weights, dim=1)
        out_len = self.pred_len if self.task_name in self.forecast_tasks else x_enc_raw.shape[1]
        fake_mixed = torch.zeros(
            x_enc_raw.shape[0],
            out_len,
            x_enc_raw.shape[2],
            device=x_enc_raw.device,
            dtype=x_enc_raw.dtype,
        )

        use_topk = self.training and self.router_top_k > 1 and self.routing_mode == "top1"
        if use_topk:
            k_val = min(self.router_top_k, self.num_experts)
            topk_weights, topk_indices = torch.topk(gate_weights, k=k_val, dim=1)
            topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)

        for expert_idx in range(self.num_experts):
            batch_idx = (top1_indices == expert_idx).nonzero(as_tuple=True)[0]
            if use_topk:
                mask = topk_indices == expert_idx
                if not mask.any():
                    continue
                batch_idx = mask.any(dim=1).nonzero(as_tuple=True)[0]
            if len(batch_idx) == 0:
                continue

            dec_out = self.run_expert_subset(expert_idx, x_enc_raw[batch_idx])

            if use_topk:
                mask = topk_indices[batch_idx] == expert_idx
                sample_weights = topk_weights[batch_idx].masked_select(mask).to(dec_out.dtype).unsqueeze(-1).unsqueeze(-1)
                fake_mixed[batch_idx] += dec_out * sample_weights
            else:
                sample_weights = top1_weights[batch_idx].to(dec_out.dtype).unsqueeze(-1).unsqueeze(-1)
                if self.gate_recon_ste:
                    fake_mixed[batch_idx] = dec_out * (sample_weights / sample_weights.detach())
                else:
                    fake_mixed[batch_idx] = dec_out

        if self.training:
            return fake_mixed, gate_weights, top1_indices, protos_norm
        return fake_mixed, gate_weights, top1_indices

    def reconstruct(self, x_enc):
        routed = self._route_and_reconstruct(x_enc.to(torch.float32))
        return routed[0]

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x_enc = x_enc.to(torch.float32)
        routed = self._route_and_reconstruct(x_enc)
        if self.task_name in self.forecast_tasks:
            return routed
        return routed[0]

    def save_pretrained(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        self.local_encoder.save_pretrained(os.path.join(save_dir, "moment_local_encoder"))
        for expert_idx in range(self.num_experts):
            expert_dir = os.path.join(save_dir, f"expert_{expert_idx}")
            os.makedirs(expert_dir, exist_ok=True)
            self.local_encoder.save_expert_adapter(expert_dir, expert_idx)
        metadata = {
            "moment_model_name": os.path.abspath(self.local_encoder.model_name)
            if os.path.exists(self.local_encoder.model_name)
            else self.local_encoder.model_name,
            "chunk_len": self.chunk_len,
            "patch_len": self.patch_len,
            "num_experts": self.num_experts,
            "use_lora": bool(self.local_encoder.use_lora),
            "adapter_layout": "per_expert",
            "global_encoder_layout": "per_expert",
            "normalize_layout": "per_expert",
            "model_comment": self.model_comment,
            "flywheel_expert_channels": self.flywheel_expert_channels,
            "expert_computed_channels": self.expert_computed_channels,
            "auxiliary_reconstruction_valid": (
                False
                if self.flywheel_expert_channels == "physical4"
                else True
            ),
        }
        with open(os.path.join(save_dir, "moment_hier_metadata.json"), "w", encoding="utf-8") as file_obj:
            json.dump(metadata, file_obj, ensure_ascii=False, indent=2)
