"""OFT-style regression head (Head B) and Qwen2.5-VL wrapper."""

from __future__ import annotations

import math

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU-only machine
    torch = None
    nn = None
    _HAS_TORCH = False


if _HAS_TORCH:

    class MLPResNetBlock(nn.Module):
        """Pre-LayerNorm MLP block with a residual connection."""

        def __init__(self, dim: int) -> None:
            super().__init__()
            self.ffn = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.ReLU(),
            )

        def forward(self, x):
            return x + self.ffn(x)

    class MLPResNet(nn.Module):
        """MLP with residual blocks, applied to the last dimension."""

        def __init__(
            self,
            num_blocks: int,
            input_dim: int,
            hidden_dim: int,
            output_dim: int,
        ) -> None:
            super().__init__()
            self.layer_norm1 = nn.LayerNorm(input_dim)
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.relu = nn.ReLU()
            self.blocks = nn.ModuleList(
                [MLPResNetBlock(hidden_dim) for _ in range(num_blocks)]
            )
            self.layer_norm2 = nn.LayerNorm(hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, output_dim)

        def forward(self, x):
            x = self.layer_norm1(x)
            x = self.relu(self.fc1(x))
            for block in self.blocks:
                x = block(x)
            x = self.layer_norm2(x)
            return self.fc2(x)

    class SinusoidalTimeEmbedding(nn.Module):
        """Sinusoidal embedding for a scalar timestep in ``[0, 1]``."""

        def __init__(self, dim: int) -> None:
            super().__init__()
            if dim <= 0:
                raise ValueError("dim must be positive")
            self.dim = int(dim)

        def forward(self, timestep):
            if timestep.dim() == 0:
                timestep = timestep.reshape(1)
            timestep = timestep.float()
            half = self.dim // 2
            if half == 0:
                return timestep.unsqueeze(-1)
            freqs = torch.exp(
                -math.log(10000.0)
                * torch.arange(
                    half, device=timestep.device, dtype=torch.float32
                )
                / half
            )
            args = timestep.unsqueeze(-1) * freqs.unsqueeze(0)
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if self.dim % 2:
                emb = torch.nn.functional.pad(emb, (0, 1))
            return emb

    class ResidualConvBlock(nn.Module):
        """Pre-LayerNorm 1D residual convolution block."""

        def __init__(
            self, dim: int, kernel_size: int = 3, dropout: float = 0.0
        ) -> None:
            super().__init__()
            padding = kernel_size // 2
            self.norm = nn.LayerNorm(dim)
            self.conv1 = nn.Conv1d(dim, dim, kernel_size, padding=padding)
            self.conv2 = nn.Conv1d(dim, dim, kernel_size, padding=padding)
            self.act = nn.GELU()
            self.dropout = nn.Dropout(float(dropout))

        def forward(self, x):
            h = self.norm(x).transpose(1, 2)
            h = self.act(self.conv1(h))
            h = self.dropout(h)
            h = self.conv2(h)
            return x + h.transpose(1, 2)

    class ResidualFlowRefiner(nn.Module):
        """Lightweight flow-matching refiner for pose deltas (zero-initialized).

        Inputs are a noisy pose delta ``(B, Q, 3)``, a timestep ``(B,)`` in
        ``[0, 1]`` and a per-query condition ``(B, Q, cond_dim)``.  The final
        projection is initialized to zero so a freshly built refiner predicts
        a zero velocity field, leaving the Phase E/J baseline prediction
        untouched until training moves the weights away from zero.
        """

        def __init__(
            self,
            cond_dim: int,
            refiner_dim: int = 256,
            num_blocks: int = 2,
            kernel_size: int = 3,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if cond_dim <= 0:
                raise ValueError("cond_dim must be positive")
            if refiner_dim <= 0:
                raise ValueError("refiner_dim must be positive")
            if num_blocks <= 0:
                raise ValueError("num_blocks must be positive")
            if kernel_size <= 0:
                raise ValueError("kernel_size must be positive")
            self.cond_dim = int(cond_dim)
            self.refiner_dim = int(refiner_dim)
            self.time_embed = SinusoidalTimeEmbedding(refiner_dim)
            self.time_mlp = nn.Sequential(
                nn.Linear(refiner_dim, refiner_dim),
                nn.GELU(),
                nn.Linear(refiner_dim, refiner_dim),
            )
            self.noisy_proj = nn.Linear(3, refiner_dim)
            self.cond_proj = nn.Linear(cond_dim, refiner_dim)
            self.blocks = nn.ModuleList(
                [
                    ResidualConvBlock(
                        refiner_dim,
                        kernel_size=kernel_size,
                        dropout=dropout,
                    )
                    for _ in range(num_blocks)
                ]
            )
            self.out_norm = nn.LayerNorm(refiner_dim)
            self.out_proj = nn.Linear(refiner_dim, 3)
            # Mandatory zero-init: a new refiner must be the identity residual.
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

        def forward(self, noisy_delta, timestep, cond):
            """Predict the flow velocity for ``(B, Q, 3)`` noisy deltas."""
            if noisy_delta.dim() != 3:
                raise ValueError("noisy_delta must be (B, Q, 3)")
            if noisy_delta.shape[-1] != 3:
                raise ValueError("noisy_delta last dimension must be 3")
            if cond.dim() != 3:
                raise ValueError("cond must be (B, Q, cond_dim)")
            if cond.shape[:2] != noisy_delta.shape[:2]:
                raise ValueError(
                    "cond and noisy_delta must share batch and query dims"
                )
            batch = noisy_delta.shape[0]
            t = timestep.to(device=noisy_delta.device, dtype=noisy_delta.dtype)
            if t.dim() == 0:
                t = t.expand(batch)
            elif t.shape[0] == 1 and batch != 1:
                t = t.expand(batch)
            elif t.shape[0] != batch:
                raise ValueError("timestep must be scalar or (B,)")
            time_feat = self.time_embed(t).to(
                dtype=self.noisy_proj.weight.dtype
            )
            time_feat = self.time_mlp(time_feat)
            hidden = (
                self.noisy_proj(noisy_delta)
                + self.cond_proj(cond)
                + time_feat.unsqueeze(1)
            )
            for block in self.blocks:
                hidden = block(hidden)
            return self.out_proj(self.out_norm(hidden))

        @torch.no_grad()
        def sample_delta(
            self,
            cond,
            steps: int = 8,
            num_samples: int = 8,
            deterministic: bool | None = None,
        ):
            """Integrate the learned velocity field with Euler steps.

            With ``deterministic`` (default when ``num_samples == 1``) the
            trajectory starts from ``z = 0``.  Otherwise Gaussian samples are
            drawn in antithetic pairs, so a zero-initialized refiner returns
            exactly zero while a trained refiner still averages samples.
            """
            if cond.dim() != 3:
                raise ValueError("cond must be (B, Q, cond_dim)")
            steps = int(steps)
            num_samples = int(num_samples)
            if steps <= 0:
                raise ValueError("steps must be positive")
            if num_samples <= 0:
                raise ValueError("num_samples must be positive")
            batch, num_queries = cond.shape[0], cond.shape[1]
            device, dtype = cond.device, cond.dtype
            if deterministic is None:
                deterministic = num_samples == 1

            if deterministic:
                delta = torch.zeros(
                    (batch, num_queries, 3), device=device, dtype=dtype
                )
                for step in range(steps):
                    t = torch.full(
                        (batch,), step / steps, device=device, dtype=dtype
                    )
                    delta = delta + self(delta, t, cond) / steps
                return delta

            pairs = num_samples // 2
            if pairs:
                noise = torch.randn(
                    (pairs, batch, num_queries, 3),
                    device=device,
                    dtype=dtype,
                )
                samples = torch.cat([noise, -noise], dim=0)
            else:
                samples = torch.empty(
                    (0, batch, num_queries, 3), device=device, dtype=dtype
                )
            if num_samples % 2:
                samples = torch.cat(
                    [
                        samples,
                        torch.zeros(
                            (1, batch, num_queries, 3),
                            device=device,
                            dtype=dtype,
                        ),
                    ],
                    dim=0,
                )
            cond_rep = (
                cond.unsqueeze(0)
                .expand(num_samples, -1, -1, -1)
                .reshape(num_samples * batch, num_queries, -1)
            )
            for step in range(steps):
                t = torch.full(
                    (num_samples * batch,),
                    step / steps,
                    device=device,
                    dtype=dtype,
                )
                velocity = self(
                    samples.reshape(num_samples * batch, num_queries, 3),
                    t,
                    cond_rep,
                )
                samples = samples + velocity.reshape(
                    num_samples, batch, num_queries, 3
                ) / steps
            if pairs:
                positive = samples[:pairs]
                negative = samples[pairs : 2 * pairs]
                paired = 0.5 * (positive + negative)
                total = paired.sum(dim=0) * 2.0
                if num_samples % 2:
                    total = total + samples[-1]
                return total / num_samples
            return samples.mean(dim=0)

    class TrajectoryRegressionHead(nn.Module):
        """Learnable query tokens followed by an MLP that predicts x, y, yaw, stop."""

        def __init__(
            self,
            hidden_size: int,
            num_queries: int = 32,
            hidden_dim: int | None = None,
            num_blocks: int = 2,
            dropout: float = 0.1,
            out_dim: int = 4,
            temporal_layers: int = 0,
            temporal_heads: int = 8,
            world_dim: int = 0,
            use_flow_refiner: bool = False,
            flow_hidden_dim: int = 256,
            flow_steps: int = 8,
        ) -> None:
            super().__init__()
            if hidden_size <= 0:
                raise ValueError("hidden_size must be positive")
            if num_queries <= 0:
                raise ValueError("num_queries must be positive")
            if temporal_layers < 0:
                raise ValueError("temporal_layers must be non-negative")
            if temporal_heads <= 0:
                raise ValueError("temporal_heads must be positive")
            if temporal_layers > 0 and hidden_size % temporal_heads:
                raise ValueError("hidden_size must be divisible by temporal_heads")
            if world_dim < 0:
                raise ValueError("world_dim must be non-negative")
            if flow_steps <= 0:
                raise ValueError("flow_steps must be positive")
            self.hidden_size = int(hidden_size)
            self.num_queries = int(num_queries)
            self.out_dim = int(out_dim)
            self.query_tokens = nn.Parameter(
                torch.randn(num_queries, hidden_size) * 0.02
            )
            self.dropout = nn.Dropout(float(dropout))
            self.temporal_encoder = None
            if temporal_layers > 0:
                self.step_pos_embed = nn.Parameter(
                    torch.randn(1, num_queries, hidden_size) * 0.02
                )
                layer = nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=temporal_heads,
                    dim_feedforward=hidden_size * 2,
                    dropout=float(dropout),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.temporal_encoder = nn.TransformerEncoder(
                    layer, num_layers=int(temporal_layers)
                )
            self.model = MLPResNet(
                num_blocks=num_blocks,
                input_dim=hidden_size,
                hidden_dim=hidden_dim or hidden_size,
                output_dim=out_dim,
            )
            self.world_dim = int(world_dim)
            self.use_flow_refiner = bool(use_flow_refiner)
            self.flow_hidden_dim = int(flow_hidden_dim)
            self.flow_steps = int(flow_steps)
            self.world_head = None
            self.length_head = None
            if self.world_dim > 0:
                self.world_head = nn.Sequential(
                    nn.LayerNorm(hidden_size),
                    nn.Linear(hidden_size, hidden_size // 2),
                    nn.GELU(),
                    nn.Linear(hidden_size // 2, self.world_dim),
                )
                self.length_head = nn.Sequential(
                    nn.LayerNorm(hidden_size),
                    nn.Linear(hidden_size, 1),
                    nn.Softplus(),
                )
            self.flow_refiner = None
            if self.use_flow_refiner:
                # Conditioning is query hidden state plus the base pose delta.
                self.flow_refiner = ResidualFlowRefiner(
                    cond_dim=hidden_size + 3,
                    refiner_dim=self.flow_hidden_dim,
                )

        def _encode(self, hidden_states):
            if self.temporal_encoder is not None:
                hidden_states = self.temporal_encoder(
                    hidden_states + self.step_pos_embed
                )
            return self.dropout(hidden_states)

        def forward(self, hidden_states):
            """Map ``(B, Q, H)`` query hidden states to ``(B, Q, out_dim)``."""
            return self.model(self._encode(hidden_states))

        def forward_with_aux(self, hidden_states):
            """Like :meth:`forward` but also return Phase K auxiliary heads."""
            hidden = self._encode(hidden_states)
            outputs = self.model(hidden)
            world_pred = None
            if self.world_head is not None:
                world_pred = self.world_head(hidden)
            length_pred = None
            if self.length_head is not None:
                pooled = hidden.mean(dim=1)
                length_pred = self.length_head(pooled).squeeze(-1)
            return {
                "outputs": outputs,
                "hidden": hidden,
                "world_pred": world_pred,
                "length_pred": length_pred,
            }

        def flow_condition(self, hidden, tau_base):
            """Build the ``(B, Q, H + 3)`` condition used by the refiner."""
            if self.flow_refiner is None:
                raise RuntimeError("use_flow_refiner=True is required")
            return torch.cat([hidden, tau_base], dim=-1)

        def sample_delta(
            self,
            cond,
            steps: int | None = None,
            num_samples: int = 8,
            deterministic: bool | None = None,
        ):
            """Sample a refined pose delta from the flow refiner."""
            if self.flow_refiner is None:
                raise RuntimeError("use_flow_refiner=True is required")
            return self.flow_refiner.sample_delta(
                cond,
                steps=self.flow_steps if steps is None else steps,
                num_samples=num_samples,
                deterministic=deterministic,
            )

        def split_outputs(self, outputs):
            """Split the head output into poses ``(B,Q,3)`` and stop logits."""
            return outputs[..., :3], outputs[..., 3]

    class HeadBModel(nn.Module):
        """Wrap a Qwen2.5-VL model and append learned queries to its input."""

        def __init__(
            self,
            base_model,
            head: TrajectoryRegressionHead,
            num_queries: int | None = None,
        ) -> None:
            super().__init__()
            self.base_model = base_model
            self.head = head
            self.num_queries = int(
                num_queries if num_queries is not None else head.num_queries
            )
            try:
                self.head.to(next(base_model.parameters()).device)
            except StopIteration:
                pass

        def train(self, mode: bool = True):
            super().train(mode)
            if mode and getattr(self.base_model, "is_gradient_checkpointing", False):
                self.base_model.train(True)
            else:
                self.base_model.eval()
            self.head.train(mode)
            return self

        def _image_token_id(self):
            config = self.base_model.config
            for source in (config, getattr(config, "text_config", None)):
                if source is not None and hasattr(source, "image_token_id"):
                    return int(source.image_token_id)
            return None

        def _encode_hidden(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_grid_thw=None,
            **kwargs,
        ):
            device = next(self.base_model.parameters()).device
            if input_ids is not None:
                input_ids = input_ids.to(device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            inputs_embeds = self.base_model.get_input_embeddings()(input_ids)

            # Merge visual features before appending query tokens.  Qwen's
            # multimodal model uses the image-token mask over ``input_ids``;
            # appending queries first would make that mask the wrong length.
            if pixel_values is not None:
                visual = getattr(self.base_model, "visual", None)
                if visual is None:
                    visual = self.base_model.model.visual
                pixel_values = pixel_values.to(
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                )
                if image_grid_thw is not None:
                    image_grid_thw = image_grid_thw.to(inputs_embeds.device)
                image_output = visual(
                    pixel_values, grid_thw=image_grid_thw
                )
                if hasattr(image_output, "last_hidden_state"):
                    image_embeds = image_output.last_hidden_state
                elif isinstance(image_output, (tuple, list)):
                    image_embeds = image_output[0]
                else:
                    image_embeds = image_output
                image_token_id = self._image_token_id()
                if image_token_id is not None:
                    image_mask = (input_ids == image_token_id).unsqueeze(-1)
                    image_embeds = image_embeds.reshape(
                        -1, image_embeds.shape[-1]
                    )
                    image_embeds = image_embeds.to(
                        device=inputs_embeds.device,
                        dtype=inputs_embeds.dtype,
                    )
                    inputs_embeds = inputs_embeds.masked_scatter(
                        image_mask, image_embeds
                    )

            batch_size = inputs_embeds.shape[0]
            queries = self.head.query_tokens.unsqueeze(0).expand(
                batch_size, -1, -1
            )
            queries = queries.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            inputs_embeds = torch.cat([inputs_embeds, queries], dim=1)

            if attention_mask is not None:
                query_mask = torch.ones(
                    (batch_size, self.num_queries),
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                )
                attention_mask = torch.cat(
                    [attention_mask, query_mask], dim=1
                )

            outputs = self.base_model.model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                pixel_values=None,
                image_grid_thw=None,
                output_hidden_states=True,
                use_cache=False,
                **kwargs,
            )
            hidden = outputs.last_hidden_state[:, -self.num_queries :, :]
            hidden = hidden.to(dtype=next(self.head.parameters()).dtype)
            return hidden

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_grid_thw=None,
            **kwargs,
        ):
            hidden = self._encode_hidden(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                **kwargs,
            )
            return self.head(hidden)

        def forward_with_aux(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_grid_thw=None,
            **kwargs,
        ):
            hidden = self._encode_hidden(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                **kwargs,
            )
            return self.head.forward_with_aux(hidden)

        @staticmethod
        def _unwrap_visual_output(image_output):
            if hasattr(image_output, "last_hidden_state"):
                return image_output.last_hidden_state
            if isinstance(image_output, (tuple, list)):
                return image_output[0]
            return image_output

        def _visual_module(self):
            visual = getattr(self.base_model, "visual", None)
            if visual is None:
                visual = self.base_model.model.visual
            return visual

        def encode_visual_pooled(self, pixel_values, image_grid_thw=None):
            """Mean-pool ``base_model.visual`` features per input image.

            Returns ``(N_imgs, visual_dim)`` detached features, suitable as the
            regression target for the Phase K world model.
            """
            if pixel_values is None:
                raise ValueError("pixel_values is required")
            visual = self._visual_module()
            try:
                param = next(visual.parameters())
                device, dtype = param.device, param.dtype
            except StopIteration:
                device, dtype = pixel_values.device, pixel_values.dtype
            pixel_values = pixel_values.to(device=device, dtype=dtype)
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device=device)
            with torch.no_grad():
                image_output = visual(pixel_values, grid_thw=image_grid_thw)
                feats = self._unwrap_visual_output(image_output)
                feats = feats.reshape(-1, feats.shape[-1])
                if image_grid_thw is not None:
                    merge_size = getattr(visual, "spatial_merge_size", None)
                    if merge_size is None:
                        config = getattr(visual, "config", None)
                        merge_size = (
                            getattr(config, "spatial_merge_size", 2)
                            if config is not None
                            else 2
                        )
                    merge_size = max(int(merge_size), 1)
                    counts = (
                        image_grid_thw.prod(dim=-1) // (merge_size * merge_size)
                    ).tolist()
                    if sum(counts) != feats.shape[0]:
                        num_images = int(image_grid_thw.shape[0])
                        if num_images and feats.shape[0] % num_images == 0:
                            counts = [feats.shape[0] // num_images] * num_images
                        else:
                            counts[-1] += feats.shape[0] - sum(counts)
                    groups = torch.split(feats, counts, dim=0)
                    pooled = torch.stack(
                        [group.mean(dim=0) for group in groups]
                    )
                else:
                    pooled = feats.mean(dim=0, keepdim=True)
            return pooled.detach()

else:  # pragma: no cover - local CPU-only machine

    class ResidualFlowRefiner:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for the flow refiner")

    class TrajectoryRegressionHead:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for the Head B regression head")

    class HeadBModel:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for the Head B model")
