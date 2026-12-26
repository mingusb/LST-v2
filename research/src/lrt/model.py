"""Liquid State Transformer with a bounded cache and delayed hidden outputs.

The decoder supports discrete tokens and continuous observations. The
frame-based model in kerr.vision reuses this streaming transition.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LRTConfig
from .attention import KVCache
from .layers import ContinuousODEInputEncoder, RingInputEncoder, FormalTransformerBlock
from .recirculation import RecirculationGate
from .generec import GeneRecCoupler


@dataclass
class InferenceState:
    """Incremental state. The bounded cache is separate from delayed feedback."""
    kv_caches: List[Optional[KVCache]]
    z_prev_s: Optional[torch.Tensor]  # [B, 1, D] deep source layer state from t-1
    step_idx: int | torch.Tensor


@dataclass
class ForwardTraces:
    """Intermediate hidden states & attention maps for criticality and GeneRec computation."""
    h_layers: List[torch.Tensor]          # post-block hidden states [B, T, D]
    h_pre_dest: Optional[torch.Tensor]    # bottom-up input arriving at dest_layer [B, T, D]
    h_dest_mixed: Optional[torch.Tensor]  # post-recirculation state entering dest_layer [B, T, D]
    h_src: Optional[torch.Tensor]         # output of source_layer [B, T, D]
    last_attns: List[torch.Tensor]        # per-layer attention at final query [B, H, T_visible]
    mean_alpha: torch.Tensor
    source_inputs: Optional[torch.Tensor] = None
    attention_path: Optional[torch.Tensor] = None


class LiquidRecirculatingTransformer(nn.Module):
    """
    Unified Causal Transformer supporting exact Hutter auditability, Mozer Recirculation,
    GeneRec bidirectional predictive settling, and both discrete and continuous domains.
    """

    def __init__(self, cfg: LRTConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        t = cfg.transformer
        r = cfg.recirculation
        g = cfg.generec

        self.d_model = t.d_model
        self.n_layers = t.n_layers
        self.mode = t.mode
        self.ring = t.ring_radius is not None
        self.target_var = cfg.resolved_target_var()

        # Frontend (discrete token embedding OR continuous ODE Fourier encoder)
        if t.mode == "discrete":
            self.token_emb = nn.Embedding(t.vocab_size, t.d_model)
            self.pos_emb = None if t.use_rope else nn.Embedding(t.max_seq_len, t.d_model)
            self.cont_encoder = None
            out_dim = t.vocab_size
        else:
            self.token_emb = None
            self.pos_emb = None if t.use_rope else nn.Embedding(t.max_seq_len, t.d_model)
            if self.ring:
                self.cont_encoder = RingInputEncoder(
                    t.input_dim, t.d_model, t.ring_radius, t.quadratic_features
                )
                out_dim = 1
            else:
                self.cont_encoder = ContinuousODEInputEncoder(
                    input_dim=t.input_dim,
                    d_model=t.d_model,
                    n_fourier=t.n_fourier_features,
                    fourier_scale=t.fourier_scale,
                )
                out_dim = t.output_dim if t.output_dim is not None else t.input_dim

        self.out_dim = out_dim
        inh_strength = g.inhibition_strength if g.enabled else 0.0

        self.layers = nn.ModuleList([
            FormalTransformerBlock(
                d_model=t.d_model,
                n_heads=t.n_heads,
                d_mlp=t.d_mlp,
                mlp_type=t.mlp_type,
                norm_type=t.norm_type,
                use_rope=t.use_rope,
                rope_base=t.rope_base,
                dropout=t.dropout,
                inhibition_strength=inh_strength,
                target_var=self.target_var,
            )
            for _ in range(t.n_layers)
        ])

        self.ln_f = nn.LayerNorm(t.d_model)
        self.unembed = nn.Linear(t.d_model, out_dim, bias=(t.mode == "continuous"))
        if not t.use_attention:
            # Remove the complete attention branch after initialization. The
            # remaining components start at exactly the teacher model's weights.
            for block in self.layers:
                block.attn = block.ln1 = block.post_attn_ln = None

        self.recirc_gate = (
            RecirculationGate(t.d_model, r, eps=cfg.criticality.eps)
            if r.enabled
            else None
        )

        # GeneRec bidirectional coupler (active in continuous mode or embedding-space discrete mode)
        generec_dim = out_dim if t.mode == "continuous" else t.d_model
        self.generec_coupler = (
            GeneRecCoupler(generec_dim, t.d_model, g, eps=cfg.criticality.eps)
            if (g.enabled and g.settling_enabled and r.enabled)
            else None
        )
        if self.generec_coupler is not None and t.mode == "continuous":
            self.generec_coupler.init_symmetric_to(self.unembed.weight)

    def encode_inputs(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        if self.mode == "discrete":
            h = self.token_emb(x)
        else:
            h = self.cont_encoder(x)
        if self.pos_emb is not None:
            B, T = h.shape[:2]
            positions = torch.arange(pos_offset, pos_offset + T, device=x.device).unsqueeze(0).expand(B, T)
            h = h + self.pos_emb(positions)
        return h

    def decode_outputs(self, h_final: torch.Tensor, raw_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        head_out = self.unembed(self.ln_f(h_final))
        if self.mode == "discrete":
            return head_out
        t = self.cfg.transformer
        if self.ring:
            # Restore [batch, time, sites] from the scalar readout per token.
            batch, length, sites = raw_x.shape
            head_out = head_out.reshape(batch, sites, length).transpose(1, 2)
            if t.use_euler_skip:
                return raw_x + t.dt * self.cont_encoder.dx_std * head_out
        if t.use_euler_skip:
            if raw_x is None:
                raise ValueError("raw_x must be provided when use_euler_skip=True")
            # Smoothly bounded normalized vector-field head + gentle off-attractor restoring damping
            dx_norm = 6.0 * torch.tanh(head_out / 6.0)
            return raw_x + t.dt * (dx_norm * self.cont_encoder.dx_std) - 0.002 * (raw_x - self.cont_encoder.state_mean)
        return head_out * self.cont_encoder.state_std + self.cont_encoder.state_mean

    def outcome_error(self, targets: torch.Tensor, preds: torch.Tensor) -> torch.Tensor:
        """Map a continuous target discrepancy to token layout for feedback."""
        if self.ring:
            scale = self.cont_encoder.dx_std * self.cfg.transformer.dt
            errors = (targets - preds.detach()) / scale
            batch, length, sites = errors.shape
            return errors.transpose(1, 2).reshape(batch * sites, length, 1)
        return (targets - preds.detach()) / self.cont_encoder.state_std

    def init_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> InferenceState:
        return InferenceState(
            kv_caches=[None for _ in range(self.n_layers)],
            z_prev_s=None,
            step_idx=0,
        )

    def _run_trunk_step(
        self,
        h_bu_d: torch.Tensor,
        z_prev_s: Optional[torch.Tensor],
        kv_caches: List[Optional[KVCache]],
        pos_offset: int,
        max_cache_len: Optional[int],
        return_attn: bool = False,
        source_input: Optional[List[torch.Tensor]] = None,
        gate_drive: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Optional[torch.Tensor]], torch.Tensor]:
        """
        Execute one temporal step (or block) through the recurrent trunk layers [d .. s],
        updating KV caches and performing r = n_settle recirculation passes.
        Returns: (h_dest_mixed, h_src, step_attns, mean_alpha)
        """
        r = self.cfg.recirculation
        d, s = r.dest_layer, r.source_layer
        cur_z_prev = z_prev_s
        alpha_acc = h_bu_d.new_zeros(())

        h_dest_mixed = h_bu_d
        h_cur = h_bu_d
        step_attns: List[Optional[torch.Tensor]] = []
        final_kvs: List[Optional[KVCache]] = []

        for settle_idx in range(r.n_settle):
            if cur_z_prev is not None:
                h_dest_mixed, alpha_val = self.recirc_gate(h_bu_d, cur_z_prev, step_idx=pos_offset)
                alpha_acc = alpha_val
            else:
                h_dest_mixed = h_bu_d

            if gate_drive is not None:
                if gate_drive.shape != h_dest_mixed.shape or r.n_settle != 1:
                    raise ValueError("A gate drive requires one compatible mixing step")
                h_dest_mixed = h_dest_mixed + gate_drive
            h_cur = h_dest_mixed
            step_attns = []
            final_kvs = []
            for l_idx in range(d, s + 1):
                if source_input is not None and l_idx == s and settle_idx == r.n_settle - 1:
                    source_input.append(h_cur)
                h_cur, new_kv, attn_l = self.layers[l_idx](
                    h_cur,
                    past_kv=kv_caches[l_idx],
                    pos_offset=pos_offset,
                    max_cache_len=max_cache_len,
                    return_attn=return_attn and (settle_idx == r.n_settle - 1),
                )
                final_kvs.append(new_kv)
                step_attns.append(attn_l)
            cur_z_prev = h_cur

        for offset_l, l_idx in enumerate(range(d, s + 1)):
            kv_caches[l_idx] = final_kvs[offset_l]

        return h_dest_mixed, h_cur, step_attns, alpha_acc

    def forward(
        self,
        x: torch.Tensor,
        return_traces: bool = False,
        return_state: bool = False,
        record_path: bool = False,
    ):
        """
        Full-sequence causal forward pass.
        Uses exact 3-stage splitting when Recirculation is enabled:
        - Layers [0 .. d-1]: 100% parallel across all T tokens
        - Layers [d .. s]: exact step-by-step (or blockwise) KV-cached recurrent trunk
        - Layers [s+1 .. L-1]: 100% parallel across all T tokens
        If `return_state=True`, returns `(out, traces, InferenceState)` so multi-step
        rollouts can warm up context using batched parallel Stage 1 & Stage 3.
        """
        B, T = x.shape[:2]
        r = self.cfg.recirculation
        max_cache = self.cfg.transformer.max_cache_len

        if record_path and (not return_traces or not r.enabled or r.block_size!=1 or T<8):
            raise ValueError("Recording a recurrent trajectory requires at least eight individual steps")
        h = self.encode_inputs(x, pos_offset=0)
        if T == 0:
            empty_out = self.decode_outputs(h, raw_x=x) if self.mode == "continuous" else self.unembed(self.ln_f(h))
            if return_state:
                return empty_out, None, self.init_state(B, device=x.device)
            return empty_out, None

        if not r.enabled:
            h_layers: List[torch.Tensor] = []
            last_attns: List[torch.Tensor] = []
            kv_caches: List[Optional[KVCache]] = [None for _ in range(self.n_layers)]
            for l_idx, layer in enumerate(self.layers):
                h, new_kv, attn_l = layer(
                    h, past_kv=None, pos_offset=0, max_cache_len=max_cache, return_attn=return_traces
                )
                kv_caches[l_idx] = new_kv
                if return_traces:
                    h_layers.append(h)
                    if attn_l is not None:
                        last_attns.append(attn_l)
            out = self.decode_outputs(h, raw_x=x)
            traces = None
            if return_traces:
                traces = ForwardTraces(
                    h_layers=h_layers,
                    h_pre_dest=None,
                    h_dest_mixed=None,
                    h_src=None,
                    last_attns=last_attns,
                    mean_alpha=torch.tensor(0.0, device=x.device),
                )
            if return_state:
                st = InferenceState(kv_caches=kv_caches, z_prev_s=None, step_idx=T)
                return out, traces, st
            return out, traces

        d, s = r.dest_layer, r.source_layer
        kv_caches = [None for _ in range(self.n_layers)]
        h_layers = []
        last_attns = []

        # Stage 1: Parallel layers 0 .. d-1
        for l_idx in range(d):
            h, new_kv, attn_l = self.layers[l_idx](
                h, past_kv=None, pos_offset=0, max_cache_len=max_cache, return_attn=return_traces
            )
            kv_caches[l_idx] = new_kv
            if return_traces:
                h_layers.append(h)
                if attn_l is not None:
                    last_attns.append(attn_l)

        h_pre_dest = h

        # Stage 2: Recurrent trunk layers d .. s (block_size=1 gives exact token recurrence)
        block = max(1, r.block_size)
        z_prev_s: Optional[torch.Tensor] = None
        h_dest_chunks: List[torch.Tensor] = []
        h_src_chunks: List[torch.Tensor] = []
        alpha_vals: List[torch.Tensor] = []
        trunk_last_attns: List[Optional[torch.Tensor]] = [None] * (s - d + 1)

        source_inputs=[] if record_path else None
        attention_path=[]
        for t0 in range(0, T, block):
            t1 = min(t0 + block, T)
            h_chunk = h_pre_dest[:, t0:t1, :]
            if z_prev_s is not None and z_prev_s.size(1) != h_chunk.size(1):
                z_broadcast = z_prev_s[:, -1:, :].expand(-1, h_chunk.size(1), -1)
            else:
                z_broadcast = z_prev_s

            is_last_chunk = (t1 == T)
            h_d_mix, h_s_cur, step_attns, alpha_val = self._run_trunk_step(
                h_bu_d=h_chunk,
                z_prev_s=z_broadcast,
                kv_caches=kv_caches,
                pos_offset=t0,
                max_cache_len=max_cache,
                return_attn=return_traces and (is_last_chunk or (record_path and t0>=7)),
                source_input=source_inputs,
            )
            if record_path and t0>=7:
                attention_path.append(torch.stack(step_attns).mean(0))
            h_dest_chunks.append(h_d_mix)
            h_src_chunks.append(h_s_cur)
            alpha_vals.append(alpha_val)
            z_prev_s = h_s_cur
            if return_traces and is_last_chunk:
                trunk_last_attns = step_attns

        h_dest_seq = torch.cat(h_dest_chunks, dim=1)
        h_src_seq = torch.cat(h_src_chunks, dim=1)
        h = h_src_seq

        if return_traces:
            h_layers.append(h_src_seq)
            for a in trunk_last_attns:
                if a is not None:
                    last_attns.append(a)

        # Stage 3: Parallel layers s+1 .. L-1
        for l_idx in range(s + 1, self.n_layers):
            h, new_kv, attn_l = self.layers[l_idx](
                h, past_kv=None, pos_offset=0, max_cache_len=max_cache, return_attn=return_traces
            )
            kv_caches[l_idx] = new_kv
            if return_traces:
                h_layers.append(h)
                if attn_l is not None:
                    last_attns.append(attn_l)

        out = self.decode_outputs(h, raw_x=x)
        traces = None
        if return_traces:
            mean_alpha = torch.stack(alpha_vals).mean() if alpha_vals else torch.tensor(0.0, device=x.device)
            traces = ForwardTraces(
                h_layers=h_layers,
                h_pre_dest=h_pre_dest,
                h_dest_mixed=h_dest_seq,
                h_src=h_src_seq,
                last_attns=last_attns,
                mean_alpha=mean_alpha,
                source_inputs=torch.cat(source_inputs,1) if record_path else None,
                attention_path=torch.stack(attention_path,1) if record_path else None,
            )
        if return_state:
            last_z = h_src_seq[:, -1:, :]
            st = InferenceState(kv_caches=kv_caches, z_prev_s=last_z, step_idx=T)
            return out, traces, st
        return out, traces

    def step(
        self,
        x_t: torch.Tensor,
        state: InferenceState,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, InferenceState, Dict[str, torch.Tensor]]:
        """
        Single-step incremental forward pass with rolling KV cache and Recirculation.
        Args:
            x_t: [B, 1] discrete token IDs or [B, 1, D_in] continuous vector
            state: InferenceState from previous step
        """
        h = self.encode_inputs(x_t, pos_offset=state.step_idx)
        return self.step_encoded(x_t, h, state, return_attn)

    def step_encoded(
        self,
        x_t: torch.Tensor,
        h: torch.Tensor,
        state: InferenceState,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, InferenceState, Dict[str, torch.Tensor]]:
        """Advance one state using a supplied bottom-up drive and the raw input."""
        return self.step_driven(x_t,h,state,return_attn,gate_drive=None)

    def step_driven(
        self,
        x_t: torch.Tensor,
        h: torch.Tensor,
        state: InferenceState,
        return_attn: bool = False,
        *,
        gate_drive: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, InferenceState, Dict[str, torch.Tensor]]:
        """Apply an optional second input to the gate, before either layer.

        This input must be known at forecast time. The step method and all
        baseline arms omit it. The monitor records the actual applied value.
        """
        if gate_drive is not None and not self.cfg.recirculation.enabled:
            raise ValueError("No gate to control")
        r = self.cfg.recirculation
        max_cache = self.cfg.transformer.max_cache_len
        t_idx = state.step_idx
        new_kvs = list(state.kv_caches)
        attns: List[torch.Tensor] = []

        if not r.enabled:
            for l_idx, layer in enumerate(self.layers):
                h_in = h
                h, new_kv, attn_l = layer(
                    h, past_kv=new_kvs[l_idx], pos_offset=t_idx,
                    max_cache_len=max_cache, return_attn=return_attn,
                )
                new_kvs[l_idx] = new_kv
                if attn_l is not None:
                    attns.append(attn_l)
            out = self.decode_outputs(h, raw_x=x_t)
            next_state = InferenceState(kv_caches=new_kvs, z_prev_s=None, step_idx=t_idx + 1)
            info = {"h_final": h, "h_src": h, "h_in": h_in, "attns": attns}
            return out, next_state, info

        d, s = r.dest_layer, r.source_layer
        for l_idx in range(d):
            h, new_kv, attn_l = self.layers[l_idx](
                h, past_kv=new_kvs[l_idx], pos_offset=t_idx,
                max_cache_len=max_cache, return_attn=return_attn,
            )
            new_kvs[l_idx] = new_kv
            if attn_l is not None:
                attns.append(attn_l)

        source_input = []
        h_bottom_up = h
        h_dest_mixed, h_src, trunk_attns, alpha_val = self._run_trunk_step(
            h_bu_d=h,
            z_prev_s=state.z_prev_s,
            kv_caches=new_kvs,
            pos_offset=t_idx,
            max_cache_len=max_cache,
            return_attn=return_attn,
            source_input=source_input,
            gate_drive=gate_drive,
        )
        for a in trunk_attns:
            if a is not None:
                attns.append(a)

        h = h_src
        for l_idx in range(s + 1, self.n_layers):
            h, new_kv, attn_l = self.layers[l_idx](
                h, past_kv=new_kvs[l_idx], pos_offset=t_idx,
                max_cache_len=max_cache, return_attn=return_attn,
            )
            new_kvs[l_idx] = new_kv
            if attn_l is not None:
                attns.append(attn_l)

        out = self.decode_outputs(h, raw_x=x_t)
        next_state = InferenceState(kv_caches=new_kvs, z_prev_s=h_src, step_idx=t_idx + 1)
        info = {
            "h_final": h,
            "h_dest": h_dest_mixed,
            "h_src": h_src,
            "h_in": source_input[0],
            "h_bu": h_bottom_up,
            "alpha": alpha_val,
            "attns": attns,
        }
        if gate_drive is not None:
            info["gate_drive"]=gate_drive
        return out, next_state, info

    def compute_generec_settling_loss(
        self,
        traces: ForwardTraces,
        preds: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        GeneRec Plus-Phase Bidirectional Settling (O'Reilly 1996):
        Using the minus-phase states (h_dest_mixed, h_src, preds) from `forward(..., return_traces=True)`,
        inject attenuated outcome discrepancy into source layer s, recirculate downward to dest
        layer d, and compute temporal-derivative alignment loss.
        """
        if self.generec_coupler is None or traces.h_pre_dest is None or traces.h_src is None:
            zero = torch.tensor(0.0, device=preds.device)
            return zero, {}

        h_s_minus = traces.h_src
        h_d_minus = traces.h_dest_mixed

        if self.mode == "continuous":
            # Normalized outcome discrepancy in state space
            outcome_delta = self.outcome_error(targets, preds)
            bu_weight = self.unembed.weight
        else:
            # Exact GeneRec top-down error projection: (one_hot(y) - p) @ W_u into d_model space
            V = preds.size(-1)
            probs = F.softmax(preds.detach(), dim=-1)
            tgt_clamped = torch.clamp(targets, min=0, max=V - 1)
            one_hot = F.one_hot(tgt_clamped, num_classes=V).to(probs.dtype)
            if valid_mask is not None:
                err_out = (one_hot - probs) * valid_mask.unsqueeze(-1).to(probs.dtype)
            else:
                err_out = one_hot - probs
            outcome_delta = err_out @ self.unembed.weight.detach()
            bu_weight = None

        # Clamp outcome at source layer s (plus phase)
        h_s_plus = self.generec_coupler.clamp_plus_source(h_s_minus, outcome_delta)

        # Recirculate plus-phase deep state back down to destination layer d
        T = h_s_plus.size(1)
        if T > 1:
            steps = torch.arange(1, T, device=preds.device)[None, :, None]
            settled, _ = self.recirc_gate(
                traces.h_pre_dest[:, 1:].detach(), h_s_plus[:, :-1], step_idx=steps
            )
            h_d_plus = torch.cat((h_d_minus[:, :1], settled), dim=1)
        else:
            h_d_plus = h_d_minus

        return self.generec_coupler.compute_losses_and_diagnostics(
            h_d_minus=h_d_minus,
            h_s_minus=h_s_minus,
            h_d_plus=h_d_plus,
            h_s_plus=h_s_plus,
            bottom_up_weight=bu_weight,
            diagnostics=diagnostics,
        )


# Scientific name with the original class retained for existing callers.
LiquidStateTransformer = LiquidRecirculatingTransformer
