"""
RetentionLayer.py  —  Retention modules for Scale-Net MTL VRP Solver
=====================================================================

Three components, each adapted from HRM-NCO (model.py) into the
MTLModel_ET / Scale-Net interface:

1. SpatialSemanticDecay
   Learned asymmetric decay kernel D[b,h,i,j] = exp(-λ_h · f_θ(coord_i,coord_j,...))
   Replaces the flat D=1 in EncoderRetentionLayer, giving the encoder genuine
   spatial-semantic inductive bias without O(N²) attention.

2. EncoderRetentionLayer  (upgraded)
   Now accepts an optional precomputed D_mat from SpatialSemanticDecay.
   Falls back to D=1 (orderless) when no kernel is provided.

3. HierarchicalRouteMemory  (replaces RouteRetentionMemory)
   S_local:  resets at depot → "what am I doing in this sub-tour"
   S_global: never resets, slow decay → "patterns across all sub-tours"
   Boundary injection: depot embedding added to S_global at sub-tour end
   Learned gating between local and global memory per step

4. DynamicTaskMemory  (new, plugs into MTL_Decoder)
   Instead of injecting a static multi_level_context once, DTM does:
       task_ctx_t = CrossAttn(query=E_task, key/value=S_global_t)
   So task conditioning changes per step based on evolving memory state.
   Replaces / augments the static multi_level_context pathway.

Interface conventions (unchanged from existing codebase):
   - All modules receive **model_params dict
   - Decoder memory: (batch, pomo, ...) tensors
   - reset_mask: bool (batch, pomo), True = vehicle just left depot
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ============================================================================
# SHARED UTILITY
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm.type_as(x) * self.weight


# ============================================================================
# 1.  SPATIAL-SEMANTIC DECAY KERNEL
# ============================================================================

class SpatialSemanticDecay(nn.Module):
    """
    Asymmetric decay kernel combining spatial distance and node features.

    D[b, h, i, j] = exp(-λ_h · f_θ(coord_i, coord_j, feat_i, feat_j, Δcoord))

    f_θ is a 2-layer MLP (in_dim=16 → hidden → 1, Softplus output > 0).
    Input: coord_i(2) + coord_j(2) + feat_i(5) + feat_j(5) + delta(2) = 16

    The asymmetry (D[i→j] ≠ D[j→i]) naturally encodes directional constraints
    such as time windows.

    Adapted from HRM-NCO/model.py — SpatialSemanticDecay class.
    Integrated here as a shared module computed once per encoder forward pass
    and reused across all EncoderRetentionLayers.
    """

    def __init__(self, **model_params):
        super().__init__()
        coord_dim  = 2
        feat_dim   = model_params.get('decay_feat_dim', 5)
        head_num   = model_params['head_num']
        hidden_dim = model_params.get('decay_hidden_dim', 32)
        log_lambda_init = model_params.get('retnet_log_lambda_init', 0.0)

        self.head_num = head_num
        in_dim = coord_dim * 3 + feat_dim * 2   # 2+2+5+5+2 = 16

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
            nn.Softplus(),   # output > 0 so exp(-λ·f) is always in (0,1]
        )
        nn.init.normal_(self.mlp[0].weight, std=0.01)
        nn.init.normal_(self.mlp[2].weight, std=0.01)

        # Per-head λ: scalar scale of the affinity output
        self.log_lambda = nn.Parameter(torch.full((head_num,), log_lambda_init))

    def forward(self, coords: torch.Tensor, node_feats: torch.Tensor) -> torch.Tensor:
        """
        coords:     (B, N, 2)   — node coordinates (depot + customers)
        node_feats: (B, N, 5)   — [demand_l, demand_b, tw_start, tw_end, service_t]
                                   zeros for depot / missing fields
        Returns D:  (B, H, N, N)
        """
        B, N, _ = coords.shape
        ci = coords.unsqueeze(2).expand(B, N, N, 2)
        cj = coords.unsqueeze(1).expand(B, N, N, 2)
        fi = node_feats.unsqueeze(2).expand(B, N, N, 5)
        fj = node_feats.unsqueeze(1).expand(B, N, N, 5)
        delta = ci - cj                             # directional offset i→j

        pair     = torch.cat([ci, cj, fi, fj, delta], dim=-1)   # (B,N,N,16)
        affinity = self.mlp(pair).squeeze(-1)                     # (B,N,N)

        lam = self.log_lambda.exp().view(1, self.head_num, 1, 1)  # (1,H,1,1)
        D   = torch.exp(-lam * affinity.unsqueeze(1))             # (B,H,N,N)
        return D


# ============================================================================
# 2.  ENCODER RETENTION LAYER  (upgraded with spatial-semantic decay)
# ============================================================================

class EncoderRetentionLayer(nn.Module):
    """
    Bidirectional retention layer for the VRP graph encoder.

    Parallel retention:
        Ret(X) = (Q K^T ⊙ D) V      [O(N² · d) if D is dense]
        Ret(X) = Q (K^T V)           [O(N · d²)  when D = 1]

    When a SpatialSemanticDecay kernel is provided (use_spatial_decay=True),
    the full (B, H, N, N) decay matrix is used — this is O(N²) but with much
    smaller constant than standard attention because no Softmax is needed and
    the kernel is shared across layers (computed once).

    When no kernel is provided (use_spatial_decay=False), falls back to
    D=1 / orderless retention which is O(N·d²) and fully permutation-invariant.

    Pre-norm with RMSNorm + SwiGLU FFN (matching HRM-NCO encoder style).
    Swish gate on retention output (original RetNet design).

    Interface: forward(x, D_mat=None) → x   shape (B, N, embedding_dim)
    """

    def __init__(self, **model_params):
        super().__init__()
        self.embedding_dim     = model_params['embedding_dim']
        self.head_num          = model_params['head_num']
        self.qkv_dim           = model_params['qkv_dim']
        self.use_spatial_decay = model_params.get('use_spatial_decay', False)
        d_inner = self.head_num * self.qkv_dim

        self.Wq = nn.Linear(self.embedding_dim, d_inner, bias=False)
        self.Wk = nn.Linear(self.embedding_dim, d_inner, bias=False)
        self.Wv = nn.Linear(self.embedding_dim, d_inner, bias=False)
        self.Wg = nn.Linear(self.embedding_dim, d_inner, bias=False)  # swish gate
        self.Wo = nn.Linear(d_inner, self.embedding_dim, bias=False)

        self.group_norm = nn.GroupNorm(self.head_num, d_inner)
        self.norm1 = RMSNorm(self.embedding_dim)
        self.norm2 = RMSNorm(self.embedding_dim)

        # SwiGLU FFN (matches HRM-NCO)
        ff_hidden = model_params['ff_hidden_dim']
        self.ff_w1 = nn.Linear(self.embedding_dim, ff_hidden, bias=False)
        self.ff_w2 = nn.Linear(self.embedding_dim, ff_hidden, bias=False)
        self.ff_w3 = nn.Linear(ff_hidden, self.embedding_dim, bias=False)

    def _swiglu(self, x):
        return self.ff_w3(F.silu(self.ff_w1(x)) * self.ff_w2(x))

    def forward(self, x: torch.Tensor, D_mat: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x:     (B, N, embedding_dim)
        D_mat: (B, H, N, N)  from SpatialSemanticDecay — optional
        """
        B, N, _ = x.shape
        H, d    = self.head_num, self.qkv_dim

        # --- Retention sub-layer (pre-norm) ---
        residual = x
        xn = self.norm1(x)

        Q = self.Wq(xn).reshape(B, N, H, d)
        K = self.Wk(xn).reshape(B, N, H, d)
        V = self.Wv(xn).reshape(B, N, H, d)
        G = F.silu(self.Wg(xn)).reshape(B, N, H, d)

        if self.use_spatial_decay and D_mat is not None:
            # Full O(N²·d) path with learned spatial-semantic decay
            # Q,K: (B,N,H,d) → (B,H,N,d)
            Q_ = Q.permute(0, 2, 1, 3)
            K_ = K.permute(0, 2, 1, 3)
            V_ = V.permute(0, 2, 1, 3)
            # (B,H,N,d) x (B,H,d,N) → (B,H,N,N)
            scores = torch.matmul(Q_, K_.transpose(-2, -1)) * (d ** -0.5)
            ret    = torch.matmul(scores * D_mat, V_)          # (B,H,N,d)
            out    = ret.permute(0, 2, 1, 3)                   # (B,N,H,d)
        else:
            # Orderless O(N·d²) path: D=1, permutation invariant
            S   = torch.einsum('bnhd,bnhe->bhde', K, V)        # (B,H,d,d)
            out = torch.einsum('bnhd,bhde->bnhe', Q, S)        # (B,N,H,d)

        # GroupNorm + swish gate
        out_flat  = out.reshape(B * N, H * d)
        out_flat  = self.group_norm(out_flat)
        out_flat  = out_flat.reshape(B, N, H, d)
        out_gated = (out_flat * G).reshape(B, N, H * d)
        out_proj  = self.Wo(out_gated)                         # (B,N,D)

        x = residual + out_proj

        # --- SwiGLU FFN sub-layer (pre-norm) ---
        x = x + self._swiglu(self.norm2(x))
        return x


# ============================================================================
# 3.  HIERARCHICAL ROUTE MEMORY  (replaces RouteRetentionMemory)
# ============================================================================

class HierarchicalRouteMemory(nn.Module):
    """
    Two-level recurrent retention state for autoregressive VRP decoding.

    S_local:  (B, P, H, d, d) — resets at depot, tracks current sub-tour
    S_global: (B, P, H, d, d) — never resets, slow decay, cross-sub-tour memory

    Update rule per step:
        kv        = k ⊗ v                              # outer product
        S_local  ← 0                 if at_depot
                 ← γ_l · S_local + kv   otherwise
        S_global ← γ_g · S_global + kv                # always
                   + W_boundary(depot_emb)             if at_depot (boundary injection)

    Retrieval:
        y_l    = q · S_local,    y_g = q · S_global
        gate   = σ(W_gate([y_l | y_g | q]))
        y      = gate ⊙ y_l + (1−gate) ⊙ y_g

    Adapted from HRM-NCO/model.py — HierarchicalRouteMemory class.
    Interface aligned with RouteRetentionMemory so MTL_Decoder swap is minimal.

    reset_mask convention (same as RouteRetentionMemory):
        bool (B, P), True = this rollout just returned to depot
        → triggers S_local reset + boundary injection into S_global
    """

    def __init__(self, **model_params):
        super().__init__()
        H  = model_params['head_num']
        d  = model_params['qkv_dim']
        De = model_params['embedding_dim']
        self.H, self.d, self.De = H, d, De

        gl_init = model_params.get('hrm_gamma_local_logit_init',  2.197)   # sigmoid≈0.9
        gg_init = model_params.get('hrm_gamma_global_logit_init', 4.595)   # sigmoid≈0.99
        self.gamma_local  = nn.Parameter(torch.full((H,), gl_init))
        self.gamma_global = nn.Parameter(torch.full((H,), gg_init))

        # Boundary injection: depot_emb → additive update to S_global
        b_std = model_params.get('hrm_boundary_std', 0.01)
        self.W_boundary = nn.Linear(De, H * d * d, bias=False)
        nn.init.normal_(self.W_boundary.weight, std=b_std)

        # Local/global gating
        self.W_gate = nn.Linear(H * d * 3, H * d, bias=True)
        nn.init.zeros_(self.W_gate.weight)
        nn.init.constant_(self.W_gate.bias, model_params.get('hrm_gate_bias_init', 0.0))

        # Projection layers (mirror RouteRetentionMemory interface)
        self.Wq = nn.Linear(De, H * d, bias=False)
        self.Wk = nn.Linear(De, H * d, bias=False)
        self.Wv = nn.Linear(De, H * d, bias=False)
        self.Wo = nn.Linear(H * d, De, bias=False)

        self.group_norm = nn.GroupNorm(H, H * d)
        self.norm1 = nn.LayerNorm(De)
        self.norm2 = nn.LayerNorm(De)
        ff_hidden = model_params['ff_hidden_dim']
        self.ff1 = nn.Linear(De, ff_hidden)
        self.ff2 = nn.Linear(ff_hidden, De)

    def init_state(self, batch_size: int, pomo_size: int,
                   device, dtype=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (S_local, S_global) both zeros (B, P, H, d, d)."""
        shape = (batch_size, pomo_size, self.H, self.d, self.d)
        return (
            torch.zeros(shape, device=device, dtype=dtype),
            torch.zeros(shape, device=device, dtype=dtype),
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        reset_mask: Optional[torch.Tensor] = None,
        depot_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x:          (B, P, De)   — current decoder token (encoded_last_node)
            state:      (S_local, S_global) each (B, P, H, d, d); None → zeros
            reset_mask: (B, P) bool, True = just returned to depot
            depot_emb:  (B, De)      — depot node embedding for boundary injection
                                       (None → zero injection, graceful degradation)
        Returns:
            out:   (B, P, De)
            state: (S_local_new, S_global_new)
        """
        B, P, _ = x.shape
        H, d    = self.H, self.d

        if state is None:
            S_local, S_global = self.init_state(B, P, x.device, x.dtype)
        else:
            S_local, S_global = state

        # Handle reset: S_local zeroed where at_depot; S_global gets boundary injection
        if reset_mask is not None:
            at_depot = reset_mask.bool()                     # (B, P)
            dep_mask = at_depot.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B,P,1,1,1)

            # S_local hard reset
            S_local = torch.where(dep_mask, torch.zeros_like(S_local), S_local)

            # Boundary injection into S_global
            if depot_emb is not None:
                bsig = self.W_boundary(depot_emb)            # (B, H*d*d)
                bsig = bsig.view(B, 1, H, d, d).expand(B, P, H, d, d)
                inject = torch.where(dep_mask, bsig, torch.zeros_like(bsig))
            else:
                inject = torch.zeros_like(S_global)
        else:
            inject = torch.zeros_like(S_global)

        # Flatten B×P for per-token computation
        BP = B * P
        x_flat = x.reshape(BP, self.De)

        # --- QKV ---
        xn = self.norm1(x_flat)
        q  = self.Wq(xn).reshape(BP, H, d)
        k  = self.Wk(xn).reshape(BP, H, d)
        v  = self.Wv(xn).reshape(BP, H, d)

        kv = torch.einsum('bhd,bhe->bhde', k, v)            # (BP, H, d, d)
        kv = kv.reshape(B, P, H, d, d)

        # Decay scalars per head
        gl = torch.sigmoid(self.gamma_local ).view(1, 1, H, 1, 1)
        gg = torch.sigmoid(self.gamma_global).view(1, 1, H, 1, 1)

        S_local_new  = gl * S_local  + kv
        S_global_new = gg * S_global + kv + inject

        # --- Retrieve ---
        q_ = q.reshape(B, P, H, d).unsqueeze(-2)            # (B,P,H,1,d)
        y_l = torch.matmul(q_, S_local_new ).squeeze(-2)    # (B,P,H,d)
        y_g = torch.matmul(q_, S_global_new).squeeze(-2)

        yl_f = y_l.reshape(B, P, H * d)
        yg_f = y_g.reshape(B, P, H * d)
        q_f  = q.reshape(B, P, H * d)

        gate = torch.sigmoid(self.W_gate(torch.cat([yl_f, yg_f, q_f], dim=-1)))
        y    = gate * yl_f + (1 - gate) * yg_f              # (B, P, H*d)

        # GroupNorm + project out
        y_norm = self.group_norm(y.reshape(B * P, H * d, 1)).reshape(B * P, H * d)
        out    = self.Wo(y_norm)                             # (BP, De)

        # Residual + FFN
        out_res = x_flat + out
        ffn_out = self.ff2(F.relu(self.ff1(self.norm2(out_res))))
        out_final = out_res + ffn_out                        # (BP, De)

        return (
            out_final.reshape(B, P, self.De),
            (S_local_new, S_global_new),
        )


# ============================================================================
# 4.  DYNAMIC TASK MEMORY  (plugs into MTL_Decoder)
# ============================================================================

class DynamicTaskMemory(nn.Module):
    """
    Dynamic Task Memory — per-step task conditioning via cross-attention
    between constraint embeddings and the evolving global route memory.

    Replaces / augments the static multi_level_context pathway in MTL_Decoder.

    At each decoding step t:
        task_ctx_t = CrossAttn(query=E_task, key/value=S_global_t)
        delta_q_t  = W_task_mod(task_ctx_t)          # (B·P, H·Dq)

    Contrast with static approach:
        context_expanded = multi_level_context.unsqueeze(1).expand(...)
        input_cat = cat([..., context_expanded], dim=2)   # same every step

    Usage in MTL_Decoder.forward():
        if self.use_dtm:
            delta_q = self.dtm(S_global, task_emb, num_starts=pomo_size)
            q = reshape_by_heads(self.Wq_last(input_cat_no_ctx), head_num) + delta_q
        else:
            q = reshape_by_heads(self.Wq_last(input_cat_with_ctx), head_num)

    task_emb is precomputed once per instance in MTLModel_ET.pre_forward()
    from the constraint tag vector (same as CaDA constraint prompt).

    Adapted from HRM-NCO/model.py — DynamicTaskMemory class.
    """

    def __init__(self, **model_params):
        super().__init__()
        H  = model_params['head_num']
        Dq = model_params['qkv_dim']
        D  = model_params['embedding_dim']
        n_constraints = model_params.get('n_constraints', 5)

        self.head_num = H
        self.qkv_dim  = Dq
        self.scale    = Dq ** -0.5

        # Constraint token embeddings: one learnable vector per constraint type
        self.task_embed = nn.Embedding(n_constraints, D)
        nn.init.normal_(self.task_embed.weight, std=0.02)

        # S_global → K, V  (mean-pool over key dim of state matrix first)
        S_flat_dim = H * Dq
        self.W_S_k = nn.Linear(S_flat_dim, H * Dq, bias=False)
        self.W_S_v = nn.Linear(S_flat_dim, H * Dq, bias=False)

        # Task tokens → Q
        self.W_task_q = nn.Linear(D, H * Dq, bias=False)

        # Project cross-attn output back to D, then modulate decoder query
        self.W_task_out = nn.Linear(H * Dq, D, bias=False)
        nn.init.zeros_(self.W_task_out.weight)   # zero init → identity at start

        self.W_task_mod = nn.Linear(D, H * Dq, bias=False)
        nn.init.zeros_(self.W_task_mod.weight)   # conservative init

        self.norm = nn.LayerNorm(D)

    def get_task_embedding(
        self,
        constraint_tag: torch.Tensor,   # (B, ≥5) binary flags [C, O, B, L, TW]
    ) -> torch.Tensor:
        """
        Returns E_task: (B, 5, D) — one embedding per constraint, zeroed if inactive.
        In MTLModel_ET, constraint_tag comes from reset_state.
        """
        flags = constraint_tag[:, :5].float()               # (B, 5)
        idx   = torch.arange(5, device=flags.device).unsqueeze(0)
        embs  = self.task_embed(idx).expand(flags.shape[0], -1, -1)  # (B, 5, D)
        return embs * flags.unsqueeze(-1)                   # zero inactive constraints

    def forward(
        self,
        S_global: torch.Tensor,      # (B, P, H, d, d)
        task_emb: torch.Tensor,      # (B, 5, D)  — from get_task_embedding()
        pomo_size: int,
    ) -> torch.Tensor:
        """
        Returns delta_q: (B, P, H*Dq) to be added to the base decoder query.
        """
        B, P, H, d, _ = S_global.shape
        BP = B * P
        Dq = self.qkv_dim

        # S_global → (B,P,H,d) via mean-pool over key dim
        S_vec    = S_global.mean(dim=-1)                    # (B, P, H, d)
        S_vec_bp = S_vec.reshape(BP, 1, H * d)             # (BP, 1, H*d)

        K = self.W_S_k(S_vec_bp).reshape(BP, 1, H, Dq).transpose(1, 2)  # (BP,H,1,Dq)
        V = self.W_S_v(S_vec_bp).reshape(BP, 1, H, Dq).transpose(1, 2)

        # task_emb (B,5,D) → expand to (BP,5,D) for flat BP computation
        task_exp = task_emb.unsqueeze(1).expand(B, P, 5, -1).reshape(BP, 5, -1)
        Q = self.W_task_q(task_exp).reshape(BP, 5, H, Dq).transpose(1, 2)  # (BP,H,5,Dq)

        # Cross-attention: task tokens attend to memory state
        score  = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (BP,H,5,1)
        weight = torch.softmax(score, dim=-1)
        ctx    = torch.matmul(weight, V)                             # (BP,H,5,Dq)

        # Pool task tokens → project to embedding_dim → modulate query
        ctx      = ctx.mean(dim=2).reshape(BP, H * Dq)              # (BP, H*Dq)
        task_ctx = self.norm(self.W_task_out(ctx))                   # (BP, D)
        delta_q  = self.W_task_mod(task_ctx)                         # (BP, H*Dq)

        return delta_q.reshape(B, P, H * Dq)


# ============================================================================
# BACKWARD COMPATIBILITY ALIAS
# ============================================================================
# Existing code that imports RouteRetentionMemory will still work,
# but HierarchicalRouteMemory is recommended for new experiments.
RouteRetentionMemory = HierarchicalRouteMemory