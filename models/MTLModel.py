import torch
import torch.nn as nn
import torch.nn.functional as F
import collections
from .RetentionLayer import (
    RouteRetentionMemory,        # = HierarchicalRouteMemory alias
    HierarchicalRouteMemory,
    EncoderRetentionLayer,
    SpatialSemanticDecay,
    DynamicTaskMemory,
)

# The top-level model you will use
__all__ = ['MTLModel_ET']


# ==============================================================================
# U-NET ENCODER AND HELPER MODULES (WITH MODIFICATIONS)
# ==============================================================================

class gPool(nn.Module):
    def __init__(self, in_channels, target_num_nodes):
        super().__init__()
        self.target_num_nodes = target_num_nodes
        self.proj = nn.Linear(in_channels, 1)

    def forward(self, x):
        scores = self.proj(x).squeeze(-1)
        k = min(self.target_num_nodes, x.size(1))
        _, top_k_indices = torch.topk(scores, k, dim=1)
        top_k_indices, _ = torch.sort(top_k_indices, dim=1)
        pooled_x = x.gather(1, top_k_indices.unsqueeze(-1).expand(-1, -1, x.size(2)))
        return pooled_x, top_k_indices


class gUnpool(nn.Module):
    def forward(self, coarse_features, original_size, indices):
        batch_size, _, embed_dim = coarse_features.shape
        output = torch.zeros(batch_size, original_size, embed_dim, device=coarse_features.device)
        output.scatter_(1, indices.unsqueeze(-1).expand(-1, -1, embed_dim), coarse_features)
        return output


class UNet_Encoder(nn.Module):
    """
    MODIFIED U-Net Encoder.
    It now returns the final node embeddings AND a concatenated vector of
    context summaries from every level of the U-Net.
    """
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        self.node_schedule = [75, 50, 25]
        self.unet_layers_per_level = self.model_params.get('unet_layers_per_level', 1)
        self.use_spatial_decay = self.model_params.get('use_spatial_decay', False)
        
        self.embedding_depot = nn.Linear(2, embedding_dim)
        self.embedding_node = nn.Linear(5, embedding_dim)

        # Shared spatial-semantic decay kernel (computed once, reused across layers)
        # Only instantiated when use_spatial_decay=True
        if self.use_spatial_decay:
            self.decay_kernel = SpatialSemanticDecay(**model_params)
        else:
            self.decay_kernel = None

        self.down_convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        for num_pooled_nodes in self.node_schedule:
            self.down_convs.append(
                nn.Sequential(*[EncoderLayer(**model_params) for _ in range(self.unet_layers_per_level)])
            )
            self.pools.append(gPool(embedding_dim, num_pooled_nodes))

        self.bottleneck_convs = nn.Sequential(
            *[EncoderLayer(**model_params) for _ in range(self.unet_layers_per_level)]
        )

        self.up_convs = nn.ModuleList()
        self.unpools = nn.ModuleList()
        self.up_fusion_layers = nn.ModuleList()
        for _ in self.node_schedule:
            self.unpools.append(gUnpool())
            self.up_fusion_layers.append(nn.Linear(embedding_dim * 2, embedding_dim))
            self.up_convs.append(
                nn.Sequential(*[EncoderLayer(**model_params) for _ in range(self.unet_layers_per_level)])
            )

    def forward(self, depot_xy, node_xy_demand_tw):
        x = torch.cat((self.embedding_depot(depot_xy), self.embedding_node(node_xy_demand_tw)), dim=1)
        
        # Precompute spatial-semantic decay matrix once for entire forward pass
        # coords: (B, N+1, 2), node_feats: (B, N+1, 5)
        if self.use_spatial_decay and self.decay_kernel is not None:
            B = depot_xy.size(0)
            # coords: (B, N+1, 2) — depot coord + customer coords
            coords = torch.cat([depot_xy, node_xy_demand_tw[:, :, :2]], dim=1)

            # node_feats: (B, N+1, 5)
            # depot row = all zeros (no demand, no time window)
            # customer rows = [demand, tw_start, tw_end] → zero-pad to 5
            cust_raw   = node_xy_demand_tw[:, :, 2:]                             # (B, N, 3)
            pad_cust   = torch.zeros(B, cust_raw.size(1), 5 - cust_raw.size(2),
                                     device=depot_xy.device, dtype=depot_xy.dtype)
            cust_feats = torch.cat([cust_raw, pad_cust], dim=2)                  # (B, N, 5)
            depot_feats = torch.zeros(B, 1, 5,
                                      device=depot_xy.device, dtype=depot_xy.dtype)
            node_feats  = torch.cat([depot_feats, cust_feats], dim=1)            # (B, N+1, 5)
            D_mat = self.decay_kernel(coords, node_feats)                        # (B, H, N+1, N+1)
        else:
            D_mat = None

        level_context_vectors = []

        # --- Downsampling Path ---
        skip_connections = []
        pooling_indices = []
        for i in range(len(self.node_schedule)):
            x = self.down_convs[i](x)
            skip_connections.append(x)
            level_context_vectors.append(x.mean(dim=1))
            pooled_x, indices = self.pools[i](x)
            pooling_indices.append(indices)
            x = pooled_x
            
        # --- Bottleneck ---
        x = self.bottleneck_convs(x)
        level_context_vectors.append(x.mean(dim=1))

        # --- Upsampling Path ---
        skip_connections.reverse()
        pooling_indices.reverse()
        
        for i in range(len(self.up_convs)):
            x = self.unpools[i](x, skip_connections[i].size(1), pooling_indices[i])
            x = torch.cat([x, skip_connections[i]], dim=2)
            x = F.relu(self.up_fusion_layers[i](x))
            x = self.up_convs[i](x)
        
        multi_level_context = torch.cat(level_context_vectors, dim=1)

        # Return D_mat so MTLModel_ET can pass it to EncoderRetentionLayer
        return x, multi_level_context, D_mat

class MTLModel_ET(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        self.encoder = UNet_Encoder(**model_params)
        self.decoder = MTL_Decoder(**model_params)

        # --- Encoder global refinement after U-Net ---
        # use_retention_encoder=True  → EncoderRetentionLayer (O(N·d²) or O(N²) with spatial decay)
        # use_retention_encoder=False → standard EncoderLayer attention (default)
        self.use_retention_encoder = model_params.get('use_retention_encoder', False)
        refinement_layer_num = model_params.get('refinement_layer_num', 2)

        if self.use_retention_encoder:
            self.global_refinement_layers = nn.ModuleList(
                [EncoderRetentionLayer(**model_params) for _ in range(refinement_layer_num)]
            )
        else:
            self.global_refinement_layers = nn.ModuleList(
                [EncoderLayer(**model_params) for _ in range(refinement_layer_num)]
            )

        # --- Dynamic Task Memory (DTM) ---
        # use_dtm=True  → per-step dynamic task conditioning via CrossAttn(E_task, S_global)
        # use_dtm=False → static multi_level_context from U-Net (default, backward compat)
        self.use_dtm = model_params.get('use_dtm', False)
        if self.use_dtm:
            self.dtm = DynamicTaskMemory(**model_params)

        self.encoded_nodes = None
        self.multi_level_context = None
        self.task_emb = None   # precomputed once per instance, used by DTM each step
        self.device = torch.device('cuda', torch.cuda.current_device()) if 'device' not in model_params.keys() else model_params['device']

    def pre_forward(self, reset_state):
        depot_xy = reset_state.depot_xy
        node_xy = reset_state.node_xy
        node_demand = reset_state.node_demand
        node_tw_start = reset_state.node_tw_start
        node_tw_end = reset_state.node_tw_end
        
        node_xy_demand_tw = torch.cat((node_xy, node_demand[:, :, None], node_tw_start[:, :, None], node_tw_end[:, :, None]), dim=2)
        
        # 1. U-Net encoder → also returns D_mat (spatial decay, may be None)
        unet_output_nodes, self.multi_level_context, D_mat = self.encoder(depot_xy, node_xy_demand_tw)
        
        # 2. Global refinement (attention or retention)
        refined_nodes = unet_output_nodes
        for layer in self.global_refinement_layers:
            if self.use_retention_encoder and isinstance(layer, EncoderRetentionLayer):
                refined_nodes = layer(refined_nodes, D_mat=D_mat)
            else:
                refined_nodes = layer(refined_nodes)
            
        self.encoded_nodes = refined_nodes
        self.decoder.set_kv(self.encoded_nodes)

        # 3. Precompute task embeddings once per instance (for DTM)
        if self.use_dtm and hasattr(reset_state, 'constraint_tag'):
            self.task_emb = self.dtm.get_task_embedding(reset_state.constraint_tag)
        else:
            self.task_emb = None
        
    def set_eval_type(self, eval_type):
        self.eval_type = eval_type
        
    def forward(self, state, selected=None):
        batch_size = state.BATCH_IDX.size(0)
        pomo_size = state.BATCH_IDX.size(1)
        
        if state.selected_count < 2:
            if state.selected_count == 0:
                selected = torch.zeros(size=(batch_size, pomo_size), dtype=torch.long).to(self.device)
            else: # state.selected_count == 1
                selected = state.START_NODE
            prob = torch.ones(size=(batch_size, pomo_size))
        else:
            encoded_last_node = _get_encoding(self.encoded_nodes, state.current_node)
            attr = torch.cat((state.load[:, :, None], state.current_time[:, :, None], state.length[:, :, None], state.open[:, :, None]), dim=2)
            
            # Compute dynamic task delta_q if DTM enabled and S_global available
            dtm_delta_q = None
            if self.use_dtm and self.task_emb is not None \
                    and self.decoder.use_retention_decoder \
                    and self.decoder.route_memory_state is not None:
                _, S_global = self.decoder.route_memory_state   # (B, P, H, d, d)
                dtm_delta_q = self.dtm(S_global, self.task_emb, pomo_size=pomo_size)

            probs = self.decoder(
                encoded_last_node,
                attr,
                self.multi_level_context,
                ninf_mask=state.ninf_mask,
                reset_mask=(state.current_node == 0),
                dtm_delta_q=dtm_delta_q,
            )

            if selected is None:
                if self.training or self.eval_type == 'softmax':
                    selected = probs.reshape(batch_size * pomo_size, -1).multinomial(1).squeeze(dim=1).reshape(batch_size, pomo_size)
                else:
                    selected = probs.argmax(dim=2)
            
            prob = probs[state.BATCH_IDX, state.POMO_IDX, selected].reshape(batch_size, pomo_size)

        return selected, prob


class MTL_Decoder(nn.Module):
    """
    Decoder nhận multi-level context từ U-Net encoder.
    Hỗ trợ:
      - HierarchicalRouteMemory (S_local + S_global) thay RouteRetentionMemory cũ
      - DynamicTaskMemory delta_q (passed từ MTLModel_ET.forward)
    """
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        num_context_levels = 3 + 1
        context_dim = embedding_dim * num_context_levels
        self.use_retention_decoder = self.model_params.get('use_retention_decoder', False)

        self.Wq_last = nn.Linear(embedding_dim + 4 + context_dim, head_num * qkv_dim, bias=False)
        if self.use_retention_decoder:
            self.retention_in = nn.Linear(embedding_dim + 4 + context_dim, embedding_dim)
            # HierarchicalRouteMemory replaces RouteRetentionMemory
            self.route_retention = HierarchicalRouteMemory(**model_params)
            self.Wq_retained = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
            # route_memory_state is now a tuple (S_local, S_global)
            self.route_memory_state = None

        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.k, self.v, self.single_head_key = None, None, None

    def set_kv(self, encoded_nodes):
        head_num = self.model_params['head_num']
        self.k = reshape_by_heads(self.Wk(encoded_nodes), head_num=head_num)
        self.v = reshape_by_heads(self.Wv(encoded_nodes), head_num=head_num)
        self.single_head_key = encoded_nodes.transpose(1, 2)
        self.reset_retention_state()

    def reset_retention_state(self):
        if self.use_retention_decoder:
            self.route_memory_state = None   # (S_local, S_global) tuple, None = uninit

    def forward(self, encoded_last_node, attr, multi_level_context,
                ninf_mask, reset_mask=None, dtm_delta_q=None,
                depot_emb=None):
        """
        encoded_last_node:  (B, P, D)
        attr:               (B, P, 4)
        multi_level_context:(B, context_dim)
        ninf_mask:          (B, P, N)
        reset_mask:         (B, P) bool — True when vehicle at depot
        dtm_delta_q:        (B, P, H*Dq) optional — from DynamicTaskMemory
        depot_emb:          (B, D) optional — depot node embedding for HRM boundary
        """
        batch_size, pomo_size, embedding_dim = encoded_last_node.shape
        head_num = self.model_params['head_num']
        
        context_expanded = multi_level_context.unsqueeze(1).expand(-1, pomo_size, -1)
        input_cat = torch.cat((encoded_last_node, attr, context_expanded), dim=2)

        if self.use_retention_decoder:
            route_token = F.relu(self.retention_in(input_cat))

            # HierarchicalRouteMemory returns (out, (S_local, S_global))
            route_token, self.route_memory_state = self.route_retention(
                route_token,
                state=self.route_memory_state,
                reset_mask=reset_mask,
                depot_emb=depot_emb,
            )
            q = reshape_by_heads(self.Wq_retained(route_token), head_num=head_num)
        else:
            q = reshape_by_heads(self.Wq_last(input_cat), head_num=head_num)

        # Apply DTM delta_q if provided
        if dtm_delta_q is not None:
            # dtm_delta_q: (B, P, H*Dq) → reshape to (B, H, P, Dq) and add to q
            Dq = self.model_params['qkv_dim']
            delta = dtm_delta_q.reshape(batch_size, pomo_size, head_num, Dq
                                        ).permute(0, 2, 1, 3)  # (B, H, P, Dq)
            q = q + delta

        out_concat = multi_head_attention(q, self.k, self.v, rank3_ninf_mask=ninf_mask)
        mh_atten_out = self.multi_head_combine(out_concat)
        score = torch.matmul(mh_atten_out, self.single_head_key)
        
        sqrt_embedding_dim = self.model_params['sqrt_embedding_dim']
        logit_clipping = self.model_params['logit_clipping']
        
        score_scaled = score / sqrt_embedding_dim
        score_clipped = logit_clipping * torch.tanh(score_scaled)
        score_masked = score_clipped + ninf_mask
        probs = F.softmax(score_masked, dim=2)
        return probs


# ==============================================================================
# UNMODIFIED HELPER CLASSES AND FUNCTIONS
# ==============================================================================

def _get_encoding(encoded_nodes, node_index_to_pick):
    # ... (unchanged)
    batch_size = node_index_to_pick.size(0)
    pomo_size = node_index_to_pick.size(1)
    embedding_dim = encoded_nodes.size(2)
    gathering_index = node_index_to_pick[:, :, None].expand(batch_size, pomo_size, embedding_dim)
    return encoded_nodes.gather(dim=1, index=gathering_index)

class EncoderLayer(nn.Module):
    # ... (unchanged)
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.addAndNormalization1 = Add_And_Normalization_Module(**model_params)
        self.feedForward = FeedForward(**model_params)
        self.addAndNormalization2 = Add_And_Normalization_Module(**model_params)

    def forward(self, input1):
        head_num = self.model_params['head_num']
        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)
        
        out_concat = multi_head_attention(q, k, v)
        multi_head_out = self.multi_head_combine(out_concat)
        out1 = self.addAndNormalization1(input1, multi_head_out)
        out2 = self.feedForward(out1)
        out3 = self.addAndNormalization2(out1, out2)
        return out3


def reshape_by_heads(qkv, head_num):
    # ... (unchanged)
    batch_s, n, _ = qkv.size()
    q_reshaped = qkv.reshape(batch_s, n, head_num, -1)
    return q_reshaped.transpose(1, 2)


def multi_head_attention(q, k, v, rank3_ninf_mask=None):
    # ... (unchanged)
    batch_s, head_num, n, key_dim = q.size()
    input_s = k.size(2)
    score = torch.matmul(q, k.transpose(2, 3)) / (key_dim ** 0.5)
    if rank3_ninf_mask is not None:
        score = score + rank3_ninf_mask[:, None, :, :].expand(batch_s, head_num, n, input_s)
    weights = nn.Softmax(dim=3)(score)
    out = torch.matmul(weights, v)
    return out.transpose(1, 2).reshape(batch_s, n, -1)


class Add_And_Normalization_Module(nn.Module):
    # ... (unchanged)
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        self.add = True
        if model_params["norm"] == "batch":
            self.norm = nn.BatchNorm1d(embedding_dim, affine=True)
        else: # LayerNorm
            self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, input1, input2):
        added = input1 + input2
        if isinstance(self.norm, nn.BatchNorm1d):
            return self.norm(added.reshape(-1, added.size(-1))).reshape(added.size())
        else:
            return self.norm(added)


class FeedForward(nn.Module):
    # ... (unchanged)
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        ff_hidden_dim = model_params['ff_hidden_dim']
        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)
        self.relu = nn.ReLU()

    def forward(self, input1):
        return self.W2(self.relu(self.W1(input1)))