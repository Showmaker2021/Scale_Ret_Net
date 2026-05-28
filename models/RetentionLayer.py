import torch
import torch.nn as nn
import torch.nn.functional as F


class RouteRetentionMemory(nn.Module):
    """
    RetNet-style route memory for autoregressive VRP decoding.

    The memory is carried per POMO rollout and can be reset independently when a
    rollout returns to the depot. It is intentionally scoped to the decoder so
    Scale-Net's graph U-Net encoder remains unchanged.
    """

    def __init__(self, **model_params):
        super().__init__()
        self.embedding_dim = model_params['embedding_dim']
        self.head_num = model_params['head_num']
        self.qkv_dim = model_params['qkv_dim']
        self.layer_num = model_params.get('retention_layer_num', 1)
        self.decay = model_params.get('retention_decay', 0.9)
        ff_hidden_dim = model_params['ff_hidden_dim']

        self.Wq = nn.ModuleList()
        self.Wk = nn.ModuleList()
        self.Wv = nn.ModuleList()
        self.Wo = nn.ModuleList()
        self.norm1 = nn.ModuleList()
        self.norm2 = nn.ModuleList()
        self.ff1 = nn.ModuleList()
        self.ff2 = nn.ModuleList()

        for _ in range(self.layer_num):
            self.Wq.append(nn.Linear(self.embedding_dim, self.head_num * self.qkv_dim, bias=False))
            self.Wk.append(nn.Linear(self.embedding_dim, self.head_num * self.qkv_dim, bias=False))
            self.Wv.append(nn.Linear(self.embedding_dim, self.head_num * self.qkv_dim, bias=False))
            self.Wo.append(nn.Linear(self.head_num * self.qkv_dim, self.embedding_dim, bias=False))
            self.norm1.append(nn.LayerNorm(self.embedding_dim))
            self.norm2.append(nn.LayerNorm(self.embedding_dim))
            self.ff1.append(nn.Linear(self.embedding_dim, ff_hidden_dim))
            self.ff2.append(nn.Linear(ff_hidden_dim, self.embedding_dim))

    def init_state(self, batch_size, pomo_size, device, dtype=None):
        return torch.zeros(
            batch_size,
            pomo_size,
            self.layer_num,
            self.head_num,
            self.qkv_dim,
            self.qkv_dim,
            device=device,
            dtype=dtype,
        )

    def forward(self, x, state=None, reset_mask=None):
        """
        Args:
            x: (batch, pomo, embedding_dim)
            state: (batch, pomo, layer, head, qkv_dim, qkv_dim)
            reset_mask: optional bool tensor (batch, pomo), True resets memory
                before consuming the current decoder token.
        """
        batch_size, pomo_size, _ = x.shape
        if state is None:
            state = self.init_state(batch_size, pomo_size, x.device, x.dtype)

        if reset_mask is not None:
            keep = (~reset_mask.bool()).to(x.dtype).view(batch_size, pomo_size, 1, 1, 1, 1)
            state = state * keep

        flat_size = batch_size * pomo_size
        x_flat = x.reshape(flat_size, self.embedding_dim)
        state_flat = state.reshape(
            flat_size,
            self.layer_num,
            self.head_num,
            self.qkv_dim,
            self.qkv_dim,
        )

        new_states = []
        for layer in range(self.layer_num):
            residual = x_flat
            token = self.norm1[layer](x_flat)
            q = self.Wq[layer](token).reshape(flat_size, self.head_num, self.qkv_dim)
            k = self.Wk[layer](token).reshape(flat_size, self.head_num, self.qkv_dim)
            v = self.Wv[layer](token).reshape(flat_size, self.head_num, self.qkv_dim)

            layer_state = state_flat[:, layer]
            layer_state = self.decay * layer_state + torch.einsum('bhd,bhe->bhde', k, v)
            retained = torch.einsum('bhd,bhde->bhe', q, layer_state)
            retained = retained.reshape(flat_size, self.head_num * self.qkv_dim)
            retained = self.Wo[layer](retained)

            x_flat = self.norm1[layer](residual + retained)
            ffn = self.ff2[layer](F.relu(self.ff1[layer](self.norm2[layer](x_flat))))
            x_flat = x_flat + ffn
            new_states.append(layer_state)

        new_state = torch.stack(new_states, dim=1).reshape_as(state)
        return x_flat.reshape(batch_size, pomo_size, self.embedding_dim), new_state
