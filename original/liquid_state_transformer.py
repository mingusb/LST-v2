import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import numpy as np
from scipy.integrate import odeint
from typing import Dict, Optional
import os
import matplotlib.pyplot as plt

from auditable_transformer import FormalDTransformerLayer

class ContinuousFormalDTransformer(nn.Module):
    def __init__(self, input_dim=64, max_seq_len=256, d_model=64, n_heads=4, d_mlp=128, n_layers=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([
            FormalDTransformerLayer(d_model, n_heads, d_mlp)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, input_dim)

    def forward(self, x):
        B, T, D_in = x.size()
        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.input_proj(x) + self.pos_emb(positions)
        for layer in self.layers:
            h = layer(h)
        h = self.ln_f(h)
        return self.unembed(h)

class LiquidStateMetrics:
    def __init__(self, D: int, eps: float = 1e-6):
        self.D = D
        self.eps = eps

    def compute(self, 
                h_t: torch.Tensor, 
                h_prev: torch.Tensor, 
                h_prev2: Optional[torch.Tensor], 
                J: torch.Tensor, 
                a_i: torch.Tensor,
                running_log_sigma1_sum: torch.Tensor,
                layer_idx: int) -> torch.Tensor:
        D, eps = self.D, self.eps
        
        # Add slight noise to Jacobian for universally stable SVD and Eigvals
        J_noisy = J + torch.randn_like(J) * 1e-4
        
        # Exact SVD (perfect for D=64, prevents scaling bugs)
        U, S, Vh = torch.linalg.svd(J_noisy, full_matrices=False)
        sigma = S + eps
        log_sigma = torch.log(sigma)
        sigma_sq = sigma ** 2
        
        sigma_1 = sigma[0]
        sigma_2 = sigma[1] if D > 1 else sigma_1
        
        # Stable Exact Eigvals
        eigvals = torch.linalg.eigvals(J_noisy)
        rho_sylvester = torch.max(torch.abs(eigvals))
        
        trace_J_sq = torch.sum(sigma_sq)
        trace_J_quad = torch.sum(sigma ** 4)
        
        mu_t = torch.mean(h_t)
        v_t = torch.var(h_t, unbiased=False) + eps
        mu_prev = torch.mean(h_prev)
        v_prev = torch.var(h_prev, unbiased=False) + eps
        
        d_cp = (1.0 / D) * torch.sum((h_t - h_prev)**2)
        d_pp = (1.0 / D) * torch.sum((h_prev - h_prev2)**2) if h_prev2 is not None else torch.tensor(0.0, device=h_t.device)

        metrics = torch.zeros(17, device=h_t.device)
        
        metrics[0] = torch.sum(log_sigma)
        metrics[1] = log_sigma[0]
        metrics[2] = torch.exp((running_log_sigma1_sum + log_sigma[0]) / layer_idx)
        metrics[3] = (1.0 / D) * trace_J_sq
        
        attn_entropy = -torch.sum((a_i + eps) * torch.log(a_i + eps))
        geom_mean_sigma = torch.exp((1.0 / D) * torch.sum(log_sigma))
        metrics[4] = attn_entropy * geom_mean_sigma # M10
        
        metrics[5] = (1.0 / D) * torch.sum(1.0 / sigma_sq) # M11
        metrics[6] = trace_J_sq / (sigma_1**2 + eps) # M12
        metrics[7] = metrics[3] # M13
        metrics[8] = (1.0 / D) * torch.sum((log_sigma - log_sigma[0])**2) # M14
        
        kf_term1 = (mu_t - mu_prev)**2 / (v_t + eps)
        kf_term2 = (v_t - v_prev)**2 / (2.0 * v_t**2 + eps)
        metrics[9] = 1.0 / torch.sqrt(kf_term1 + kf_term2 + eps) # M16
        
        v_t_clamped = torch.clamp(v_t, min=eps)
        S_hat = 0.5 * torch.log(2.0 * math.pi * math.e * v_t_clamped) / math.log(D)
        metrics[10] = 4.0 * S_hat * (1.0 - S_hat) * torch.exp((-1.0 / D) * torch.sum(log_sigma)) # M17
        
        metrics[11] = 2.0 * torch.sum(log_sigma) # M18
        metrics[12] = (sigma_1 - sigma_2) / (sigma_1 + eps) # M19
        metrics[13] = metrics[0] # M20
        
        sigma_bar = sigma / (torch.sum(sigma) + eps)
        metrics[14] = torch.exp(-torch.sum(sigma_bar * torch.log(sigma_bar + eps))) # M21
        
        metrics[15] = torch.sum(torch.log(h_t**2 + eps)) / (v_t + eps) # M22
        
        h_abs = torch.abs(h_t)
        x_min = torch.min(h_abs) + eps
        metrics[16] = 1.0 + D / (torch.sum(torch.log((h_abs / x_min) + eps)) + eps) # M23
        
        return metrics

def extract_causal_attention_distribution(layer: torch.nn.Module, X_prev: torch.Tensor, p: int) -> torch.Tensor:
    X_norm = layer.ln1(X_prev)
    B, T, D = X_norm.shape
    H, d_h = layer.attn.n_heads, layer.attn.d_head
    
    Q = layer.attn.W_Q(X_norm).view(B, T, H, d_h).transpose(1, 2)
    K = layer.attn.W_K(X_norm).view(B, T, H, d_h).transpose(1, 2)
    
    Q_target = Q[:, :, p:p+1, :]
    scores = (Q_target @ K.transpose(-2, -1)) / math.sqrt(d_h)
    
    mask = torch.arange(T, device=X_prev.device) > p
    scores.masked_fill_(mask.unsqueeze(0).unsqueeze(0).unsqueeze(0), float('-inf'))
    
    A_target = torch.softmax(scores, dim=-1).squeeze(2)
    a_i = A_target.mean(dim=1).squeeze(0)
    
    return a_i[:p+1]

def evaluate_liquid_criticality(model: ContinuousFormalDTransformer, tokens: torch.Tensor, p: int = -1):
    device = tokens.device
    B, T, D_in = tokens.size()
    if p < 0: p = T + p
        
    D = model.layers[0].ln1.weight.shape[0]
    metrics_calc = LiquidStateMetrics(D=D)
    
    positions = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    X_curr = model.input_proj(tokens) + model.pos_emb(positions)
    
    layer_metrics_list = []
    state_history = [X_curr[0, p].clone()]
    running_log_sigma1_sum = torch.tensor(0.0, device=device)
    
    for l, layer in enumerate(model.layers):
        X_prev = X_curr
        
        def step_dynamics(x_p_in: torch.Tensor) -> torch.Tensor:
            X_in = X_prev.clone()
            X_in[0, p] = x_p_in
            X_out = layer(X_in)
            return X_out[0, p]
            
        x_p_tensor = X_prev[0, p].clone()
        J = torch.autograd.functional.jacobian(step_dynamics, x_p_tensor, create_graph=True)
        
        a_i = extract_causal_attention_distribution(layer, X_prev, p)
        X_curr = layer(X_prev)
            
        h_t = X_curr[0, p]
        h_prev = state_history[-1]
        h_prev2 = state_history[-2] if l >= 1 else None
        
        metrics_tensor = metrics_calc.compute(h_t, h_prev, h_prev2, J, a_i, running_log_sigma1_sum, l + 1)
        running_log_sigma1_sum = running_log_sigma1_sum + metrics_tensor[1]
        
        layer_metrics_list.append(metrics_tensor)
        state_history.append(h_t)
        
    metrics_all_layers = torch.stack(layer_metrics_list)
    return metrics_all_layers.mean(dim=0)

def train_liquid_state_transformer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim, seq, bs = 64, 30, 4
    model = ContinuousFormalDTransformer(input_dim=dim, max_seq_len=256, d_model=dim, n_heads=4, d_mlp=dim*2, n_layers=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    def lorenz(x, t):
        d = np.zeros(64)
        for i in range(64): d[i] = (x[(i+1)%64] - x[i-2]) * x[i-1] - x[i] + 8.0
        return d
    
    raw = odeint(lorenz, 8.0*np.ones(64)+0.01*np.random.randn(64), np.arange(0, (seq*bs+1)*0.02, 0.02))
    raw = torch.tensor(raw, dtype=torch.float32).to(device)
    inputs, targets = raw[:seq*bs].view(bs, seq, dim), raw[1:seq*bs+1].view(bs, seq, dim)
    
    print("Training Liquid State Transformer on Lorenz96...")
    
    targets_crit = torch.tensor([
        0.0, 0.0, 1.0, 1.0, 2.0, 1.0, 64.0,
        1.0, 0.0, 4.0, 1.0, 0.0, 0.0, 0.0, 64.0, 1.0, 1.5
    ], device=device)
    
    with torch.no_grad():
        preds = model(inputs)
        ms_init = evaluate_liquid_criticality(model, inputs[0:1])
        initial_losses = (ms_init - targets_crit)**2
        
    log_weights_crit = torch.nn.Parameter(torch.log(initial_losses + 1e-4))
    optimizer = optim.Adam(list(model.parameters()) + [log_weights_crit], lr=1e-3)
    
    for i in range(5):
        optimizer.zero_grad()
        preds = model(inputs)
        loss_task = F.mse_loss(preds, targets)
        
        ms = evaluate_liquid_criticality(model, inputs[0:1])
        losses_crit = (ms - targets_crit)**2
        
        loss_crit_total = (losses_crit * torch.exp(-log_weights_crit) + log_weights_crit).sum()
        
        loss = loss_task + loss_crit_total
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        print(f"Step {i:3d} | Task Loss: {loss_task.item():.4f} | Crit Loss: {loss_crit_total.item():.4f} | M1: {ms[0].item():.4f}")

if __name__ == "__main__":
    train_liquid_state_transformer()

