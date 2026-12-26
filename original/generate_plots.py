import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import os
from mpl_toolkits.mplot3d import Axes3D

from liquid_state_transformer import ContinuousFormalDTransformer, evaluate_liquid_criticality

def generate_data_and_plots():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim, seq, bs = 64, 30, 4
    # Deeper model to capture high-resolution Lorenz dynamics while satisfying 24 criticality constraints
    model = ContinuousFormalDTransformer(input_dim=dim, max_seq_len=2048, d_model=128, n_heads=4, d_mlp=128*4, n_layers=6).to(device)
    
    # Lorenz96: highly non-linear chaotic dynamic system
    def lorenz(x, t):
        d = np.zeros(64)
        for i in range(64): d[i] = (x[(i+1)%64] - x[i-2]) * x[i-1] - x[i] + 8.0
        return d
    
    # Ultra-high-resolution (high density) point extraction: dt = 0.005
    dt = 0.005
    raw = odeint(lorenz, 8.0*np.ones(64)+0.01*np.random.randn(64), np.arange(0, (seq*bs+1)*dt, dt))
    raw = torch.tensor(raw, dtype=torch.float32).to(device)
    inputs, targets = raw[:seq*bs].view(bs, seq, dim), raw[1:seq*bs+1].view(bs, seq, dim)
    
    metrics_history = []
    
    targets_crit = torch.tensor([
        0.0, 0.0, 1.0, 1.0, 2.0, 1.0, 128.0,
        1.0, 0.0, 4.0, 1.0, 0.0, 0.0, 0.0, 128.0, 1.0, 1.5
    ], device=device)
    
    burn_in_path = 'critical_burn_in.pt'
    if os.path.exists(burn_in_path):
        print(f"Loading burned-in critical weights from {burn_in_path}...")
        model.load_state_dict(torch.load(burn_in_path, weights_only=True))
    else:
        print("Starting Pre-Training Burn-In Phase to reach criticality targets...")
        burn_in_opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for b_step in range(1000):
            burn_in_opt.zero_grad()
            # Task-agnostic generic input manifold (standard Gaussian noise)
            dummy_inputs = torch.randn(1, seq, dim, device=device)
            ms = evaluate_liquid_criticality(model, dummy_inputs)
            loss_crit_only = torch.sum((ms - targets_crit)**2)
            loss_crit_only.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            burn_in_opt.step()
            
            if b_step % 100 == 0 or b_step == 999:
                print(f"Burn-In Step {b_step:4d} | Crit Loss: {loss_crit_only.item():.4f} | M5: {ms[4].item():.2f} | M15: {ms[14].item():.2f}")
                
        torch.save(model.state_dict(), burn_in_path)
        print(f"Saved burned-in weights to {burn_in_path}")
    
    print("Training model to successfully capture dynamic system...")
    
    with torch.no_grad():
        ms_init = evaluate_liquid_criticality(model, inputs[0:1])
        initial_losses = (ms_init - targets_crit)**2
        
    log_weights_crit = torch.nn.Parameter(torch.log(initial_losses + 1e-4))
    
    optimizer = optim.AdamW([
        {'params': model.parameters(), 'lr': 1e-3, 'weight_decay': 1e-4},
        {'params': [log_weights_crit], 'lr': 5e-3}
    ])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-5)
    
    for i in range(100):
        optimizer.zero_grad()
        preds = model(inputs)
        loss_task = F.mse_loss(preds, targets)
        
        ms = evaluate_liquid_criticality(model, inputs[0:1])
        losses_crit = (ms - targets_crit)**2
        
        # Bounded homoscedastic weighting to dynamically balance without collapsing
        bounded_log_weights = torch.clamp(log_weights_crit, min=-4.0, max=6.0)
        
        loss_crit_total = (losses_crit * torch.exp(-bounded_log_weights) + bounded_log_weights).sum() * 0.05
        
        loss = loss_task + loss_crit_total
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        metrics_history.append(ms.detach().cpu().numpy())
        if i % 10 == 0 or i == 99:
            print(f"Step {i:4d} | Task: {loss_task.item():.4f} | M1: {ms[0].item():.2f} | M5 (AttnEnt): {ms[4].item():.2f} | M15 (LogConn): {ms[14].item():.2f}")
            
    metrics_history = np.array(metrics_history) # shape: (100, 17)
    targets_crit_np = targets_crit.cpu().numpy()
    
    # ---------------------------------------------------------
    # 1. LORENZ RECONSTRUCTION PLOT
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    os.makedirs('plots', exist_ok=True)
    
    model.eval()
    
    # Generate a longer sequence for evaluation to show more of the attractor
    eval_seq = 2000
    eval_raw = odeint(lorenz, 8.0*np.ones(64)+0.01*np.random.randn(64), np.arange(0, (eval_seq*bs+1)*dt, dt))
    eval_raw = torch.tensor(eval_raw, dtype=torch.float32).to(device)
    eval_inputs, eval_targets = eval_raw[:eval_seq*bs].view(bs, eval_seq, dim), eval_raw[1:eval_seq*bs+1].view(bs, eval_seq, dim)
    
    with torch.no_grad():
        final_preds = model(eval_inputs)
    
    true_seq = eval_targets[0].cpu().numpy()  # First batch sequence (2000 steps, 64 dims)
    pred_seq = final_preds[0].cpu().numpy()
    
    fig = plt.figure(figsize=(14, 6))
    
    ax1 = fig.add_subplot(121)
    time_steps = np.arange(eval_seq)
    for dim_idx in range(3):
        color = plt.cm.Set1(dim_idx / 3.0)
        ax1.plot(time_steps, true_seq[:, dim_idx], linestyle='-', color=color, alpha=0.8, label=f'True D{dim_idx+1}')
        ax1.plot(time_steps, pred_seq[:, dim_idx], linestyle='--', color=color, label=f'Pred D{dim_idx+1}')
    ax1.set_title("Lorenz96 Reconstruction (First 3 Dimensions)", color='white', pad=15)
    ax1.set_xlabel("Time Step", color='#aaaaaa')
    ax1.set_ylabel("State Value", color='#aaaaaa')
    ax1.legend(loc='best', frameon=False, labelcolor='white')
    ax1.grid(True, linestyle='--', alpha=0.2, color='#555555')
    
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot(true_seq[:, 0], true_seq[:, 1], true_seq[:, 2], color='#00ff00', label='True Trajectory', linewidth=2)
    ax2.plot(pred_seq[:, 0], pred_seq[:, 1], pred_seq[:, 2], color='#ff00ff', linestyle='--', label='Predicted Trajectory', linewidth=2)
    ax2.set_title("3D Phase Space (D1, D2, D3)", color='white', pad=15)
    ax2.legend(loc='best', frameon=False, labelcolor='white')
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    
    fig.patch.set_facecolor('#0d0d0d')
    for ax in [ax1, ax2]:
        ax.set_facecolor('#0d0d0d')
        ax.tick_params(colors='#aaaaaa')
        
    plt.tight_layout()
    plt.savefig('plots/lorenz_reconstruction.png', dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    print("Saved plots/lorenz_reconstruction.png")

    # ---------------------------------------------------------
    # 2. METRIC CONVERGENCE PLOTS
    # ---------------------------------------------------------
    metric_names = [
        "Oseledets Spectrum Sum", "Cauchy-Green Finite-Time Integral", "Weighted Birkhoff Average",
        "Trace of Fisher Metric", "Fisher-Shannon Attention Complexity", "Local Learning Coefficient Density",
        "Higham Stable Rank", "Stochastic Derrida-Operator Trace", "Oseledets Deviation",
        "Koopman-Fisher Information Velocity", "Manifold Ricci Complexity", "Log-Determinant Fisher Volume",
        "Spectral Anisotropy Index", "Riemannian Information Volume", "Roy-Vetterli Spectral Entropy",
        "Logarithmic Connectivity Potential", "Power-Law MLE Fitting"
    ]
    
    colors = plt.cm.cool(np.linspace(0.1, 0.9, 17))
    
    for i in range(17):
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(range(100), metrics_history[:, i], color=colors[i], linewidth=2.5, label='Empirical')
        ax.axhline(y=targets_crit_np[i], color='#00ff00', linestyle='--', linewidth=1.5, alpha=0.8, label='Target Value')
        ax.set_title(f"Empirical Trajectory: {metric_names[i]}", fontsize=14, color='white', pad=15)
        ax.set_xlabel("Training Step", fontsize=12, color='#aaaaaa')
        ax.set_ylabel("Metric Value", fontsize=12, color='#aaaaaa')
        ax.legend(loc='best', frameon=False, labelcolor='white')
        ax.grid(True, linestyle='--', alpha=0.2, color='#555555')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#555555')
        ax.spines['left'].set_color('#555555')
        ax.tick_params(colors='#aaaaaa')
        
        fig.patch.set_facecolor('#0d0d0d')
        ax.set_facecolor('#0d0d0d')
        
        plt.tight_layout()
        plt.savefig(f'plots/metric_{i+1}.png', dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        
    print("Successfully generated 17 high-contrast dark mode plots.")

if __name__ == "__main__":
    generate_data_and_plots()
