import os
import time
import math
import random
import warnings
warnings.filterwarnings('ignore')

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
from gymnasium import spaces
from stable_baselines3 import SAC, PPO, DDPG
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from scipy import stats

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 16

# ==================== Hyperparameters ====================
MAX_EPISODES = 100
MAX_STEPS = 10
BATCH_SIZE = 64
HIDDEN_DIM = 128
REPLAY_BUFFER_SIZE = int(1e6)
SOFT_TAU = 1e-3
SOFT_Q_LR = 3e-4
POLICY_LR = 3e-4
ALPHA_LR = 3e-4
GAMMA = 0.99

SAFETY_LAMBDA = 1.0
SAFETY_BONUS = 1.0
PINN_PRETRAIN_EPOCHS = 100
PINN_PRETRAIN_SAMPLES = 5000
ACTION_RANGE = 0.5
physics_weight = 0.1

DDPG_NOISE_SIGMA = 0.2
DDPG_NOISE_THETA = 0.15
TIME_STEP = 1

GEN_INERTIA = torch.tensor([15.0, 15.0, 15.0, 15.0, 15.0])
GEN_DAMPING = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5])

GPU = True
DEVICE_IDX = 0
if GPU and torch.cuda.is_available():
    DEVICE = torch.device(f"cuda:{DEVICE_IDX}")
else:
    DEVICE = torch.device("cpu")

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
SCRIPT_DIR = os.getcwd()
SAVE_DIR = os.path.join(SCRIPT_DIR, "train")
os.makedirs(SAVE_DIR, exist_ok=True)

TEST_BASE_DIR = os.path.join(SCRIPT_DIR, "test") 
os.makedirs(TEST_BASE_DIR, exist_ok=True)
PINN_MODEL_PATH = os.path.join(SAVE_DIR, "pretrained_pinn_model.pth")

from env_andes import AndesEnv
gym.register(id="AndesEnv-v0", entry_point="env_andes:AndesEnv")

# ==================== Enhanced Data Logger ====================
class EnhancedDataLogger:
    def __init__(self, algorithm_name, save_dir):
        self.algorithm_name = algorithm_name
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.episode_data = []
        self.step_data = []
        self.loss_data = []
        self.pinn_safety_data = []
        self.episode_count = 0

    def start_episode(self):
        self.episode_start_time = time.time()
        self.current_episode_steps = []
        self.current_episode_pinn_safety = []

    def record_step(self, state, action, reward, info,
                    safety_margin=0.0, safety_violation=0,
                    pinn_safety_margin=0.0, pinn_safety_violation=0,
                    pinn_physics_loss=0.0, swing_residual=0.0):
        step_info = {
            'episode': self.episode_count,
            'step': len(self.current_episode_steps),
            'reward': float(reward),
            'safety_margin': float(safety_margin),
            'safety_violation': int(safety_violation),
            'pinn_safety_margin': float(pinn_safety_margin),
            'pinn_safety_violation': int(pinn_safety_violation),
            'pinn_physics_loss': float(pinn_physics_loss),
            'swing_residual': float(swing_residual),
            'action_norm': float(np.linalg.norm(action)),
            'state_norm': float(np.linalg.norm(state))
        }
        if isinstance(action, np.ndarray):
            for i, a in enumerate(action):
                step_info[f'action_{i}'] = float(a)
        self.current_episode_steps.append(step_info)
        self.current_episode_pinn_safety.append({
            'episode': self.episode_count,
            'step': len(self.current_episode_steps),
            'pinn_safety_margin': float(pinn_safety_margin),
            'pinn_safety_violation': int(pinn_safety_violation),
            'pinn_physics_loss': float(pinn_physics_loss),
            'swing_residual': float(swing_residual)
        })

    def record_loss(self, loss_info):
        loss_info['episode'] = self.episode_count
        self.loss_data.append(loss_info)

    def end_episode(self, episode_num, total_reward, duration, success=1):
        self.episode_count = episode_num + 1
        episode_info = {
            'episode': episode_num,
            'total_reward': float(total_reward),
            'duration': float(duration),
            'steps': len(self.current_episode_steps),
            'success': int(success),
            'avg_safety_margin': float(np.mean([s['safety_margin'] for s in self.current_episode_steps]) if self.current_episode_steps else 0),
            'avg_pinn_safety_margin': float(np.mean([s['pinn_safety_margin'] for s in self.current_episode_steps]) if self.current_episode_steps else 0)
        }
        self.episode_data.append(episode_info)
        self.step_data.extend(self.current_episode_steps)
        self.pinn_safety_data.extend(self.current_episode_pinn_safety)
        if (episode_num + 1) % 10 == 0:
            self.save_all_data()

    def save_all_data(self):
        if self.episode_data:
            pd.DataFrame(self.episode_data).to_csv(os.path.join(self.save_dir, 'summary.csv'), index=False)
        if self.step_data:
            pd.DataFrame(self.step_data).to_csv(os.path.join(self.save_dir, 'steps.csv'), index=False)
        if self.loss_data:
            pd.DataFrame(self.loss_data).to_csv(os.path.join(self.save_dir, 'losses.csv'), index=False)
        if self.pinn_safety_data:
            pd.DataFrame(self.pinn_safety_data).to_csv(os.path.join(self.save_dir, 'pinn_safety_margins.csv'), index=False)

# ==================== Swing Equation PINN ====================
class SwingEquationPINN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, safety_threshold=0.1):
        super(SwingEquationPINN, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.register_buffer('M', torch.tensor([15.0, 15.0, 15.0, 15.0, 15.0]).float())
        self.register_buffer('D', torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5]).float())
        self.register_buffer('Pref_vsg', torch.tensor([0.3]).float())
        self.safety_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh()
        )
        self._initialize_weights()
        self.safety_threshold = safety_threshold

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def extract_swing_variables(self, state):
        # Extract 5-machine swing variables from 30-dim state
        if state.dim() == 1:
            state = state.unsqueeze(0)
        freq = state[:, 0:5]
        Pm_sg = state[:, 6:10]
        delta_coi = state[:, 10:11]
        delta_sg_abs = state[:, 11:15]
        delta_vsg_abs = state[:, 15:16]
        delta_rel = torch.cat([delta_sg_abs - delta_coi, delta_vsg_abs - delta_coi], dim=-1)
        power_elec = state[:, 17:22]
        voltage = state[:, 23:29]
        E_imb = state[:, 29:30]
        return {'freq': freq, 'Pm_sg': Pm_sg, 'delta_coi': delta_coi,
                'delta_rel': delta_rel, 'power_elec': power_elec,
                'voltage': voltage, 'E_imb': E_imb}

    def compute_physics_target(self, state, action, dt=1.0):
        cur = self.extract_swing_variables(state)
        batch_size = state.shape[0]
        device = state.device
        omega_cur = cur['freq']
        Pm = torch.zeros(batch_size, 5, device=device)
        Pm[:, :4] = cur['Pm_sg']
        Pm[:, 4] = self.Pref_vsg[0].expand(batch_size)
        Pe = cur['power_elec']
        damping = self.D.unsqueeze(0) * (omega_cur - 1.0)
        domega_dt = (Pm - Pe - damping) / self.M.unsqueeze(0)
        omega_next_target = omega_cur + domega_dt * dt
        return omega_next_target

    def forward(self, state, action, next_state=None, dt=1.0):
        if state.dim() == 3:
            state = state[:, -1, :]
        if action.dim() == 3:
            action = action[:, -1, :]
        if next_state is not None and next_state.dim() == 3:
            next_state = next_state[:, -1, :]
        x = torch.cat([state, action], dim=-1)
        safety_margin = self.safety_net(x)
        physics_loss = torch.tensor(0.0, device=state.device)
        swing_residual_norm = torch.tensor(0.0, device=state.device)
        if next_state is not None:
            omega_target = self.compute_physics_target(state, action, dt)
            next_freq = self.extract_swing_variables(next_state)['freq']
            physics_loss = torch.mean((omega_target - next_freq) ** 2)
            swing_residual_norm = physics_loss.detach()
        return safety_margin, physics_loss, swing_residual_norm

    def compute_gradient_penalty(self, state, action):
        state = state.detach().requires_grad_(False)
        action = action.detach().requires_grad_(True)
        x = torch.cat([state, action], dim=-1)
        safety = self.safety_net(x)
        grad = torch.autograd.grad(outputs=safety, inputs=action,
                                   grad_outputs=torch.ones_like(safety),
                                   create_graph=True, retain_graph=True, only_inputs=True)[0]
        grad_norm = torch.norm(grad, p=2, dim=-1)
        return torch.mean(grad_norm ** 2)

    def check_safety(self, state, action):
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state_tensor = torch.FloatTensor(state).to(DEVICE)
            else:
                state_tensor = state.clone().detach() if torch.is_tensor(state) else torch.FloatTensor(state).to(DEVICE)
            if isinstance(action, np.ndarray):
                action_tensor = torch.FloatTensor(action).to(DEVICE)
            else:
                action_tensor = action.clone().detach() if torch.is_tensor(action) else torch.FloatTensor(action).to(DEVICE)
            if state_tensor.dim() == 1:
                state_tensor = state_tensor.unsqueeze(0)
            if action_tensor.dim() == 1:
                action_tensor = action_tensor.unsqueeze(0)
            x = torch.cat([state_tensor, action_tensor], dim=-1)
            safety_margin = self.safety_net(x).cpu().numpy().flatten()
            if len(safety_margin) == 1:
                return bool(safety_margin[0] >= self.safety_threshold), float(safety_margin[0])
            else:
                return safety_margin >= self.safety_threshold, safety_margin

    def evaluate_safety(self, state, action):
        if isinstance(state, np.ndarray):
            state_tensor = torch.FloatTensor(state).to(DEVICE)
        else:
            state_tensor = state.clone().detach() if torch.is_tensor(state) else torch.FloatTensor(state).to(DEVICE)
        if isinstance(action, np.ndarray):
            action_tensor = torch.FloatTensor(action).to(DEVICE)
        else:
            action_tensor = action.clone().detach() if torch.is_tensor(action) else torch.FloatTensor(action).to(DEVICE)
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)
        if action_tensor.dim() == 1:
            action_tensor = action_tensor.unsqueeze(0)
        with torch.no_grad():
            x = torch.cat([state_tensor, action_tensor], dim=-1)
            safety_margin = self.safety_net(x).cpu().numpy().flatten()
        return safety_margin

# ==================== Pretrain PINN ====================
def pretrain_swing_equation_pinn(state_dim, action_dim):
    print("\nPre-training Swing Equation PINN...")
    pinn_net = SwingEquationPINN(state_dim, action_dim).to(DEVICE)
    num_samples = PINN_PRETRAIN_SAMPLES
    states, actions, next_states, safety_labels = [], [], [], []
    dt = TIME_STEP
    future_steps = 3
    D = GEN_DAMPING.cpu().numpy()[:5]
    M = GEN_INERTIA.cpu().numpy()[:5]
    freq_max, angle_max, volt_max, E_max = 0.1, 2, 0.2, 2.0
    unsafe_ratio, boundary_ratio = 0.15, 0.25

    for _ in range(num_samples):
        r = np.random.rand()
        state = np.random.randn(state_dim) * 0.2
        if r < unsafe_ratio:
            state[0:5] = 1.0 + np.random.uniform(-0.25, 0.25, 5)
            delta_rel_sg = np.random.uniform(-1.8, 1.8, 4)
            delta_rel_vsg = np.random.uniform(-1.8, 1.8)
            state[23:29] = np.random.uniform(0.75, 1.25, 6)
            E_imb = np.random.uniform(-4.0, 4.0)
            label = np.random.uniform(-1.0, -0.3)
        elif r < unsafe_ratio + boundary_ratio:
            state[0:5] = 1.0 + np.random.uniform(-0.08, 0.08, 5)
            delta_rel_sg = np.random.uniform(-1.0, 1.0, 4)
            delta_rel_vsg = np.random.uniform(-1.0, 1.0)
            state[23:29] = np.random.uniform(0.9, 1.1, 6)
            E_imb = np.random.uniform(-1.5, 1.5)
            label = np.random.uniform(-0.2, 0.2)
        else:
            state[0:5] = 1.0 + np.random.uniform(-0.03, 0.03, 5)
            delta_rel_sg = np.random.uniform(-0.5, 0.5, 4)
            delta_rel_vsg = np.random.uniform(-0.5, 0.5)
            state[23:29] = np.random.uniform(0.95, 1.05, 6)
            E_imb = np.random.uniform(-0.8, 0.8)
            label = np.random.uniform(0.3, 1.0)
        base_pm_sg = [0.81442, 0.4, 0.3, 0.35]
        for i in range(4):
            state[6+i] = base_pm_sg[i] * (1 + np.random.uniform(-0.2, 0.2))
        state[10] = np.random.uniform(-1.0, 1.0)
        state[11:15] = state[10] + delta_rel_sg
        state[15] = state[10] + delta_rel_vsg
        state[16] = state[10] + np.random.uniform(-0.6, 0.6)
        base_pe = [0.81442, 0.4, 0.3, 0.35, 0.3, 0.2]
        state[17:23] = base_pe + np.random.randn(6) * 0.1
        state[29] = E_imb
        action = np.random.uniform(-0.5, 0.5, action_dim)
        sim_state, sim_action = state.copy(), action.copy()
        for step in range(future_steps):
            omega = sim_state[0:5]
            Pm_sg = sim_state[6:10]
            Pe = sim_state[17:22]
            delta_abs = np.concatenate([sim_state[11:15], sim_state[15:16]])
            delta_coi = sim_state[10]
            delta_rel = delta_abs - delta_coi
            V_load = sim_state[23:29]
            E_imb_curr = sim_state[29]
            freq_dev = np.max(np.abs(omega - 1.0))
            angle_dev = np.max(np.abs(delta_rel))
            volt_dev = np.max(np.abs(V_load - 1.0))
            energy_res = np.abs(E_imb_curr - np.sum(D * (omega - 1.0)) * dt * step)
            freq_m = (freq_max - freq_dev) / freq_max
            angle_m = (angle_max - angle_dev) / angle_max
            volt_m = (volt_max - volt_dev) / volt_max
            energy_m = (E_max - energy_res) / E_max
            step_safety = np.min([freq_m, angle_m, volt_m, energy_m])
            next_state = sim_state.copy()
            delta_P_total = 0.0
            for i in range(5):
                if i < 4:
                    Pm = sim_state[6+i]
                    Pe_i = sim_state[17+i]
                else:
                    Pm = 0.3
                    Pe_i = sim_state[21]
                domega_dt = (Pm - Pe_i - D[i]*(sim_state[i]-1.0)) / M[i]
                next_state[i] = sim_state[i] + domega_dt * dt + np.random.randn() * 0.005
                delta_P_total += (Pm - Pe_i)
            for i in range(4):
                next_state[11+i] = sim_state[11+i] + (sim_state[i]-1.0)*dt + np.random.randn() * 0.01
            next_state[15] = sim_state[15] + (sim_state[4]-1.0)*dt + np.random.randn() * 0.01
            next_state[16] = sim_state[16] + np.random.randn() * 0.01
            for i in range(5):
                if i < 4:
                    angle_change = next_state[11+i] - sim_state[11+i]
                    next_state[17+i] = sim_state[17+i] + 0.1 * angle_change + np.random.randn() * 0.025
                else:
                    angle_change = next_state[15] - sim_state[15]
                    next_state[21] = sim_state[21] + 0.1 * angle_change + np.random.randn() * 0.025
            next_state[22] = sim_state[22] + np.random.randn() * 0.025
            next_state[10] = sim_state[10]
            next_state[29] = sim_state[29] + delta_P_total * dt + np.random.randn() * 0.05
            sim_state = next_state
        overall_safety = np.min([step_safety])
        safety_label = np.clip(label if 'label' in locals() else overall_safety, -1.0, 1.0)
        states.append(state)
        actions.append(action)
        next_states.append(next_state)
        safety_labels.append(safety_label)

    states_tensor = torch.FloatTensor(np.array(states)).to(DEVICE)
    actions_tensor = torch.FloatTensor(np.array(actions)).to(DEVICE)
    next_states_tensor = torch.FloatTensor(np.array(next_states)).to(DEVICE)
    safety_labels_tensor = torch.FloatTensor(np.array(safety_labels)).unsqueeze(1).to(DEVICE)

    optimizer = optim.Adam(pinn_net.parameters(), lr=1e-3)
    physics_weight_pretrain = 0.2
    for epoch in range(PINN_PRETRAIN_EPOCHS):
        optimizer.zero_grad()
        x = torch.cat([states_tensor, actions_tensor], dim=-1)
        safety_margin = pinn_net.safety_net(x)
        loss_data = F.mse_loss(safety_margin, safety_labels_tensor)
        omega_target = pinn_net.compute_physics_target(states_tensor, actions_tensor, dt=TIME_STEP)
        next_freq = pinn_net.extract_swing_variables(next_states_tensor)['freq']
        loss_phy = F.mse_loss(omega_target, next_freq)
        boundary_mask = (torch.abs(safety_labels_tensor) < 0.1).squeeze()
        loss_cons = torch.mean(safety_margin[boundary_mask] ** 2) if boundary_mask.any() else torch.tensor(0.0, device=DEVICE)
        loss_grad_pen = pinn_net.compute_gradient_penalty(states_tensor, actions_tensor)
        total_loss = loss_data + 0.01 * loss_cons + physics_weight_pretrain * loss_phy + 0.001 * loss_grad_pen
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(pinn_net.parameters(), 1.0)
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{PINN_PRETRAIN_EPOCHS}, Total Loss: {total_loss.item():.4f}")

    torch.save(pinn_net.state_dict(), PINN_MODEL_PATH)
    safety_threshold = -0.1   # fixed threshold
    pinn_net.safety_threshold = safety_threshold
    with open(os.path.join(SAVE_DIR, 'safety_threshold.txt'), 'w') as f:
        f.write(str(safety_threshold))
    return pinn_net

def load_pretrained_swing_pinn(state_dim, action_dim):
    threshold_path = os.path.join(SAVE_DIR, 'safety_threshold.txt')
    if os.path.exists(threshold_path):
        with open(threshold_path, 'r') as f:
            safety_threshold = float(f.read().strip())
    else:
        safety_threshold = 0.1
    pinn_net = SwingEquationPINN(state_dim, action_dim, safety_threshold=safety_threshold).to(DEVICE)
    if os.path.exists(PINN_MODEL_PATH):
        state_dict = torch.load(PINN_MODEL_PATH, map_location=DEVICE)
        pinn_net.load_state_dict(state_dict)
        print("Loaded PINN weights successfully")
    return pinn_net

# ==================== Hierarchical LSTM + Multi-Head Attention ====================
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        Q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        K = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        V = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask==0, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1,2).contiguous().view(batch_size, -1, self.embed_dim)
        return self.out_proj(attn_output), attn_weights

class HierarchicalLSTMEncoder(nn.Module):
    def __init__(self, state_dim, hidden_dim, num_layers=2):
        super(HierarchicalLSTMEncoder, self).__init__()
        self.freq_dim = 6
        self.angle_dim = 7
        self.power_dim = 6
        self.voltage_dim = 6
        self.freq_encoder = nn.LSTM(self.freq_dim, hidden_dim//4, num_layers, batch_first=True)
        self.angle_encoder = nn.LSTM(self.angle_dim, hidden_dim//4, num_layers, batch_first=True)
        self.power_encoder = nn.LSTM(self.power_dim, hidden_dim//4, num_layers, batch_first=True)
        self.voltage_encoder = nn.LSTM(self.voltage_dim, hidden_dim//4, num_layers, batch_first=True)
        self.attention = MultiHeadAttention(hidden_dim, num_heads=4)
        self.output_layer = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, state, hidden_state=None):
        if state.dim() == 2:
            state = state.unsqueeze(1)
        freq_state = state[:, :, :self.freq_dim]
        angle_state = state[:, :, self.freq_dim:self.freq_dim+self.angle_dim]
        power_state = state[:, :, self.freq_dim+self.angle_dim:self.freq_dim+self.angle_dim+self.power_dim]
        voltage_state = state[:, :, -self.voltage_dim:]
        freq_encoded, _ = self.freq_encoder(freq_state)
        angle_encoded, _ = self.angle_encoder(angle_state)
        power_encoded, _ = self.power_encoder(power_state)
        voltage_encoded, _ = self.voltage_encoder(voltage_state)
        combined = torch.cat([freq_encoded, angle_encoded, power_encoded, voltage_encoded], dim=-1)
        attended, attn_weights = self.attention(combined, combined, combined)
        output = self.output_layer(attended[:, -1, :])
        output = self.layer_norm(output)
        return output, attn_weights

class HierarchicalAttentionSACPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, action_range):
        super(HierarchicalAttentionSACPolicy, self).__init__()
        self.encoder = HierarchicalLSTMEncoder(state_dim, hidden_dim)
        self.mean_layer = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim))
        self.log_std_layer = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim))
        self.action_range = action_range
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=0.01)
            nn.init.constant_(module.bias, 0.0)

    def forward(self, state, hidden_state=None):
        encoded_state, _ = self.encoder(state)
        mean = self.mean_layer(encoded_state)
        log_std = torch.clamp(self.log_std_layer(encoded_state), -20, 2)
        std = torch.exp(log_std)
        normal = Normal(mean, std)
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        action = action * self.action_range
        return action, log_prob, encoded_state, None

    def get_action(self, state, hidden_state=None, deterministic=False):
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(DEVICE)
        elif state.dim() == 1:
            state = state.unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                encoded_state, _ = self.encoder(state)
                mean = self.mean_layer(encoded_state)
                action = torch.tanh(mean) * self.action_range
                return action.squeeze().cpu().numpy(), None
            else:
                action, _, _, _ = self(state)
                return action.squeeze().cpu().numpy(), None

class HierarchicalAttentionQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(HierarchicalAttentionQNetwork, self).__init__()
        self.state_encoder = HierarchicalLSTMEncoder(state_dim, hidden_dim)
        self.q_network = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=0.01)
            nn.init.constant_(module.bias, 0.0)

    def forward(self, state, action, hidden_state=None):
        encoded_state, _ = self.state_encoder(state)
        if encoded_state.dim() == 3:
            encoded_state = encoded_state[:, -1, :]
        q_input = torch.cat([encoded_state, action], dim=-1)
        return self.q_network(q_input), None

# ==================== Hierarchical Attention SAC Trainer ====================
class HierarchicalAttentionSACTrainer:
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM, action_range=ACTION_RANGE, pinn_net=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.pinn_net = pinn_net if pinn_net is not None else SwingEquationPINN(state_dim, action_dim).to(DEVICE)
        self.policy_net = HierarchicalAttentionSACPolicy(state_dim, action_dim, hidden_dim, action_range).to(DEVICE)
        self.q_net1 = HierarchicalAttentionQNetwork(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.q_net2 = HierarchicalAttentionQNetwork(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.target_q_net1 = HierarchicalAttentionQNetwork(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.target_q_net2 = HierarchicalAttentionQNetwork(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.target_q_net1.load_state_dict(self.q_net1.state_dict())
        self.target_q_net2.load_state_dict(self.q_net2.state_dict())
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=POLICY_LR, eps=1e-5)
        self.q1_optimizer = optim.Adam(self.q_net1.parameters(), lr=SOFT_Q_LR, eps=1e-5)
        self.q2_optimizer = optim.Adam(self.q_net2.parameters(), lr=SOFT_Q_LR, eps=1e-5)
        self.pinn_optimizer = optim.Adam(self.pinn_net.parameters(), lr=1e-4, eps=1e-5)
        self.target_entropy = -action_dim
        self.log_alpha = torch.zeros(1, requires_grad=True, device=DEVICE)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=ALPHA_LR, eps=1e-5)
        self.q_criterion = nn.MSELoss()
        self.max_grad_norm = 1.0
        self.total_steps = 0

    def update(self, batch, update_policy=True):
        if batch is None or len(batch[0]) == 0:
            return None
        states, actions, rewards, next_states, dones, _ = batch
        self.policy_net.train()
        self.q_net1.train()
        self.q_net2.train()
        self.pinn_net.train()

        # Update PINN
        self.pinn_optimizer.zero_grad()
        safety_margins_pred, physics_loss, _ = self.pinn_net(states, actions, next_states, dt=TIME_STEP)
        safety_loss = torch.mean(torch.relu(self.pinn_net.safety_threshold - safety_margins_pred))
        pinn_loss = safety_loss + physics_weight * physics_loss
        pinn_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.pinn_net.parameters(), self.max_grad_norm)
        self.pinn_optimizer.step()

        if not update_policy:
            return {'pinn_loss': pinn_loss.item(), 'physics_loss': physics_loss.item()}

        # Update Q networks
        current_q1, _ = self.q_net1(states, actions)
        current_q2, _ = self.q_net2(states, actions)
        with torch.no_grad():
            next_actions, next_log_probs, _, _ = self.policy_net(next_states)
            target_q1, _ = self.target_q_net1(next_states, next_actions)
            target_q2, _ = self.target_q_net2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.log_alpha.exp() * next_log_probs
            target_q = rewards.unsqueeze(-1) + (1 - dones.unsqueeze(-1)) * GAMMA * target_q
        q1_loss = self.q_criterion(current_q1, target_q.detach())
        q2_loss = self.q_criterion(current_q2, target_q.detach())
        self.q1_optimizer.zero_grad(); q1_loss.backward(); self.q1_optimizer.step()
        self.q2_optimizer.zero_grad(); q2_loss.backward(); self.q2_optimizer.step()

        # Update policy
        new_actions, log_probs, _, _ = self.policy_net(states)
        new_q1, _ = self.q_net1(states, new_actions)
        new_q2, _ = self.q_net2(states, new_actions)
        new_q = torch.min(new_q1, new_q2)
        new_safety_margins, _, _ = self.pinn_net(states, new_actions)
        safety_penalty = torch.mean(torch.relu(-new_safety_margins - self.pinn_net.safety_threshold)) * SAFETY_LAMBDA
        policy_loss = (self.log_alpha.exp() * log_probs - new_q).mean() + safety_penalty
        self.policy_optimizer.zero_grad(); policy_loss.backward(); self.policy_optimizer.step()

        # Update temperature
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad(); alpha_loss.backward(); self.alpha_optimizer.step()

        # Soft update target networks
        with torch.no_grad():
            for tp, p in zip(self.target_q_net1.parameters(), self.q_net1.parameters()):
                tp.data.copy_(tp.data * (1.0 - SOFT_TAU) + p.data * SOFT_TAU)
            for tp, p in zip(self.target_q_net2.parameters(), self.q_net2.parameters()):
                tp.data.copy_(tp.data * (1.0 - SOFT_TAU) + p.data * SOFT_TAU)

        return {'policy_loss': policy_loss.item(), 'q1_loss': q1_loss.item(), 'q2_loss': q2_loss.item(),
                'pinn_loss': pinn_loss.item(), 'safety_margin': new_safety_margins.mean().item()}

    def save_model(self, path):
        torch.save({'policy_net': self.policy_net.state_dict(), 'q_net1': self.q_net1.state_dict(),
                    'q_net2': self.q_net2.state_dict(), 'pinn_net': self.pinn_net.state_dict()}, path)

# ==================== Replay Buffer ====================
class ReplayBuffer:
    def __init__(self, capacity, state_dim, action_dim):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.safety_margins = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done, safety_margin):
        idx = self.position
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done
        self.safety_margins[idx] = safety_margin
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size < batch_size:
            return None
        indices = np.random.randint(0, self.size, batch_size)
        return (torch.FloatTensor(self.states[indices]).to(DEVICE),
                torch.FloatTensor(self.actions[indices]).to(DEVICE),
                torch.FloatTensor(self.rewards[indices]).to(DEVICE),
                torch.FloatTensor(self.next_states[indices]).to(DEVICE),
                torch.FloatTensor(self.dones[indices]).to(DEVICE),
                torch.FloatTensor(self.safety_margins[indices]).to(DEVICE))

    def __len__(self):
        return self.size

# ==================== PI-HLSAC Training Function ====================
def train_hierarchical_sac_algorithm(seed=42, pinn_net=None):
    print(f"\nTraining Hierarchical Attention SAC with PINN (Seed: {seed})")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    env = gym.make('AndesEnv-v0')
    save_dir = os.path.join(SAVE_DIR, 'PI-HLSAC', f'seed_{seed}')
    os.makedirs(save_dir, exist_ok=True)
    data_logger = EnhancedDataLogger('PI-HLSAC', save_dir)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    if pinn_net is None:
        pinn_net = load_pretrained_swing_pinn(state_dim, action_dim)
    trainer = HierarchicalAttentionSACTrainer(state_dim, action_dim, pinn_net=pinn_net)
    replay_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, state_dim, action_dim)

    total_steps = 0
    pre_train_steps = 500
    success_count = 0

    for episode in range(MAX_EPISODES):
        data_logger.start_episode()
        state, info = env.reset()
        episode_reward = 0
        success = 1
        for step in range(MAX_STEPS):
            action, _ = trainer.policy_net.get_action(state, deterministic=False)
            next_state, base_reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            # Compute safety margin and adjusted reward
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
                action_t = torch.FloatTensor(action).unsqueeze(0).to(DEVICE)
                _, post_safety_margin = trainer.pinn_net.check_safety(state_t, action_t)
            safety_penalty = - SAFETY_LAMBDA * max(0, trainer.pinn_net.safety_threshold - post_safety_margin)
            safety_bonus = SAFETY_BONUS * max(0, post_safety_margin - trainer.pinn_net.safety_threshold)
            adjusted_reward = base_reward + safety_penalty + safety_bonus

            data_logger.record_step(state, action, adjusted_reward, info,
                                    pinn_safety_margin=post_safety_margin,
                                    pinn_safety_violation=0 if post_safety_margin >= trainer.pinn_net.safety_threshold else 1)
            replay_buffer.push(state, action, adjusted_reward, next_state, done, post_safety_margin)
            state = next_state
            total_steps += 1
            trainer.total_steps = total_steps

            update_policy = (total_steps > pre_train_steps)
            if len(replay_buffer) > BATCH_SIZE * 2 and step % 2 == 0:
                batch = replay_buffer.sample(BATCH_SIZE)
                if batch is not None:
                    trainer.update(batch, update_policy=update_policy)
            if done:
                break
            episode_reward += adjusted_reward
        episode_reward += adjusted_reward
        success_count += success
        data_logger.end_episode(episode, episode_reward, time.time(), success)
        if (episode+1) % 10 == 0:
            print(f"Episode {episode+1}, Reward: {episode_reward:.2f}, Success Rate: {success_count/(episode+1):.3f}")

    data_logger.save_all_data()
    trainer.save_model(os.path.join(save_dir, 'model_final.pth'))
    env.close()
    return {'rewards': [], 'save_dir': save_dir, 'pinn_net': trainer.pinn_net}

# ==================== PINN Safety Wrapper for SB3 ====================
class PINNSafetyWrapper(gym.Wrapper):
    def __init__(self, env, pinn_net, safety_lambda=5.0):
        super().__init__(env)
        self.pinn_net = pinn_net
        self.safety_lambda = safety_lambda

    def step(self, action):
        state = self.env.last_state if hasattr(self.env, 'last_state') else None
        next_state, original_reward, terminated, truncated, info = self.env.step(action)
        safety_margin = 0.0
        if self.pinn_net is not None and state is not None:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
                action_t = torch.FloatTensor(action).unsqueeze(0).to(DEVICE)
                _, safety_margin = self.pinn_net.check_safety(state_t, action_t)
        threshold = self.pinn_net.safety_threshold
        if safety_margin >= threshold:
            total_reward = original_reward + self.safety_lambda * 0.5 * (safety_margin - threshold)
        else:
            total_reward = original_reward - 5.0 * (threshold - safety_margin)
        info['pinn_safety_margin'] = safety_margin
        return next_state, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if hasattr(self.env, 'last_state'):
            self.env.last_state = obs
        return obs, info

# ==================== SB3 Data Collector Callback ====================
class ImprovedSB3DataCollector(BaseCallback):
    def __init__(self, algorithm_name, save_dir, pinn_net=None, verbose=0):
        super().__init__(verbose)
        self.algorithm_name = algorithm_name
        self.save_dir = save_dir
        self.pinn_net = pinn_net
        self.data_logger = EnhancedDataLogger(algorithm_name, save_dir)
        self.episode_count = 0
        self.current_episode_steps = []
        self.current_episode_reward = 0
        self.current_episode_start_time = time.time()
        self.last_observation = None

    def _on_step(self):
        actions = self.locals['actions']
        rewards = self.locals['rewards']
        dones = self.locals['dones']
        infos = self.locals['infos']
        observations = self.locals['observations'] if 'observations' in self.locals else self.locals.get('new_obs', None)

        if observations is not None:
            if isinstance(observations, torch.Tensor):
                state = observations.cpu().numpy()
            else:
                state = np.array(observations)
            if state.ndim > 1:
                state = state.reshape(-1)
        else:
            state = np.zeros(self.data_logger.episode_data[-1].get('state_dim',30) if self.data_logger.episode_data else 30)
        if isinstance(actions, torch.Tensor):
            action = actions.cpu().numpy()
        else:
            action = np.array(actions)
        if action.ndim > 1:
            action = action.flatten()
        reward = float(rewards[0]) if isinstance(rewards, (list, np.ndarray)) else float(rewards)
        done = bool(dones[0]) if isinstance(dones, (list, np.ndarray)) else bool(dones)
        info = infos[0] if isinstance(infos, list) and len(infos) > 0 else {}

        pinn_safety_margin = 0.0
        pinn_safety_violation = 0
        if self.pinn_net is not None:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
                action_t = torch.FloatTensor(action).unsqueeze(0).to(DEVICE)
                is_safe, safety_margin = self.pinn_net.check_safety(state_t, action_t)
                pinn_safety_margin = float(safety_margin)
                pinn_safety_violation = 0 if is_safe else 1

        if self.current_episode_steps == []:
            self.data_logger.start_episode()
        self.data_logger.record_step(state, action, reward, info,
                                     pinn_safety_margin=pinn_safety_margin,
                                     pinn_safety_violation=pinn_safety_violation)
        self.current_episode_steps.append(step_info := {...})
        self.current_episode_reward += reward

        if done:
            episode_duration = time.time() - self.current_episode_start_time
            success = 0 if info.get('sim_crashed', False) else 1
            self.data_logger.end_episode(self.episode_count, self.current_episode_reward, episode_duration, success)
            self.episode_count += 1
            self.current_episode_reward = 0
            self.current_episode_steps = []
            self.current_episode_start_time = time.time()
        return True

# ==================== SB3 Training Function ====================
def train_sb3_algorithm(algorithm_name, seed=42, pinn_net=None):
    print(f"\nTraining {algorithm_name} Algorithm (Seed: {seed})")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    env = gym.make('AndesEnv-v0')
    env = Monitor(env)
    if pinn_net is not None:
        env = PINNSafetyWrapper(env, pinn_net, safety_lambda=5.0)
    save_dir = os.path.join(SAVE_DIR, algorithm_name, f'seed_{seed}')
    os.makedirs(save_dir, exist_ok=True)
    callback = ImprovedSB3DataCollector(algorithm_name, save_dir, pinn_net=pinn_net)
    total_timesteps = MAX_EPISODES * MAX_STEPS

    if algorithm_name == 'SAC':
        model = SAC('MlpPolicy', env, verbose=0, seed=seed, learning_rate=3e-4,
                    buffer_size=200000, learning_starts=100, batch_size=128,
                    tau=SOFT_TAU, gamma=GAMMA, train_freq=1, gradient_steps=2,
                    policy_kwargs=dict(net_arch=dict(pi=[128,128], qf=[128,128]), log_std_init=-0.5),
                    device='auto')
    elif algorithm_name == 'PPO':
        model = PPO('MlpPolicy', env, verbose=0, seed=seed, learning_rate=3e-4,
                    n_steps=1024, batch_size=64, n_epochs=10, gamma=GAMMA,
                    gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
                    policy_kwargs=dict(net_arch=dict(pi=[256,256], vf=[256,256]), log_std_init=-0.5),
                    device='auto')
    elif algorithm_name == 'DDPG':
        n_actions = env.action_space.shape[0]
        action_noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(n_actions),
                                                    sigma=DDPG_NOISE_SIGMA * np.ones(n_actions),
                                                    theta=DDPG_NOISE_THETA, dt=1e-2)
        model = DDPG('MlpPolicy', env, verbose=0, seed=seed, learning_rate=1e-4,
                     buffer_size=200000, learning_starts=100, batch_size=256,
                     tau=0.005, gamma=GAMMA, train_freq=(1,"episode"), gradient_steps=-1,
                     action_noise=action_noise,
                     policy_kwargs=dict(net_arch=dict(pi=[256,256], qf=[256,256])),
                     device='auto')
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    model.learn(total_timesteps=total_timesteps, callback=callback, reset_num_timesteps=True, progress_bar=False)
    model.save(os.path.join(save_dir, 'model_final.zip'))
    env.close()
    return {'model': model, 'save_dir': save_dir, 'rewards': []}


# ==================== Test Functions ====================
def test_hierarchical_sac(seed=42, model_path=None, num_episodes=20):
    """Test PI-HLSAC algorithm with trained model"""
    print(f"\nTesting PI-HLSAC (Seed: {seed})")
    env = gym.make('AndesEnv-v0')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    pinn_net = load_pretrained_swing_pinn(state_dim, action_dim)
    trainer = HierarchicalAttentionSACTrainer(state_dim, action_dim, pinn_net=pinn_net)

    if model_path is None:
        model_path = os.path.join(SAVE_DIR, 'PI-HLSAC', f'seed_{seed}', 'model_final.pth')
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=DEVICE)
        trainer.policy_net.load_state_dict(checkpoint['policy_net'])
        trainer.q_net1.load_state_dict(checkpoint['q_net1'])
        trainer.q_net2.load_state_dict(checkpoint['q_net2'])
        trainer.pinn_net.load_state_dict(checkpoint['pinn_net'])
        print(f"Model loaded from {model_path}")
    else:
        print(f"Model not found: {model_path}, using untrained network")

    # Test directory under ./test (parallel to ./train)
    test_dir = os.path.join(TEST_BASE_DIR, 'PI-HLSAC', f'seed_{seed}')
    os.makedirs(test_dir, exist_ok=True)
    data_logger = EnhancedDataLogger('PI-HLSAC_test', test_dir)

    total_rewards = []
    safety_margins = []
    success_count = 0

    for episode in range(num_episodes):
        data_logger.start_episode()
        state, info = env.reset()
        episode_reward = 0
        step_count = 0
        done = False
        success = 1

        while not done and step_count < MAX_STEPS:
            action, _ = trainer.policy_net.get_action(state, deterministic=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
                action_t = torch.FloatTensor(action).unsqueeze(0).to(DEVICE)
                is_safe, safety_margin = trainer.pinn_net.check_safety(state_t, action_t)

            data_logger.record_step(state, action, reward, info,
                                    pinn_safety_margin=safety_margin,
                                    pinn_safety_violation=0 if is_safe else 1)
            episode_reward += reward
            state = next_state
            step_count += 1

        if info.get('sim_crashed', False):
            success = 0
        success_count += success
        total_rewards.append(episode_reward)
        safety_margins.append(np.mean([s['pinn_safety_margin'] for s in data_logger.current_episode_steps]))
        data_logger.end_episode(episode, episode_reward, time.time(), success)

        print(f"Test Episode {episode+1}: Reward={episode_reward:.2f}, Safety={safety_margins[-1]:.3f}, Success={success}")

    data_logger.save_all_data()
    print(f"\nPI-HLSAC Test Results: Avg Reward={np.mean(total_rewards):.2f}, "
          f"Std Reward={np.std(total_rewards):.2f}, Success Rate={success_count/num_episodes:.3f}, "
          f"Avg Safety Margin={np.mean(safety_margins):.3f}")
    env.close()
    return total_rewards


def test_sb3_algorithm(algorithm_name, seed=42, model_path=None, num_episodes=20):
    """Test SB3 algorithm (SAC/PPO/DDPG) with trained model"""
    print(f"\nTesting {algorithm_name} (Seed: {seed})")
    env = gym.make('AndesEnv-v0')
    env = Monitor(env)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    pinn_net = load_pretrained_swing_pinn(state_dim, action_dim)
    env = PINNSafetyWrapper(env, pinn_net, safety_lambda=5.0)

    if model_path is None:
        model_path = os.path.join(SAVE_DIR, algorithm_name, f'seed_{seed}', 'model_final.zip')
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return []

    if algorithm_name == 'SAC':
        model = SAC.load(model_path, env=env, device=DEVICE)
    elif algorithm_name == 'PPO':
        model = PPO.load(model_path, env=env, device=DEVICE)
    elif algorithm_name == 'DDPG':
        model = DDPG.load(model_path, env=env, device=DEVICE)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    # Test directory under ./test (parallel to ./train)
    test_dir = os.path.join(TEST_BASE_DIR, algorithm_name, f'seed_{seed}')
    os.makedirs(test_dir, exist_ok=True)
    data_logger = EnhancedDataLogger(f'{algorithm_name}_test', test_dir)

    total_rewards = []
    safety_margins = []
    success_count = 0

    for episode in range(num_episodes):
        data_logger.start_episode()
        state, info = env.reset()
        episode_reward = 0
        step_count = 0
        done = False
        success = 1

        while not done and step_count < MAX_STEPS:
            action, _ = model.predict(state, deterministic=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
                action_t = torch.FloatTensor(action).unsqueeze(0).to(DEVICE)
                is_safe, safety_margin = pinn_net.check_safety(state_t, action_t)

            data_logger.record_step(state, action, reward, info,
                                    pinn_safety_margin=safety_margin,
                                    pinn_safety_violation=0 if is_safe else 1)
            episode_reward += reward
            state = next_state
            step_count += 1

        if info.get('sim_crashed', False):
            success = 0
        success_count += success
        total_rewards.append(episode_reward)
        safety_margins.append(np.mean([s['pinn_safety_margin'] for s in data_logger.current_episode_steps]))
        data_logger.end_episode(episode, episode_reward, time.time(), success)

        print(f"Test Episode {episode+1}: Reward={episode_reward:.2f}, Safety={safety_margins[-1]:.3f}, Success={success}")

    data_logger.save_all_data()
    print(f"\n{algorithm_name} Test Results: Avg Reward={np.mean(total_rewards):.2f}, "
          f"Std Reward={np.std(total_rewards):.2f}, Success Rate={success_count/num_episodes:.3f}, "
          f"Avg Safety Margin={np.mean(safety_margins):.3f}")
    env.close()
    return total_rewards

# ==================== Main with Train/Test Mode ====================
def main(mode='train'):
    print(f"Power System Control with PINN Safety - Mode: {mode.upper()}")
    env = gym.make('AndesEnv-v0')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    env.close()

    if mode == 'train':
        # Pre-train PINN
        pinn_net = pretrain_swing_equation_pinn(state_dim, action_dim)
        # Train all algorithms
        train_hierarchical_sac_algorithm(seed=42, pinn_net=pinn_net)
        train_sb3_algorithm('SAC', seed=42, pinn_net=pinn_net)
        train_sb3_algorithm('PPO', seed=42, pinn_net=pinn_net)
        train_sb3_algorithm('DDPG', seed=42, pinn_net=pinn_net)
        print("All training completed.")

    elif mode == 'test':
        # Test all algorithms
        test_hierarchical_sac(seed=42, num_episodes=20)
        test_sb3_algorithm('SAC', seed=42, num_episodes=20)
        test_sb3_algorithm('PPO', seed=42, num_episodes=20)
        test_sb3_algorithm('DDPG', seed=42, num_episodes=20)
    else:
        print(f"Unknown mode: {mode}. Use 'train' or 'test'.")


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else 'train'
    main(mode=mode)
