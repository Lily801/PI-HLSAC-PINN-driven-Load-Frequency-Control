import os
import pathlib
import random
import numpy as np
import andes
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
import torch

GPU = False
if GPU:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device("cpu")

class AndesEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self):
        path = pathlib.Path(__file__).parent.absolute()
        self.path = os.path.join(path, "ieee14_andes1.xlsx")
        self.tf = 11.0
        self.tstep = 1 / 30
        self.fixt = True
        self.no_pbar = True
        self.action_instants = np.linspace(1, 11, 10)
        self.max_steps = 10
        self.N = self.max_steps
        self.t_act = 1.0
        self.N_TG = 4
        self.N_VSG = 1
        self.N_GF = 1
        self.N_Bus = 14
        self.N_obs = 30
        self.N_act = 5

        self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(self.N_obs,), dtype=np.float32)
        self.action_space = spaces.Box(low=-0.5, high=0.5, shape=(self.N_act,), dtype=np.float32)

        self.i = 0
        self.state = None
        self.steps_beyond_done = None
        self.action_last = None
        self.step_count = 0

        self.action_low = -0.5
        self.action_high = 0.5
        self.ramp_rate_limit = 0.1

        # Data storage for rendering (simplified)
        self.t_render = None
        self.final_wg_render = None
        self.final_wvsg_render = None
        self.final_wgf_render = None
        self.final_ROCOF_render = None
        self.final_wcoi_render = None
        self.final_PG_render = None
        self.final_Pvsg_render = None
        self.final_Pgf_render = None
        self.final_volt_render = None
        self.final_deltag_render = None
        self.final_deltavsg_render = None
        self.final_deltagf_render = None
        self.final_deltacoi_render = None

        # Logging lists
        self.wg_print = []
        self.wvsg_print = []
        self.wgf_print = []
        self.rocof_print = []
        self.V_load_print = []
        self.PG_print = []
        self.Pvsg_print = []
        self.Pgf_print = []
        self.act_print = []
        self.action_0_print = []
        self.action_1_print = []
        self.action_2_print = []
        self.action_3_print = []
        self.action_4_print = []
        self.reward_print = []
        self.Eimb_print = []

        self.disturbance_type = None
        self.dist_severity = None
        self.dist_duration = None
        self.dist_location = None
        self.tm0 = None
        self.te0 = None
        self.Pe0_vsg = None
        self.Pe0_gf = None
        self.E_imb = 0.0

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def initialize(self):
        self.i = 0
        self.step_count = 0
        self.sim_case = andes.run(self.path, no_output=True)
        self.sim_case.PQ.config.p2p = 1
        self.sim_case.PQ.config.p2z = 0
        self.sim_case.PQ.config.p2i = 0
        self.sim_case.PQ.config.q2q = 1
        self.sim_case.PQ.config.q2z = 0
        self.sim_case.PQ.config.q2i = 0
        self.sim_case.TDS.init()

        # Disturbance selection
        self.disturbance_type = random.choice(['load_disturbance', 'line_trip'])
        if self.disturbance_type == 'load_disturbance':
            self.disturbus = random.choice(range(0, 49, 2))
            self.recoverbus = self.disturbus + 1
            self.dist_severity = random.uniform(0.1, 0.6)
            self.dist_duration = np.array(self.sim_case.Alter.t.v)[self.recoverbus] - np.array(self.sim_case.Alter.t.v)[self.disturbus]
            self.sim_case.Alter.amount.v[self.disturbus] = self.dist_severity
            self.sim_case.Alter.amount.v[self.recoverbus] = self.dist_severity
        elif self.disturbance_type == 'line_trip':
            self.disturbus = random.choice(range(0, 69, 2))
            self.recoverbus = self.disturbus + 1
            self.dist_duration = np.array(self.sim_case.Toggler.t.v)[self.recoverbus] - np.array(self.sim_case.Toggler.t.v)[self.disturbus]
            self.sim_case.Toggler.u.v[self.disturbus] = 1
            self.sim_case.Toggler.u.v[self.recoverbus] = 1
            self.dist_severity = 1

        self.sim_case.TDS.config.fixt = self.fixt
        self._setup_indices()
        assert self.sim_to_next(), "First simulation step failed"
        self.action_last = np.zeros(self.N_act)
        self._clear_print_data()
        return True

    def _setup_indices(self):
        self.delta_idx = np.array(self.sim_case.GENROU.delta.a)
        self.w_idx = np.array(self.sim_case.GENROU.omega.a)
        self.Pg_idx = np.array(self.sim_case.GENROU.Pe.a)
        self.tm_idx = np.array(self.sim_case.GENROU.tm.a)
        self.te_idx = np.array(self.sim_case.GENROU.te.a)
        self.wvsg_idx = np.array(self.sim_case.REGCV2.omega.a)
        self.deltavsg_idx = np.array(self.sim_case.REGCV2.delta.a)
        self.Pvsg_idx = np.array(self.sim_case.REGCV2.Pe.a)
        self.deltagf_idx = np.array(self.sim_case.REGF2.delta.a)
        self.Pgf_idx = np.array(self.sim_case.REGF2.Pe.a)
        self.voltage_idx = np.array(self.sim_case.Bus.v.a)
        self.wcoi_idx = np.array(self.sim_case.COI.omega.a)
        self.deltacoi_idx = np.array(self.sim_case.COI.delta.a)
        self.BusROCOF_idx = np.array(self.sim_case.BusROCOF.Wf_y.a)
        self.Busfreq_idx = np.array(self.sim_case.BusFreq.f.a)
        self.tg_idx = [i for i in self.sim_case.TurbineGov._idx2model.keys()]
        self.vsg_idx = [i for i in self.sim_case.RenGen._idx2model.keys()]

    def _clear_print_data(self):
        self.wg_print = []
        self.wvsg_print = []
        self.wgf_print = []
        self.rocof_print = []
        self.V_load_print = []
        self.PG_print = []
        self.Pvsg_print = []
        self.Pgf_print = []
        self.act_print = []
        self.action_0_print = []
        self.action_1_print = []
        self.action_2_print = []
        self.action_3_print = []
        self.action_4_print = []
        self.reward_print = []
        self.Eimb_print = []

    def sim_to_next(self):
        next_time = self.tf if self.i >= len(self.action_instants) else float(self.action_instants[self.i])
        self.sim_case.TDS.config.tf = next_time
        self.i += 1
        return self.sim_case.TDS.run(self.no_pbar)

    def _flatten_array(self, arr):
        if isinstance(arr, np.ndarray):
            return arr.flatten()
        elif isinstance(arr, (list, tuple)):
            return np.array(arr).flatten()
        else:
            return np.array([arr]).flatten()

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.initialize()
        self.step_count = 0
        self.tm0 = self._flatten_array(self.sim_case.dae.y[self.tm_idx])
        self.te0 = self._flatten_array(self.sim_case.dae.y[self.te_idx])
        self.Pe0_vsg = 0.3
        self.Pe0_gf = 0.2
        self.E_imb = 0.0

        # Extract observation components (abbreviated for clarity)
        wg = self._flatten_array(self.sim_case.dae.x[self.w_idx])[:4]
        w_vsg = self._flatten_array(self.sim_case.dae.y[self.wvsg_idx])
        BusFreq = self._flatten_array(self.sim_case.dae.y[self.Busfreq_idx])
        w_gf = BusFreq[6]
        tm = self._flatten_array(self.sim_case.dae.y[self.tm_idx])[:4]
        deltacoi = self._flatten_array(self.sim_case.dae.y[self.deltacoi_idx])
        deltag = self._flatten_array(self.sim_case.dae.x[self.delta_idx])[:4]
        delta_vsg = self._flatten_array(self.sim_case.dae.x[self.deltavsg_idx])
        delta_gf = self._flatten_array(self.sim_case.dae.x[self.deltagf_idx])
        P_G = self._flatten_array(self.sim_case.dae.y[self.Pg_idx])[:4]
        P_vsg = self._flatten_array(self.sim_case.dae.y[self.Pvsg_idx])
        P_gf = self._flatten_array(self.sim_case.dae.y[self.Pgf_idx])
        voltage = self._flatten_array(self.sim_case.dae.y[self.voltage_idx])
        V_load_indices = [0,2,5,7,1,13]
        V_load = np.array([voltage[i] for i in V_load_indices])
        E_imb = self.E_imb

        # Build observation vector (30-dim)
        obs = np.concatenate([wg, [w_vsg[0]], [w_gf], tm, [deltacoi[0]], deltag, [delta_vsg[0]], [delta_gf[0]],
                              P_G, [P_vsg[0]], [P_gf[0]], V_load, [E_imb]]).astype(np.float32)
        # Ensure exactly 30 dimensions
        if len(obs) != self.N_obs:
            obs = np.pad(obs, (0, self.N_obs - len(obs)), 'constant') if len(obs) < self.N_obs else obs[:self.N_obs]

        info = {'disturbance_type': self.disturbance_type, 'dist_severity': self.dist_severity}
        return obs, info

    def _layer1_immediate_constraint(self, action, convergence_signal=True):
        if isinstance(action, (list, tuple)):
            action = np.array(action, dtype=np.float32)
        elif isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy().astype(np.float32)
        if len(action) != self.N_act:
            action = np.pad(action, (0, self.N_act - len(action)), 'constant') if len(action) < self.N_act else action[:self.N_act]
        if self.action_last is None or len(self.action_last) != len(action):
            self.action_last = np.zeros_like(action)
        action_clipped = np.clip(action, self.action_low, self.action_high)
        ramp_constraint = np.clip(action_clipped - self.action_last, -self.ramp_rate_limit, self.ramp_rate_limit)
        action_constrained = self.action_last + ramp_constraint
        if not convergence_signal:
            action_constrained = self.action_last * 0.5
        self.action_last = action_constrained.copy()
        return action_constrained

    def step(self, action):
        try:
            if action is None:
                action = np.zeros(self.N_act, dtype=np.float32)
            action_constrained = self._layer1_immediate_constraint(action, convergence_signal=True)
            current_time = self.sim_case.dae.t
            if current_time >= self.dist_duration:
                action_constrained[:] = 0.0

            if len(action_constrained) >= 4:
                self.sim_case.TurbineGov.set(src='paux0', idx=self.tg_idx, value=action_constrained[0:4], attr='v')
            if len(action_constrained) >= 5:
                REGFidx = self.vsg_idx[1] if len(self.vsg_idx) > 1 else self.vsg_idx[0]
                self.sim_case.RenGen.set(src='Paux', idx=REGFidx, value=action_constrained[4], attr='v')

            sim_crashed = not self.sim_to_next()
            self.step_count += 1

            tm_current = self._flatten_array(self.sim_case.dae.y[self.tm_idx])
            te_current = self._flatten_array(self.sim_case.dae.y[self.te_idx])
            P_vsg = self._flatten_array(self.sim_case.dae.y[self.Pvsg_idx])
            P_gf = self._flatten_array(self.sim_case.dae.y[self.Pgf_idx])
            delta_tm = tm_current - self.tm0
            delta_te = te_current - self.te0
            delta_P_sg = delta_tm - delta_te
            delta_P_vsg = 0.0 - (P_vsg - self.Pe0_vsg)
            delta_P_gf = action_constrained[4] - (P_gf - self.Pe0_gf)
            delta_P_total = np.sum(delta_P_sg) + delta_P_vsg + delta_P_gf
            self.E_imb += delta_P_total * self.t_act

            # Extract observation (abbreviated similarly as in reset)
            wg = self._flatten_array(self.sim_case.dae.x[self.w_idx])[:4]
            w_vsg = self._flatten_array(self.sim_case.dae.y[self.wvsg_idx])
            BusFreq = self._flatten_array(self.sim_case.dae.y[self.Busfreq_idx])
            w_gf = BusFreq[6]
            tm = self._flatten_array(self.sim_case.dae.y[self.tm_idx])[:4]
            deltacoi = self._flatten_array(self.sim_case.dae.y[self.deltacoi_idx])
            deltag = self._flatten_array(self.sim_case.dae.x[self.delta_idx])[:4]
            delta_vsg = self._flatten_array(self.sim_case.dae.x[self.deltavsg_idx])
            delta_gf = self._flatten_array(self.sim_case.dae.x[self.deltagf_idx])
            P_G = self._flatten_array(self.sim_case.dae.y[self.Pg_idx])[:4]
            P_vsg = self._flatten_array(self.sim_case.dae.y[self.Pvsg_idx])
            P_gf = self._flatten_array(self.sim_case.dae.y[self.Pgf_idx])
            voltage = self._flatten_array(self.sim_case.dae.y[self.voltage_idx])
            V_load_indices = [0,2,5,7,1,13]
            V_load = np.array([voltage[i] for i in V_load_indices])
            E_imb = self.E_imb

            obs = np.concatenate([wg, [w_vsg[0]], [w_gf], tm, [deltacoi[0]], deltag, [delta_vsg[0]], [delta_gf[0]],
                                  P_G, [P_vsg[0]], [P_gf[0]], V_load, [E_imb]]).astype(np.float32)
            if len(obs) != self.N_obs:
                obs = np.pad(obs, (0, self.N_obs - len(obs)), 'constant') if len(obs) < self.N_obs else obs[:self.N_obs]

            base_reward = self._compute_base_reward(wg, w_vsg, w_gf, deltag-deltacoi, delta_vsg-deltacoi, delta_gf-deltacoi, V_load, action_constrained)
            reward = base_reward

            terminated = False
            truncated = False
            if sim_crashed:
                reward = -5000.0
                terminated = True
            if self.step_count >= self.max_steps:
                truncated = True
            if self.i >= len(self.action_instants):
                terminated = True

            self._save_step_data(wg, w_vsg, w_gf, self._flatten_array(self.sim_case.dae.y[self.BusROCOF_idx]),
                                 V_load, P_G, P_vsg, P_gf, action_constrained, reward)

            info = {'step': self.step_count, 'sim_crashed': sim_crashed}
            if terminated or truncated:
                # Store final simulation data for rendering (abbreviated)
                self.t_render = np.array(self.sim_case.dae.ts.t)
                self.final_wg_render = np.array(self.sim_case.dae.ts.x[:, self.w_idx])
                self.final_wvsg_render = np.array(self.sim_case.dae.ts.y[:, self.wvsg_idx])
                # ... other rendering data ...

            return obs, reward, terminated, truncated, info
        except Exception as e:
            print(f"Error in step: {e}")
            return np.zeros(self.N_obs, dtype=np.float32), -100.0, True, False, {'error': str(e)}

    def _compute_base_reward(self, wg, w_vsg, w_gf, dg_coi, dvsg_coi, dgf_coi, V_load, action):
        w_all = np.concatenate([wg, w_vsg])
        freq_penalty = 50.0 * np.sum((w_all - 1.0) ** 2)
        angle_errors = np.concatenate([dg_coi, dvsg_coi, dgf_coi])
        angle_penalty = 1.0 * np.sum(np.maximum(np.abs(angle_errors) - 1.0, 0))
        V_ref = [1.03,1.01,1.03,1.03,1.03,1.01]
        volt_penalty = 20.0 * np.sum((V_load - V_ref) ** 2)
        control_penalty = 0.2 * np.sum(action ** 2)
        survival_bonus = 0.5
        return survival_bonus - freq_penalty - angle_penalty - volt_penalty - control_penalty

    def _save_step_data(self, wg, w_vsg, w_gf, ROCOF, V_load, P_G, P_vsg, P_gf, action, reward):
        self.wg_print.append(list(wg[:4]))
        self.wvsg_print.append(float(w_vsg[0]) if w_vsg.size else 0.0)
        self.wgf_print.append(float(w_gf[0]) if w_gf.size else 0.0)
        self.rocof_print.append(list(ROCOF[:4]) if ROCOF.size >=4 else list(ROCOF))
        self.V_load_print.append(list(V_load[:4]) if V_load.size >=4 else list(V_load))
        self.PG_print.append(list(P_G[:4]) if P_G.size >=4 else list(P_G))
        self.Pvsg_print.append(float(P_vsg[0]) if P_vsg.size else 0.0)
        self.Pgf_print.append(float(P_gf[0]) if P_gf.size else 0.0)
        self.Eimb_print.append(self.E_imb)
        action_list = action.tolist() if isinstance(action, np.ndarray) else list(action)
        while len(action_list) < 5: action_list.append(0.0)
        self.action_0_print.append(action_list[0])
        self.action_1_print.append(action_list[1])
        self.action_2_print.append(action_list[2])
        self.action_3_print.append(action_list[3])
        self.action_4_print.append(action_list[4])
        self.reward_print.append(reward)

    def render(self, mode='human'):
        # Simplified rendering (can be omitted if not used)
        pass

    def close(self):
        try:
            self.sim_case.clear()
        except:
            pass