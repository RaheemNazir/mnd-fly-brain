"""GPU port of the Shiu et al. 2024 whole-brain leaky integrate-and-fire model.

Same equations, same parameters, same update order as the Brian2 model in
external/Drosophila_brain_model/model.py. Only the implementation differs:
PyTorch tensors on the GPU, many trials / damage conditions run side by side
as a batch. Validated against the original Brian2 model in validate_engine.py.

Model (per neuron):
    dv/dt = (v_0 - v + g) / t_mbr      (frozen while refractory)
    dg/dt = -g / tau                   (frozen while refractory)
    spike when v > v_th and not refractory; then v = v_rst, g = 0
    a spike adds w_syn * (signed synapse count) to g of each target, 1.8 ms later
    (input arriving while the target is refractory is discarded, as in Brian2)
    stimulated neurons get Poisson kicks of w_syn * f_poi straight onto v and
    have no refractory period

Damage hooks (per batch element, so every damage level runs in one go):
    alive       (B, N) bool   False = neuron silenced (never fires, so no output)
    syn_health  (B, N) float  1 = intact. Each synapse is scaled by
                              min(health[pre], health[post])  (synapse weakening)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SHIU = ROOT / 'external' / 'Drosophila_brain_model'
FILES = {
    '630': ('2023_03_23_completeness_630_final.csv', '2023_03_23_connectivity_630_final.parquet'),
    '783': ('Completeness_783.csv', 'Connectivity_783.parquet'),
}

# Parameters copied from Shiu et al. model.py default_params (units: mV, ms)
P = dict(v_0=-52.0, v_rst=-52.0, v_th=-45.0, t_mbr=20.0, tau=5.0, t_rfc=2.2, t_dly=1.8,
         w_syn=0.275, f_poi=250.0, dt=0.1)


class FlyBrain:
    def __init__(self, version='783', device=None, paths=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        comp, con = paths if paths else (SHIU / f for f in FILES[version])
        df_comp = pd.read_csv(comp, index_col=0)
        self.ids = df_comp.index.values.astype(np.int64)
        self.N = len(self.ids)
        self.id2i = {int(f): i for i, f in enumerate(self.ids)}
        df = pd.read_parquet(con, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory x Connectivity'])
        pre = df['Presynaptic_Index'].values.astype(np.int64)
        post = df['Postsynaptic_Index'].values.astype(np.int64)
        sw = df['Excitatory x Connectivity'].values.astype(np.float32)   # signed synapse count
        order = np.argsort(pre, kind='stable')
        self.pre_np, self.post_np, self.sw_np = pre[order], post[order], sw[order]
        outdeg = np.bincount(self.pre_np, minlength=self.N)
        rowptr = np.zeros(self.N + 1, dtype=np.int64)
        rowptr[1:] = np.cumsum(outdeg)
        d = self.device
        self.rowptr = torch.from_numpy(rowptr).to(d)
        self.outdeg = torch.from_numpy(outdeg).to(d)
        self.post = torch.from_numpy(self.post_np).to(d)
        self.sw = torch.from_numpy(self.sw_np).to(d)

    def idx(self, flywire_ids):
        return np.array([self.id2i[int(f)] for f in flywire_ids if int(f) in self.id2i], dtype=np.int64)

    @torch.no_grad()
    def run(self, stim_rate, B=None, t_run_ms=1000.0, alive=None, syn_health=None, w_syn=None,
            seed=0, bin_ms=None, record_events=False, t_stim_on_ms=0.0, progress=False,
            max_events=6_000_000, forced_kicks=None, frame_ms=None):
        """Simulate B trials side by side.

        stim_rate : (N,) or (B, N) tensor/array of Poisson rates in Hz (0 = not stimulated)
        alive     : optional (B, N) bool tensor
        syn_health: optional (B, N) float tensor
        bin_ms    : if set, also return spike counts per time bin summed over `bin_groups`
        record_events : return every spike as (step, batch, neuron) int32 arrays (small B only)
        Returns dict with 'counts' (B, N) int32 on CPU, plus optional recordings.
        """
        d = self.device
        N = self.N
        stim = torch.as_tensor(stim_rate, dtype=torch.float32, device=d)
        if stim.dim() == 1:
            stim = stim.unsqueeze(0).expand(B or 1, N)
        B = stim.shape[0]
        w_syn = P['w_syn'] if w_syn is None else w_syn
        dt = P['dt']
        n_steps = int(round(t_run_ms / dt))
        e_m = float(np.exp(-dt / P['t_mbr']))
        e_s = float(np.exp(-dt / P['tau']))
        A = P['tau'] / (P['tau'] - P['t_mbr'])              # exact solution of the linear ODE pair
        rfc_steps = int(round(P['t_rfc'] / dt)) - 1          # steps frozen after a spike (see README)
        dly = int(round(P['t_dly'] / dt))
        L = dly + 1
        kick = w_syn * P['f_poi']
        p_poi = (stim * (dt / 1000.0)).contiguous()          # Bernoulli prob per step (N=1 binomial)
        is_poi = stim > 0
        stim_cols = torch.nonzero(is_poi.any(0)).squeeze(1)  # only draw random numbers where needed
        p_sub = p_poi[:, stim_cols]
        gen = torch.Generator(device=d)
        gen.manual_seed(int(seed))

        v = torch.full((B, N), P['v_0'], device=d)
        g = torch.zeros((B, N), device=d)
        ref = torch.zeros((B, N), dtype=torch.int16, device=d)
        buf = torch.zeros((L, B, N), device=d)
        counts = torch.zeros((B, N), dtype=torch.int32, device=d)
        w = self.sw * w_syn
        ev_t, ev_b, ev_n = [], [], []
        n_bins = int(np.ceil(t_run_ms / bin_ms)) if bin_ms else 0
        binned = torch.zeros((n_bins, B), dtype=torch.int64, device=d) if bin_ms else None
        steps_per_bin = int(round(bin_ms / dt)) if bin_ms else 0
        stim_on_step = int(round(t_stim_on_ms / dt))
        # optional movie recording: spikes per neuron per frame (uint8), kept on the CPU
        steps_per_frame = int(round(frame_ms / dt)) if frame_ms else 0
        n_frames = n_steps // steps_per_frame if frame_ms else 0
        frames = np.zeros((n_frames, B, N), dtype=np.uint8) if frame_ms else None
        fcur = torch.zeros((B, N), dtype=torch.uint8, device=d) if frame_ms else None

        for k in range(n_steps):
            # 1. state update (exact integration), frozen while refractory
            nr = ref == 0
            v_new = P['v_0'] + (v - P['v_0'] - A * g) * e_m + A * g * e_s
            v = torch.where(nr, v_new, v)
            g = torch.where(nr, g * e_s, g)
            ref = torch.clamp(ref - 1, min=0)
            # 2. threshold
            spk = (v > P['v_th']) & nr
            if alive is not None:
                spk &= alive
            # 3. synapses: deliver spikes that left 1.8 ms ago, then queue the new ones
            # (Brian2 drops input that arrives while the target is refractory, because g is
            #  declared "unless refractory"; checked against Brian2 in validate_engine.py)
            slot = k % L
            g += buf[slot] * nr
            buf[slot].zero_()
            nz = torch.nonzero(spk)
            if nz.shape[0]:
                b_i, n_i = nz[:, 0], nz[:, 1]
                counts.view(-1).index_add_(0, b_i * N + n_i, torch.ones_like(b_i, dtype=torch.int32))
                if record_events:
                    ev_t.append(torch.full_like(b_i, k, dtype=torch.int32).cpu())
                    ev_b.append(b_i.to(torch.int16).cpu())
                    ev_n.append(n_i.to(torch.int32).cpu())
                if bin_ms:
                    binned[k // steps_per_bin].index_add_(0, b_i, torch.ones_like(b_i))
                if frame_ms:
                    fcur[spk] += 1
                cnt = self.outdeg[n_i]
                tgt = buf[(k + dly) % L].view(-1)
                csum = torch.cumsum(cnt, 0)
                total = int(csum[-1])
                if total:
                    # split into chunks so a runaway (seizure-like) step cannot exhaust GPU memory
                    start_s = 0
                    while start_s < nz.shape[0]:
                        base = int(csum[start_s - 1]) if start_s else 0
                        end_s = int(torch.searchsorted(csum, base + max_events, right=True))
                        end_s = max(end_s, start_s + 1)
                        c = cnt[start_s:end_s]
                        tot = int(c.sum())
                        if tot:
                            rep = torch.repeat_interleave(torch.arange(c.shape[0], device=d), c)
                            first = torch.cumsum(c, 0) - c
                            sidx = self.rowptr[n_i[start_s:end_s]][rep] + (torch.arange(tot, device=d) - first[rep])
                            post = self.post[sidx]
                            ww = w[sidx]
                            bb = b_i[start_s:end_s][rep]
                            if syn_health is not None:
                                nn = n_i[start_s:end_s][rep]
                                ww = ww * torch.minimum(syn_health[bb, nn], syn_health[bb, post])
                            tgt.index_add_(0, bb * N + post, ww)
                        start_s = end_s
            # Poisson input onto v (PoissonInput, N=1)
            if k >= stim_on_step and stim_cols.numel():
                kicks = torch.rand(p_sub.shape, device=d, generator=gen) < p_sub
                v[:, stim_cols] += kicks * kick
            if forced_kicks is not None and k in forced_kicks:   # test hook: deterministic input
                v.view(-1)[forced_kicks[k]] += kick
            # 4. reset
            if nz.shape[0]:
                v[spk] = P['v_rst']
                g[spk] = 0.0
                ref[spk] = rfc_steps
                ref[spk & is_poi] = 0
            if frame_ms and (k + 1) % steps_per_frame == 0 and (k + 1) // steps_per_frame <= n_frames:
                frames[(k + 1) // steps_per_frame - 1] = fcur.cpu().numpy()
                fcur.zero_()
            if progress and (k + 1) % 2000 == 0:
                print(f'    step {k + 1}/{n_steps}  spikes so far {int(counts.sum())}', flush=True)

        out = {'counts': counts.cpu().numpy()}
        if bin_ms:
            out['binned'] = binned.cpu().numpy()
        if frame_ms:
            out['frames'] = frames
        if record_events:
            cat = lambda xs, dt_: torch.cat(xs).numpy() if xs else np.zeros(0, dtype=dt_)
            out['ev_step'], out['ev_batch'], out['ev_neuron'] = cat(ev_t, np.int32), cat(ev_b, np.int16), cat(ev_n, np.int32)
        return out

    def stim_vector(self, flywire_ids, rate_hz):
        s = np.zeros(self.N, dtype=np.float32)
        s[self.idx(flywire_ids)] = rate_hz
        return s
