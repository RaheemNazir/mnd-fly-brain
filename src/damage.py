"""Step 3: the four simulated damage patterns, plus size-matched random controls.

Every function takes a damage level between 0.0 (intact) and 1.0 (full pattern applied)
and returns what the engine needs:
    alive      (N,) bool   False = neuron silenced
    syn_health (N,) float  synapse strength multiplier per neuron (1 = intact)

Patterns
  dopamine  silence predicted-dopamine neurons            (the damage pattern seen in Parkinson's)
  synapse   weaken synapses, spreading out from the       (the damage pattern seen in Alzheimer's)
            mushroom body along the wiring, 10% per stage
  gaba      silence predicted-GABA (inhibitory) neurons   (the damage pattern behind seizures)
  motor     silence descending + motor neurons            (the damage pattern seen in motor neuron disease)

Controls (same amount of damage, random location; idea taken from StrokeSim's random strokes)
  rand_dopamine, rand_gaba, rand_motor : silence the same NUMBER of randomly chosen neurons
  rand_synapse                         : same synapse-health values, shuffled across neurons
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ['dopamine', 'synapse', 'gaba', 'motor']
CONTROLS = ['rand_dopamine', 'rand_synapse', 'rand_gaba', 'rand_motor']
LABEL = {
    'healthy': 'Healthy',
    'dopamine': "Parkinson's-type damage",
    'synapse': "Alzheimer's-type damage",
    'gaba': 'Epilepsy-type damage',
    'motor': 'MND-type damage',
}
WHAT = {
    'dopamine': 'dopamine neurons silenced',
    'synapse': 'synapses weakened, spreading from the memory centre',
    'gaba': 'inhibitory (GABA) neurons silenced',
    'motor': 'descending and motor neurons silenced',
}


class Damage:
    def __init__(self, neurons_npz=ROOT / 'work' / 'neurons.npz'):
        z = np.load(neurons_npz, allow_pickle=True)
        self.z = z
        self.N = len(z['ids'])
        sensory = z['super_class'] == 'sensory'
        # Transmitter predictions are unreliable for peripheral sensory cells (for example
        # photoreceptors use histamine, which the classifier cannot output), and these are not
        # the cells lost in the conditions we borrow the patterns from, so they are left out.
        self.pop = {
            'dopamine': np.flatnonzero(z['da_pred'] & ~sensory),
            'gaba': np.flatnonzero(z['gaba_pred'] & ~sensory),
            'motor': np.flatnonzero(z['desc'] | z['motor']),
            'mushroom_body': np.flatnonzero(z['is_kc']),
        }
        self.hops = z['hops'].astype(np.int32)
        self.spread_q = z['spread_q'].astype(np.float64)

    # ---- silencing patterns -------------------------------------------------------------
    def order(self, pattern, seed):
        """Order in which neurons are lost. Nested: the 20% set contains the 10% set."""
        rng = np.random.default_rng(1000 + seed)
        if pattern.startswith('rand_'):
            n = len(self.pop[pattern[5:]])
            return rng.permutation(self.N)[:n]
        return rng.permutation(self.pop[pattern])

    def alive(self, pattern, level, seed):
        a = np.ones(self.N, dtype=bool)
        if pattern in ('synapse', 'rand_synapse', 'healthy') or level <= 0:
            return a
        o = self.order(pattern, seed)
        a[o[:int(round(level * len(o)))]] = False
        return a

    # ---- synapse weakening, spreading from the mushroom body ----------------------------
    def syn_health(self, pattern, level, seed):
        h = np.ones(self.N, dtype=np.float32)
        if pattern not in ('synapse', 'rand_synapse') or level <= 0:
            return h
        stage = level * 10.0                                # stage 1..10
        # The damage front starts in the mushroom body (Kenyon cells) and moves outward through the
        # wiring: a neuron's turn comes at stage 9 * q, where q in 0..1 is its rank by network
        # proximity to the mushroom body (see build_populations.py). Once reached, a neuron loses
        # 10% of its synaptic strength per stage. Each synapse takes the health of its weaker end.
        onset = 9.0 * np.nan_to_num(self.spread_q, nan=1e6)
        h = np.clip(1.0 - 0.1 * np.clip(stage - onset, 0, None), 0.0, 1.0).astype(np.float32)
        if pattern == 'rand_synapse':
            h = np.random.default_rng(2000 + seed).permutation(h)
        return h

    def describe(self):
        return {k: int(len(v)) for k, v in self.pop.items()}
