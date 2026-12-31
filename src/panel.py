"""The fixed sensory stimulus panel applied to every brain (healthy and damaged)."""
import numpy as np

import stimuli as S

STIM_LABEL = {
    'taste_sugar': 'Sugar on the tongue',
    'taste_water': 'Water on the tongue',
    'touch': 'Touch on the antenna',
    'smell': 'Smell of vinegar',
    'vision': 'Light on the eyes',
    'ocelli': 'Light on the simple eyes',
    'all_senses': 'All senses at once',
}
STIMS = list(STIM_LABEL)
RATE_HZ = 100.0


def stim_vectors(fb, z):
    """Dict name -> (N,) Poisson rate vector. fb = FlyBrain, z = work/neurons.npz."""
    N = fb.N
    ct, cc, sc = z['cell_type'], z['cell_class'], z['super_class']

    def vec(sel):
        s = np.zeros(N, dtype=np.float32)
        s[fb.idx(sel) if isinstance(sel, list) else sel] = RATE_HZ
        return s

    v = {
        'taste_sugar': vec(S.SUGAR_R),                                   # Shiu et al. Fig 1
        'taste_water': vec(S.WATER),                                     # Shiu et al. Fig 4
        'touch': vec(S.JON_ALL),                                         # Shiu et al. Fig 5 (Johnston's organ)
        'smell': vec(np.isin(ct, ['ORN_DM1', 'ORN_DM4', 'ORN_VM2'])),    # vinegar glomeruli (Semmelhack & Wang 2009)
        'vision': vec((sc == 'sensory') & (cc == 'visual')),             # photoreceptors R1-6, R7, R8
        'ocelli': vec(cc == 'ocellar'),
    }
    v['all_senses'] = np.maximum.reduce([v['taste_sugar'], v['touch'], v['smell'], v['vision']])
    return v
