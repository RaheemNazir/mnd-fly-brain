"""The rule that links the simulated brain to the simulated body. Kept in one small file so it
is easy to read and to change. It is a rule WE SET, not measured biology: the wiring map ends
at the neck, and the leg circuits below it are not part of the brain model.

  walking strength of one side (0 to 1)
      = spikes still leaving the brain through that side's descending neurons
        / the same count in the healthy brain,            averaged over 100 ms

  proboscis (mouthpart) extension (0 to 1)
      = firing of the feeding motor neuron MN9 / its firing in the healthy brain, averaged over 100 ms

Nothing flows back from the body to the brain.
"""
import numpy as np

FRAME_MS = 20.0          # the brain output is counted in 20 ms frames
SMOOTH_FRAMES = 5        # 5 x 20 ms = 100 ms


def strength(counts, healthy_mean, smooth_frames=SMOOTH_FRAMES):
    """counts: spikes per 20 ms frame. Returns the 0..1 strength per frame."""
    c = np.asarray(counts, dtype=float)
    k = np.ones(smooth_frames) / smooth_frames
    sm = np.convolve(np.pad(c, (smooth_frames - 1, 0), mode='edge'), k, mode='valid')
    return np.clip(sm / float(healthy_mean), 0.0, 1.0)
