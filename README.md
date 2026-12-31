# Motor neuron disease: its damage pattern, simulated in a fruit fly's brain

**What happens when a brain keeps working, but can no longer reach its body?**

![The half-silenced brain, still firing](results/video/mnd_thumbnail_16x9.png)

This project runs the complete wiring map of a fruit fly brain (138,639 neurons, 15 million
connections) as a simulation, silences the 1% of neurons that carry orders out of the brain a
little more at each step, and measures what happens inside the brain, at its output, and in a
simulated fly body connected to it.

> This is a computational model using insect neural wiring. It demonstrates how different damage
> patterns affect network function. It is not a clinical tool and does not make claims about human
> disease progression.

"MND-type damage" in this project is the name of a simulated damage pattern (output neurons
silenced). It is not a simulation of a disease.

## What it found

| | Healthy | 50% of output silenced | 100% of output silenced |
|---|---|---|---|
| Brain activity (share of healthy) | 100% | 100% | 99% |
| Stimulus read correctly from inside the brain | 100% | 100% | 100% |
| Stimulus read correctly from the output neurons | 100% | 57% | 14% (guessing) |
| Signal reaching the legs (left / right) | 100% / 100% | 41% / 50% | 0% / 0% |
| Walking speed of the simulated fly | 13.8 mm/s | 6.4 mm/s | 0.1 mm/s |

Silencing the same number of randomly chosen neurons (1,409) changed none of these: read-out
stayed at 100% and activity at 97%. Where the damage falls matters, not how much.

## Where to start

| You want | Open |
|---|---|
| The film (2 min 46 s, narrated) | `results/video/mnd_film_16x9.mp4` or `mnd_film_4x5.mp4` |
| The interactive write-up | https://raheemnazir.github.io/mnd-fly-brain/ (or run `python site/serve.py` and open http://127.0.0.1:8765) |
| The numbers | `results/data/` (start with `decoding_accuracy_variants.csv`, `body_walk_summary.csv`) |
| The longer report, including three other damage patterns | `results/summary.pdf` |
| The rule that links brain to body | `src/drive_rule.py` |

## What is where

| Folder | Contents |
|---|---|
| `site/` | The website: one page, its data file and its clips. No outside requests. `serve.py` runs it locally |
| `results/video/` | The narrated film (16:9 and 4:5), its cover images, and the earlier four-pattern comparison videos |
| `results/data/` | Every result table as CSV, including spike counts per neuron |
| `results/plots/` | Charts from the four-pattern study |
| `results/summary.md`, `summary.pdf` | The four-pattern report: method, results and caveats |
| `src/` | All code |
| `external/`, `data/`, `work/` | Downloaded model and data, and intermediate files (not in this repository) |

## Limits you should know

- It is a fly, not a person. Nothing here describes a human disease.
- The brain model is simple: identical settings for every neuron, no learning, no background
  activity, no chemical modulation, no repair.
- The wiring map stops at the neck. The link from brain to legs is a simple rule set for this
  project, based on the brain's activity (`src/drive_rule.py`, explained in detail below). It shows
  what the lost signal could mean for a body. It is not a measurement of leg-control biology.
- Nothing flows back from the body to the brain.
- The film and the body clips show one random damage order. The tables average five.
- This map version contains one MN9 feeding motor neuron, so the sugar test is all or nothing
  for a single damage order.
- The narrator is a computer-generated voice. The background sound is made from the simulated spike
  counts. Both were checked by their levels and timings, not by ear, when they were made.
- The name: the project silences the kind of cells that motor neuron disease damages. It does not
  model the disease, how it starts, or how it progresses.

## How the brain drives the body: the rule in detail

The short version: each side's legs step as strongly as the signal that still leaves the brain on that
side. This section is for readers who want the detail behind that sentence.

**1. What is counted in the brain** (`src/make_body_drive.py`)

- All senses are switched on. For each damage level the brain model runs for 1.2 simulated seconds.
- The spikes of the descending neurons are counted, left side and right side separately, in 20 ms
  frames. Descending neurons are the cells whose axons run down the neck towards the leg circuits.
- A healthy brain runs alongside with the same senses, as the reference.
- For feeding, the spikes of the feeding motor neuron MN9 are counted in the same way.

**2. The rule** (`src/drive_rule.py`, about ten lines)

```
walking strength of one side (0 to 1)
    = spikes still leaving the brain through that side's descending neurons
      / the same count in the healthy brain,      averaged over 100 ms

mouthpart extension (0 to 1)
    = firing of the feeding motor neuron MN9
      / its firing in the healthy brain,          averaged over 100 ms
```

**3. What the body does with those numbers** (`src/fly_body.py`)

- The body is NeuroMechFly in MuJoCo physics, with the walking controller that ships with flygym,
  used unchanged.
- Six oscillators, one per leg, keep a fixed rhythm of 12 steps per second in a tripod pattern.
  Each leg replays a step recorded from a real fly.
- The walking strength sets the size of that step, never its rhythm. Strength 1 gives full-size
  steps, 0.5 gives half-size steps, and 0 leaves the fly standing still.
- Left and right are set separately. When one side gets a weaker signal, its steps are smaller and
  the fly curves towards that side. This is why the damaged fly drifts off course before it stops.

Measured walking speed for equal strength on both sides:

| Strength | 0 | 0.1 | 0.25 | 0.4 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|---|
| Speed (mm/s) | 0.0 | 0.7 | 3.2 | 5.6 | 7.2 | 11.1 | 14.4 |

**4. Why a rule is needed at all**

The wiring map covers the brain and stops at the neck. The leg circuits below it are not in the
model, so something has to stand in for them. We chose the simplest link we could defend: more
signal out, bigger steps. The rule is ours, and a different rule would give a different walk. It
is one small file, so change it and watch what the fly does.

## How to run it again

Needs Python 3.12, an NVIDIA GPU (8 GB is enough), and about 12 GB of disk for the downloads.

```
python -m venv .venv
.venv/Scripts/pip install brian2 torch numpy pandas pyarrow matplotlib pillow scipy imageio-ffmpeg markdown flygym
```

Downloads (all public):
- `external/Drosophila_brain_model`: the Shiu et al. model, github.com/philshiu/Drosophila_brain_model
- `data/annotations/neuron_annotations.tsv`: FlyWire annotations (Schlegel et al. 2024), github.com/flyconnectome/flywire_annotations
- `data/zenodo/`: FlyWire v783 connection tables with transmitter predictions (Zenodo record 10676866)
- `data/synapses/flywire_synapses_783.feather`: synapse positions, used only for the 3D picture

Run each step as `.venv/Scripts/python.exe src/<name>.py` from this folder, in this order.

| Step | Script | What it does |
|---|---|---|
| 1 | `brian_reference.py`, `validate_engine.py` | Runs the original Brian2 model and checks the fast GPU version against it |
| 2 | `build_populations.py` | Finds the neuron populations and saves their IDs |
| 3 | `run_sweep.py` | Runs all damage simulations (3,010 one-second trials; `--patterns motor rand_motor` for this pattern only) |
| 4 | `analyze.py`, `make_plots.py` | Builds the result tables and charts |
| 5 | `make_video_data.py`, `make_control_data.py`, `build_pointcloud.py` | Spikes and 3D points for the pictures |
| 6 | `make_body_drive.py` | Runs the brain for the walking and sugar tests at every damage level |
| 7 | `make_body_clips.py` | Runs the fly body in physics (`fly_body.py`) from the brain output |
| 8 | `make_narration.py` (in its own environment, see the top of that file) | Records the narrator's lines from `narration_script.py` with an offline computer voice |
| 9 | `make_mnd_film.py`, then `--layout portrait`, then `--env`, then `--thumb` | Renders the film in both shapes, the timing data for the sound, and the cover image |
| 9 | `make_sound.py` | Mixes the narration with a background sound made from the spike counts and adds it to the films |
| 10 | `make_site.py` | Writes the website's data file and cuts its clips from the film |

`make_video.py`, `make_summary.py` and `make_pdf.py` rebuild the earlier four-pattern video and report.

Note for Windows: `fly_body.py` and `make_body_clips.py` must not import torch. On the machine
this was built on, MuJoCo fails to load if torch is imported first in the same process.

## Credits

- Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. Nature. (FlyWire)
- Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of Drosophila. Nature.
- Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images. Cell.
- Shiu, P. K. et al. (2024). A Drosophila computational brain model reveals sensorimotor processing. Nature.
- Lobato-Rios, V. et al. (2022). NeuroMechFly, a neuromechanical model of adult Drosophila melanogaster. Nature Methods.
- Wang-Chen, S. et al. (2024). NeuroMechFly v2: simulating embodied sensorimotor control in adult Drosophila. Nature Methods.
- StrokeSim (github.com/UditAkhourii/StrokeSim) for the idea of size-matched random lesions as controls.

- Narration voice: Kokoro (open text-to-speech model, Apache 2.0), run with kokoro-onnx.

Licences and data terms are in `NOTICE`. Code: Apache 2.0.

Abdul Raheem Nazir, December 2026.
