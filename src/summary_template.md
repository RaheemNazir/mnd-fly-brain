# What breaks first when a brain is damaged?

**A whole-brain fruit fly simulation with four simulated damage patterns. Results summary, 31 December 2026.**

> {DISCLAIMER}

Throughout this document, names such as "Parkinson's-type" are labels for a **simulated damage pattern**, meaning
which neurons or connections were switched off or weakened. They are not simulations of the diseases themselves.

## The short version

The complete wiring map of an adult fruit fly brain (138,639 neurons, 15 million connections) was run as a spiking
simulation, using the published model of Shiu et al. (2024). The same seven sensory stimuli were given to a healthy
brain and to brains with four damage patterns, each at ten damage levels, in 3,010 simulated one-second trials.

1. **MND-type damage (output neurons silenced): the signal is still there, but it cannot get out.** With every
   output neuron silenced, activity inside the brain was still 99% of healthy and a reader looking inside the brain
   could still tell all seven stimuli apart 100% of the time. Reading from the output neurons, accuracy fell to 57%
   at 50% damage and to chance at 90%.
2. **Epilepsy-type damage (inhibitory neurons silenced): runaway activity, with a tipping point.** Activity rose
   gently up to about 80% damage and then exploded. At 90% damage a touch or a taste set off 50 to 240 times the
   healthy activity. Different stimuli then drove the brain into the same state, so they could no longer be told
   apart (read-out 57% at full damage).
3. **Alzheimer's-type damage (connections weakened, spreading from the memory centre): quieter first, confused
   later.** Parts of the mushroom body (the fly's memory centre) and the fan-shaped body lost half their activity
   at only 20% damage. Signals became weaker well before they became scrambled. Vision was the last sense affected.
4. **Parkinson's-type damage (dopamine neurons silenced): very little changed, and that is an honest limit of the
   model.** Activity fell by up to 21% and the fan-shaped body (a navigation centre) lost half its activity at 60%
   damage, but the output stayed 100% readable at every level. This model treats dopamine as an ordinary fast
   signal. Its real job, slowly adjusting other circuits, is not in the model, so this result should not be read as
   "dopamine loss is harmless".
5. **Where the damage is matters more than how much.** Silencing the 1,409 output neurons (1% of the brain) wiped
   out the read-out. Silencing 1,409 random neurons left the read-out at 100% and activity at 97%. Silencing 18,222 inhibitory neurons
   caused runaway activity. Silencing 18,222 random neurons made the brain quieter.

![Read-out accuracy](plots/readout_accuracy.png)

## What was tested

**The model.** FlyWire wiring map version 783 with the leaky integrate-and-fire model of Shiu et al. (2024). Each
neuron adds up its inputs and fires when it crosses a threshold. Connection strength is the number of synapses,
and its sign (exciting or inhibiting) comes from the predicted neurotransmitter. All parameters are the published
ones. Nothing was tuned for this project.

**The stimuli.** Seven inputs, each given as 100 spikes per second to the relevant sensory neurons for one second:
sugar taste, water taste, touch on the antenna, smell (three odour receptor types), vision (photoreceptors),
the ocelli (the three simple eyes on top of the head), and all senses together.

**The four simulated damage patterns.** Damage level runs from 0% to 100% in steps of 10%.

| Label | What is done in the model | Neurons involved | At 100% |
|---|---|---|---|
| Parkinson's-type | Silence neurons predicted to use dopamine | 675 (0.5% of the brain) | All 675 silent |
| Epilepsy-type | Silence neurons predicted to use GABA, the main inhibitory transmitter | 18,222 (13.1%) | All 18,222 silent |
| Alzheimer's-type | Weaken connections by 10% per stage, starting at the mushroom body and spreading outward along the wiring | Starts at 5,177 Kenyon cells, reaches all neurons | Mushroom body connections at 0%, average connection at 43% of full strength |
| MND-type | Silence descending neurons and motor neurons (the brain's output) | 1,409 (1.0%) | All 1,409 silent |

At a damage level below 100%, a random share of the population is silenced (30% damage means 30% of those neurons),
and each higher level adds to the previous one. Every level was run with 5 different random choices.

**The populations.** Neuron identity lists are saved in `data/populations/`. Counts found: 868 neurons predicted
to use dopamine (675 after leaving out sensory neurons; 330 of the 331 dopamine neurons named by FlyWire
annotators are among them), 19,029 predicted to use GABA (18,222 after leaving out sensory neurons),
5,177 Kenyon cells in the mushroom body, and 1,299 descending plus 110 motor neurons.

**Controls.** For every pattern, a matched random version was run: the same number of neurons silenced, chosen at
random from the whole brain, or (for the Alzheimer's-type pattern) the same weakening values shuffled across
neurons. This shows whether an effect comes from the pattern or just from the amount of damage. The idea is
borrowed from the StrokeSim project, which compares each simulated stroke with random lesions of the same size.

**Size of the experiment.** 210 healthy trials (30 per stimulus) plus 8 conditions (4 patterns and 4 controls)
at 10 levels, 5 runs and 7 stimuli each: 3,010 one-second trials in total. Every number in this document comes
from those runs. Nothing was estimated or filled in.

## How the accuracy was checked

Four checks, modelled on how StrokeSim validates its simulations.

**1. The simulator itself.** The original model runs in Brian2, which took 85 to 191 seconds per trial on this
machine. That is too slow for 3,010 trials, so the same equations were rewritten to run on the graphics card
(about one second per trial). The rewrite was then tested against the original:

{VALIDATION}

On a small test network with the same random input, the two produce exactly the same spikes. On the whole brain
they use different random numbers, so they are compared statistically. The feeding motor neuron MN9 fired at
65 Hz in Brian2 (3 trials) and 61.5 Hz in the GPU version (16 trials); trial-to-trial spread is about 5 Hz,
so these agree. With the feeding neuron CB0246 silenced, Brian2 gave 64.0 Hz here; StrokeSim reports 64.6 Hz
for the same test. In the last row the two differ by 14% in total spikes. That case is a runaway whose start
time varies a lot from run to run (see the sd), and only one Brian2 run was affordable, so it is the weakest
of the checks.

![Model check](plots/engine_validation.png)

**2. Known behaviour.** The model reproduces the published result that more sugar gives more drive to the
feeding motor neuron (right panel above).

**3. Read-out accuracy.** A simple decoder (nearest average pattern) was trained on half of the healthy trials
to guess which of the seven stimuli was given, using only the 1,409 neurons that leave the brain. On the other
half of the healthy trials it was 100% correct. It was then given every damaged trial. Chance is 14%. Each
accuracy figure for a damaged brain is based on 35 trials, so one trial is about 3 percentage points.

**4. Matched random controls**, as described above.

## Results

### Read-out accuracy from the output neurons

"random" is the matched control: the same amount of damage placed at random.

{ACC}

### Whole-brain activity, all senses stimulated

Spikes per second in all neurons except the stimulated sensory neurons, relative to the healthy brain.

{ACT_ALL}

### Whole-brain activity, typical value across the seven stimuli

The geometric mean of the seven per-stimulus ratios, so each sense counts equally.

{ACT_GEO}

![Network activity](plots/network_activity.png)

![Response by stimulus](plots/response_by_stimulus.png)

### Is the signal lost, or just unable to get out?

The same decoding test, run four ways: reading the output neurons or 12,211 neurons inside the brain (central neurons that are active in the healthy brain), with a strict
reader (tuned to the healthy brain, sensitive to strength) or a reader that only looks at the pattern.

{READERS}

![Inside versus output](plots/readout_inside_vs_output.png)

What this shows:

- **MND-type:** inside the brain nothing is lost at any level. The loss is only at the exit. Up to 90% damage the
  surviving output neurons still carry the right pattern (86% for a pattern-only reader), just much more faintly.
- **Alzheimer's-type:** the strict reader fails at 50% damage, but the pattern-only reader is still 100% correct
  there. The errors at 50% were strong stimuli being mistaken for weak ones (sugar read as water, smell read as
  touch). So the signal fades first. Real scrambling comes later, from about 60% to 70% damage.
- **Epilepsy-type:** both readers fail, at the output from about 70% to 80% damage and inside the brain from 90%.
  This is real confusion: at full damage sugar, water and touch were all read as "all senses", because each one
  set off the same brain-wide runaway state.
- **Parkinson's-type:** 100% everywhere.

### The order in which brain regions fail

A region "fails" when its activity drops below half of healthy, or rises above three times healthy (that is,
gains more than 200%), or when a region that is silent in the healthy brain becomes active. All senses stimulated.
34 of the 43 regions are active in the healthy brain.

{ORDER}

![Parkinson's-type by region](plots/activity_by_region_dopamine.png)

![Epilepsy-type by region](plots/activity_by_region_gaba.png)

![Alzheimer's-type by region](plots/activity_by_region_synapse.png)

![MND-type by region](plots/activity_by_region_motor.png)

### Notes on each pattern

**Parkinson's-type.** The response to smell fell the most (to 76% of healthy at full damage). Taste, touch and
vision stayed within 6% of healthy. Only two regions ever lost half their activity: the fan-shaped body at 60%
damage and the stalk of the mushroom body at 90%. The matched random control changed nothing (activity 97% to
100%, no region failing). The feeding motor neuron was unaffected. This is the "no dramatic difference" case and
is reported as such.

**Epilepsy-type.** The first region to overshoot was the flange, at 20% damage. Activity then spread: by full
damage 21 of the 34 active regions were above three times healthy, and 6 of the 9 normally silent regions had
woken up, including the central navigation structures (ellipsoid body, protocerebral bridge, noduli). The size
of the effect depended on the stimulus. Small inputs that normally stay local (sugar, water, touch) grew by 159,
559 and 332 times at full damage. Smell, which already drives a large part of this model brain, grew 2.8 times.
Vision barely changed (0.93 times). The tipping point also depended on the stimulus: the response to touch started to run away
from 60% damage (3 times healthy, then 9, 21 and 192 times at 90%), while taste tipped only between 80% and 90%. The matched control went the other way: activity fell to 66% of healthy.
The feeding motor neuron fired at about twice its healthy rate and the grooming neurons at up to 9 times.

![Epilepsy-type runaway](plots/epilepsy_type_runaway.png)

**Alzheimer's-type.** The regions failed roughly in the order the weakening reached them: the mushroom body lobes
and fan-shaped body at 20% to 30%, most of the central brain by 40%, smell and touch centres at 60% to 70%. The
early visual regions (lamina and medulla) never lost half their activity, because they are the furthest from the
mushroom body in the wiring. The feeding motor neuron stopped responding to sugar at 50% damage. Against the
matched control (same weakening, placed at random): the spreading pattern was worse in the middle range (activity
38% against 64% at 50% damage; read-out 54% against 83%), and regions failed one to three levels earlier. Both
ended at chance at full damage. So the spread from the memory centre matters, but total weakening matters too.

**MND-type.** Inside the brain almost nothing changed when all senses were stimulated (99% of healthy). Responses
to the small stimuli did shrink (touch 67%, sugar 75%, water 66%, ocelli 52% at full damage), because for those
stimuli the output neurons are a large part of the response. Three regions lost half their activity: the antennal
mechanosensory and motor centre (20%), the flange (60%) and the ocellar ganglion (90%).

![Behaviour readouts](plots/behaviour_readouts.png)

### Does it hold up when the model's settings change?

{ROBUSTNESS}
{ROBUSTNESS_NOTE}

## Honest caveats

1. **A fly is not a person.** This is insect wiring. The damage patterns borrow the names of human conditions only
   to say which kind of cell or connection is affected. Nothing here predicts symptoms, timing or treatment.
2. **The neurons are very simple.** Each neuron is a single point that adds up input and fires. There is no cell
   shape, no adaptation, no learning, no gap junctions, and no slow chemical signalling.
3. **Dopamine is modelled wrongly for this purpose.** In the model dopamine neurons simply excite their targets
   quickly. In real brains dopamine mostly adjusts how other circuits behave over time. The Parkinson's-type
   result therefore says little about real dopamine loss. It only shows that removing 675 neurons of this kind
   does not disrupt fast signal flow.
4. **Transmitter types are predictions.** They come from a machine-learning classifier applied to electron
   microscope images (Eckstein et al. 2024), which is accurate but not perfect. Sensory neurons were left out of the
   dopamine and GABA populations because the predictions are least reliable there (for example, photoreceptors use
   histamine, which the classifier cannot output).
5. **The "spread" in the Alzheimer's-type pattern is a design choice.** Neurons were ranked by how closely they are
   wired to the mushroom body (a random-walk measure), and weakening reaches them in that order. Real spread of
   damage follows biology that is not modelled here. A different starting point or rule would give a different order.
6. **Silencing is all or nothing.** Real cells degrade gradually and the rest of the brain compensates. There is no
   compensation, repair or rewiring in this model.
7. **The smell response is exaggerated.** In this model any odour input sets off a large all-or-none response
   (about 8,500 neurons). This is a known property of the model. It means "all senses" and "smell" results are
   dominated by that response, which is why per-stimulus results are also reported.
8. **"Runaway activity" is not a seizure.** It is a rise in firing in a model with no fatigue or recovery, so
   it never stops by itself and has no rhythm. It shows loss of control over activity, nothing more.
9. **The read-out is a simple decoder, not behaviour.** Accuracy measures whether the output neurons still carry
   enough information to tell seven stimuli apart. It is not a measure of what a fly would do. For the MND-type
   pattern the decoder reads exactly the neurons being silenced, so its fall is expected by design; the informative
   part is that the inside of the brain stays intact.
10. **Region thresholds are fixed lines.** "Lost half" and "three times healthy" are arbitrary cut-offs, and regions
    with almost no healthy activity (under 20 spikes per second) were not scored for loss.
11. **Short trials and modest repeats.** Each trial is one second. Each damaged condition has 5 runs per stimulus.
    Small differences between neighbouring damage levels are within noise.
12. **The sweep used a rewritten simulator.** It matched the original exactly on a test network and closely on
    the whole brain, but the whole-brain checks are statistical and one of them (runaway activity) rested on a
    single reference run.
13. **Brain only.** The wiring map covers the brain, not the nerve cord or body. "Motor neurons" here are the 110
    whose cell bodies are in the brain, plus the descending neurons that carry commands to the body.

## Changes from the original plan

- **Simulator:** Brian2 was used for the baseline and for reference runs. The damage sweep used a GPU rewrite of
  the same model, checked against Brian2, because Brian2 would have needed more than 100 hours. This made the full
  11 damage levels (0% to 100% in steps of 10%) possible, so the fallback to 5 levels was not needed.
- **Accuracy measures** were added at your request, following StrokeSim: model check, read-out accuracy, matched
  random controls, and a repeat at other settings.
- **Alzheimer's-type spread:** the first version spread by number of connection steps from the mushroom body. That
  reached half the brain within two steps and was barely different from uniform weakening, so it was replaced by
  the graded closeness ranking described above.
- **Extra readers** (inside the brain, pattern only) were added after the first results, to separate "the signal is
  gone" from "the signal cannot get out".
- **Nothing was uploaded.** Everything is local. Nothing was pushed to GitHub.

## What is in this folder

| Path | Contents |
|---|---|
| `summary.md`, `summary.pdf` | This document |
| `video/` | `fly_brain_damage_16x9.mp4` and `fly_brain_damage_4x5.mp4` (five brains side by side, damage rising over time), a short GIF and still images |
| `plots/` | All charts shown above |
| `data/activity_by_region.csv` | The main table: damage pattern, damage level, stimulus, brain region, activity ratio |
| `data/region_failure_order.csv` | For each pattern and stimulus, the level at which each region first failed |
| `data/network_activity.csv`, `network_activity_pooled.csv` | Whole-brain activity per pattern, level and stimulus |
| `data/decoding_accuracy.csv`, `decoding_accuracy_variants.csv` | Read-out accuracy, headline and the four-way comparison |
| `data/behaviour_readouts.csv`, `response_fidelity.csv`, `timecourse.csv`, `trials.csv` | Named neurons, similarity to healthy, activity over time, one row per trial |
| `data/spike_counts/` | Raw spike counts per neuron for every pattern, level and stimulus |
| `data/populations/` | Neuron ID lists for every population |
| `data/engine_validation.csv`, `validation_sugar_dose_response.csv` | Simulator checks |
| `data/robustness_w0.25/`, `data/robustness_w0.30/` | The repeat at weaker and stronger connection strength |

## Sources

- Shiu, P. K. et al. (2024). A Drosophila computational brain model reveals sensorimotor processing. Nature 634.
- Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. Nature 634. (FlyWire)
- Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of Drosophila. Nature 634.
- Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster. Cell 187.
- StrokeSim, github.com/UditAkhourii/StrokeSim (validation approach).
