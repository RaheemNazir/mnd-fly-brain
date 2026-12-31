"""
fly_body.py : the NeuroMechFly BODY walking in MuJoCo physics, driven by three numbers.

What this file does
-------------------
It builds the NeuroMechFly body model (package `flygym` 2.1.1) on flat ground, lets the
walking controller that ships with flygym move the legs, and renders a video.

Three numbers are supplied from outside, over time:
    left drive  (0..1)   how strongly the three LEFT legs step
    right drive (0..1)   how strongly the three RIGHT legs step
    proboscis   (0..1)   how far the mouthpart is extended

Nothing in this file knows where those numbers come from.

IMPORTANT: this file must never import torch (and so must not import the other src
modules). On this machine `mujoco` fails to load if torch was imported first.

How the drive numbers change the stepping (read this before describing it to anyone)
------------------------------------------------------------------------------------
The controller is flygym's own `HybridTurningController`
(flygym_demo/complex_terrain/turning_controller.py), used unchanged:

  * Six oscillators, one per leg, tick round at a FIXED 12 cycles per second in a tripod
    pattern. The drive does NOT change this rhythm.
  * Each leg replays one recorded real-fly step (flygym's `PreprogrammedSteps`). The
    oscillator's phase says where in the step the leg is; the oscillator's AMPLITUDE says
    how big the step is:
        joint angle = standing pose + amplitude * (recorded step pose - standing pose)
  * drive sets the target amplitude: left drive for the 3 left legs, right drive for the
    3 right legs. The amplitude moves towards its target with a 50 ms time constant
    (flygym's default convergence rate of 20 per second).

  * The controller also has two built-in reflexes (lift a leg that hangs too low, lift a
    leg that bumps into something). They are left switched on; on flat ground they do
    very little.
  * Each foot grips the ground while it is in the stance half of its cycle and lets go
    while it swings. That timing follows the fixed rhythm too, not the drive.

So: drive 1 = full-size recorded steps, drive 0.5 = the same rhythm with half-size leg
movements, drive 0 = the legs hold the standing pose and the fly stands still.
Drive changes step SIZE only, never step FREQUENCY. Unequal left and right drive gives
unequal step sizes, so the fly curves towards its weaker side.

Measured on this machine (2 simulated seconds each, both sides equal, speed after 0.5 s):
    drive 0 -> 0.0 mm/s   0.1 -> 0.7   0.25 -> 3.2   0.4 -> 5.6   0.5 -> 7.2
    0.75 -> 11.1          1.0 -> 14.4 mm/s
That is close to a straight line, except that very small steps (drive about 0.1) barely
move the fly. Drive (0.4, 0.25) gave 4.5 mm/s while turning right at about 26 degrees/s;
drive (1, 0.5) turned right at about 90 degrees/s.

The proboscis number is a straight line between two poses of two mouthpart hinges. The
"extended" angles were picked by eye for this project. They are not measured data.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d

from flygym.anatomy import (
    AnatomicalJoint,
    AxesSet,
    AxisOrder,
    JointPreset,
    PASSIVE_TARSAL_LINKS,
    Skeleton,
)
from flygym.compose import ActuatorType, FlatGroundWorld, KinematicPosePreset, NeuroMechFly
from flygym.rendering import update_render_geometry
from flygym.simulation import Simulation
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridControllerObservation,
    HybridTurningController,
    PreprogrammedSteps,
    make_tripod_cpg_network,
)

# --------------------------------------------------------------------------------------
# Constants you may want to quote or change
# --------------------------------------------------------------------------------------

CTRL_HZ = 100
"""Sampling rate of the drive_lr and proboscis arrays, in samples per SIMULATED second.
Row i applies at simulated time i / CTRL_HZ. Values between rows are joined by straight
lines. A clip of T rows lasts T / CTRL_HZ simulated seconds."""

PHYSICS_DT = 1e-4
"""Physics time step in seconds (flygym's default for this body: 10,000 steps per
simulated second). The walking controller is updated on every physics step."""

SETTLE_S = 0.1
"""Simulated seconds run BEFORE the clip starts, not recorded. The fly is dropped from
0.8 mm onto the ground and stands with zero drive, so every clip starts from a standing
fly whose thorax is at about x = 0.6, y = 0 mm, facing +x."""

STEP_FREQUENCY_HZ = 12.0
"""Stepping rhythm of the bundled controller (its default). Not changed by the drive."""

# Proboscis: joint angles (radians) at proboscis = 1. At proboscis = 0 both are 0, which is
# the folded-away pose the body model is built in. Picked by eye, not from data.
ROSTRUM_EXTENDED_RAD = -1.0  # hinge head -> rostrum, pitch: swings the base down and forward
HAUSTELLUM_EXTENDED_RAD = 1.5  # hinge rostrum -> haustellum, pitch: unfolds the tip downwards

# Body build numbers copied from flygym_demo.complex_terrain.common.make_locomotion_fly
# (the settings the bundled walking controllers were tuned with).
JOINT_STIFFNESS = 0.05
JOINT_DAMPING = 0.06
PASSIVE_TARSUS_STIFFNESS = 7.5
PASSIVE_TARSUS_DAMPING = 1e-2
ACTUATOR_GAIN = 45.0
ACTUATOR_FORCERANGE = (-65.0, 65.0)
ADHESION_GAIN = 40.0
SPAWN_POSITION_MM = (0.0, 0.0, 0.8)

# Look of the picture. All of these can be changed freely; none affects the physics.
BACKGROUND_RGB = (0.0, 0.0, 0.0)  # sky colour
GROUND_RGB_A = (0.030, 0.032, 0.038)  # the two colours of the ground checker. Keep a
GROUND_RGB_B = (0.075, 0.080, 0.092)  # little contrast or the walking is hard to see.
GROUND_SQUARE_MM = 1.0  # side of one checker square
GROUND_REFLECTANCE = 0.12  # faint mirror image of the fly on the ground (0 = none)
FOG_START_MM, FOG_END_MM = 12.0, 45.0  # ground fades to the background colour with distance
HEADLIGHT_AMBIENT = 0.35  # light that comes from the camera
HEADLIGHT_DIFFUSE = 0.75
HEADLIGHT_SPECULAR = 0.25
SUGAR_RGBA = (1.0, 0.58, 0.08, 1.0)  # amber drop
SUGAR_GLOW = 0.3  # 0 = lit only by the scene light, 1 = fully self-lit
SUGAR_RADIUS_MM = 0.22
SUGAR_HEIGHT_MM = 0.10
ANTIALIAS_SAMPLES = 8

CAMERAS = {
    # azimuth: 90 = looking at the fly's right side with its head pointing right (for a
    #   fly facing +x); larger = camera moves round towards the fly's front.
    # elevation: negative = looking down. distance: mm from the aim point.
    # lookat_z: height above the ground that the camera aims at, mm.
    # ahead_mm: aim this far in front of the thorax (negative = behind it).
    # follow_heading: False = the viewing direction is fixed in the world, so a fly that
    #   turns is seen turning. True = the camera swings round with the fly's (smoothed)
    #   heading, so the fly is always seen from the same side and the ground turns instead.
    "side": dict(azimuth=125.0, elevation=-14.0, distance=7.5, lookat_z=0.75, ahead_mm=0.0,
                 follow_heading=False),
    "top": dict(azimuth=90.0, elevation=-90.0, distance=13.0, lookat_z=0.0, ahead_mm=0.0,
                follow_heading=False),
}
CAMERA_FOVY_DEG = 30.0
CAMERA_SMOOTH_S = 0.06  # the camera follows a smoothed path so the picture does not shake
VIDEO_CRF = 16  # H.264 quality, lower = better and bigger

FLY_NAME = "nmf"


# --------------------------------------------------------------------------------------
# Building the body and the world
# --------------------------------------------------------------------------------------


def _build_fly():
    """NeuroMechFly with the usual 42 driven leg hinges plus 2 proboscis hinges.

    Same recipe as flygym's `make_locomotion_fly`, with one addition: that helper gives
    joints to the legs only, so the head and mouthparts are rigid. Here two extra hinges
    are added so the proboscis can move:
        head -> rostrum      (pitch)
        rostrum -> haustellum (pitch)
    The neck (thorax -> head) is listed with no axes, i.e. it stays rigid. It is only
    listed because flygym needs the joint list to form one connected tree.
    """
    axis_order = AxisOrder.YAW_PITCH_ROLL
    neutral_pose = KinematicPosePreset.NEUTRAL.get_pose_by_axis_order(axis_order)

    joints = JointPreset.LEGS_ONLY.to_joint_list() + [
        AnatomicalJoint("c_thorax", "c_head", AxesSet([])),
        AnatomicalJoint("c_head", "c_rostrum", AxesSet(["pitch"])),
        AnatomicalJoint("c_rostrum", "c_haustellum", AxesSet(["pitch"])),
    ]
    skeleton = Skeleton(axis_order=axis_order, anatomical_joints=joints)

    fly = NeuroMechFly(name=FLY_NAME)
    mj_joints = fly.add_joints(
        skeleton, neutral_pose=neutral_pose, stiffness=JOINT_STIFFNESS, damping=JOINT_DAMPING
    )
    for dof, joint in mj_joints.items():
        if dof.child.link in PASSIVE_TARSAL_LINKS:  # the floppy end segments of each foot
            joint.stiffness[0] = PASSIVE_TARSUS_STIFFNESS
            joint.damping[0] = PASSIVE_TARSUS_DAMPING

    all_dofs = list(skeleton.iter_jointdofs())
    leg_dofs = [
        d for d in all_dofs if d.child.is_leg() and d.child.link not in PASSIVE_TARSAL_LINKS
    ]
    proboscis_dofs = [d for d in all_dofs if d.child.is_proboscis()]
    fly.add_actuators(
        leg_dofs + proboscis_dofs,
        ActuatorType.POSITION,
        neutral_input=neutral_pose,
        kp=ACTUATOR_GAIN,
        forcerange=ACTUATOR_FORCERANGE,
    )
    fly.add_leg_adhesion(gain=ADHESION_GAIN)
    fly.colorize()  # flygym's standard amber fly colours
    return fly, leg_dofs, proboscis_dofs


def _build_world(fly, sugar_xy, width, height):
    """Flat ground, restyled dark. Optional amber sugar drop (visual only, no physics)."""
    world = FlatGroundWorld()
    spec = world.mjcf_root

    # Sky and ground colours are baked into textures, so they are set before compiling.
    for tex in spec.textures:
        if tex.name == "skybox":
            tex.rgb1 = BACKGROUND_RGB
            tex.rgb2 = BACKGROUND_RGB
        elif tex.name == "checker":
            tex.rgb1 = GROUND_RGB_A
            tex.rgb2 = GROUND_RGB_B
    half_size_mm = float(world.ground_geom.size[0])
    repeats = half_size_mm / GROUND_SQUARE_MM  # one texture tile holds 2 x 2 squares
    for mat in spec.materials:
        if mat.name == "grid":
            mat.texrepeat = (repeats, repeats)
            mat.reflectance = GROUND_REFLECTANCE

    if sugar_xy is not None:
        spec.add_material(name="sugar", rgba=SUGAR_RGBA, emission=SUGAR_GLOW, specular=0.6, shininess=0.8)
        world.mjcf_root.worldbody.add_geom(
            name="sugar_drop",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            size=(SUGAR_RADIUS_MM, SUGAR_RADIUS_MM, SUGAR_HEIGHT_MM),
            pos=(float(sugar_xy[0]), float(sugar_xy[1]), 0.0),
            material="sugar",
            contype=0,  # touches nothing: the fly walks straight through it
            conaffinity=0,
        )

    world.add_fly(fly, SPAWN_POSITION_MM, Rotation3D("quat", (1, 0, 0, 0)))

    # Set after add_fly, because add_fly copies the fly's global settings over the world's.
    spec.visual.global_.offwidth = int(width)
    spec.visual.global_.offheight = int(height)
    spec.visual.quality.offsamples = ANTIALIAS_SAMPLES
    return world


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def _resample(values, t):
    """Value of a CTRL_HZ-sampled column at simulated time t (straight-line joins)."""
    pos = t * CTRL_HZ
    i = int(pos)
    if i >= len(values) - 1:
        return values[-1]
    frac = pos - i
    return values[i] * (1.0 - frac) + values[i + 1] * frac


def _open_ffmpeg(out_path, width, height, fps):
    """Start ffmpeg reading raw RGB frames from a pipe, writing H.264 yuv420p mp4."""
    import imageio_ffmpeg

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(VIDEO_CRF),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]  # fmt: skip
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# --------------------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------------------


def run_body(drive_lr, proboscis, out_path, sugar_xy=None, width=1280, height=720, fps=30,
             slowdown=1.0, camera='side', seed=0):
    """
    Simulate the fly body and write a video.

    drive_lr  : array (T, 2), left and right walking drive, each 0..1, sampled at CTRL_HZ
                (100 rows per simulated second). 1 = normal walking on that side, 0 = legs
                on that side hold still (fly stands). Values in between = proportionally
                SMALLER steps at the SAME rhythm (see the top of this file). Values outside
                0..1 are clipped. Unequal left/right makes the fly curve.
    proboscis : array (T,), 0..1, how far the proboscis is extended (0 = retracted).
    out_path  : path of the .mp4 to write (H.264, yuv420p). `<out_path stem>.npz` is
                written next to it.
    sugar_xy  : optional (x, y) in mm, world coordinates: draws a small amber drop on the
                ground there. Purely visual. The fly's thorax starts at about (0.6, 0),
                facing +x; the mouth is about 0.4 mm in front of the thorax point.
    width, height, fps : video size and frame rate (width and height must be even).
    slowdown  : slow-motion factor. 1.0 = real time, 2.0 = half speed. The video shows one
                frame every 1 / (fps * slowdown) simulated seconds. The legs step 12 times
                a simulated second, so real time at 30 fps looks jittery; 4 or more is smooth.
    camera    : 'side' (three-quarter side view that travels with the fly) or 'top'.
    seed      : sets the random starting phase of the six leg oscillators (flygym's default
                way of starting). The random start makes the fly swerve a few degrees in
                its first steps, differently for each seed. seed=None starts the legs
                already in the tripod pattern instead, which gives a straighter start.

    Returns the dict saved to the npz. One entry per video frame:
        t         simulated seconds
        xy        (n, 2) thorax position on the ground, mm
        heading   direction the fly points, radians, 0 = +x, positive = turned left
        drive     (n, 2) the left/right drive in force at that frame
        proboscis (n,) the proboscis value in force at that frame
    plus scalars fps, slowdown, ctrl_hz and sugar_xy ((nan, nan) if none).
    """
    drive_lr = np.clip(np.asarray(drive_lr, dtype=float), 0.0, 1.0)
    proboscis = np.clip(np.asarray(proboscis, dtype=float), 0.0, 1.0)
    if drive_lr.ndim != 2 or drive_lr.shape[1] != 2:
        raise ValueError("drive_lr must have shape (T, 2)")
    if proboscis.shape != (drive_lr.shape[0],):
        raise ValueError("proboscis must have shape (T,), same T as drive_lr")
    if camera not in CAMERAS:
        raise ValueError(f"camera must be one of {list(CAMERAS)}")
    if width % 2 or height % 2:
        raise ValueError("width and height must be even numbers (needed for yuv420p)")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- build ----------------------------------------------------------------------
    fly, leg_dofs, proboscis_dofs = _build_fly()
    world = _build_world(fly, sugar_xy, width, height)
    sim = Simulation(world, timestep=PHYSICS_DT)
    model, data = sim.mj_model, sim.mj_data

    # The bundled walking controller. It returns angles for the 42 leg hinges in the
    # order given by `output_dof_order`, plus an on/off grip flag for each of the 6 feet.
    cpg_network = make_tripod_cpg_network(
        PHYSICS_DT, intrinsic_frequency=STEP_FREQUENCY_HZ, seed=0 if seed is None else seed
    )
    if seed is None:
        # Start the six oscillators already in the tripod pattern (legs lf, lh, rm together,
        # legs lm, rf, rh half a cycle later) instead of at random phases.
        cpg_network.reset(
            init_phases=np.array([0, np.pi, 0, np.pi, 0, np.pi]), init_magnitudes=np.zeros(6)
        )
    controller = HybridTurningController(
        timestep=PHYSICS_DT,
        cpg_network=cpg_network,
        preprogrammed_steps=PreprogrammedSteps(),
        output_dof_order=leg_dofs,
    )

    # Our position actuators are ordered [42 leg hinges, rostrum, haustellum].
    n_leg = len(leg_dofs)
    targets = np.zeros(n_leg + len(proboscis_dofs))
    assert [d.name for d in proboscis_dofs] == [
        "c_head-c_rostrum-pitch",
        "c_rostrum-c_haustellum-pitch",
    ]
    # The thorax floats on a "free joint" named after the fly. Its 7 numbers in qpos are
    # the thorax position (x, y, z in mm) and orientation (quaternion w, x, y, z).
    free_joint_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, FLY_NAME)
    assert free_joint_id >= 0 and model.jnt_type[free_joint_id] == mj.mjtJoint.mjJNT_FREE
    root_adr = int(model.jnt_qposadr[free_joint_id])

    def control_step(drive_left, drive_right, proboscis_value):
        """One physics step under the given three numbers."""
        obs = HybridControllerObservation.from_sim(sim, FLY_NAME)
        # THE DRIVE MAPPING: the two drive numbers go straight in as the controller's
        # "descending signal" = target step amplitude for the left legs and right legs.
        action = controller.step(np.array([drive_left, drive_right]), obs)
        targets[:n_leg] = action.joint_angles
        # THE PROBOSCIS MAPPING: straight line from folded (0, 0) to the extended pose.
        targets[n_leg] = proboscis_value * ROSTRUM_EXTENDED_RAD
        targets[n_leg + 1] = proboscis_value * HAUSTELLUM_EXTENDED_RAD
        sim.set_actuator_inputs(FLY_NAME, ActuatorType.POSITION, targets)
        sim.set_leg_adhesion_states(FLY_NAME, action.adhesion_onoff.astype(float))
        sim.step()

    # ---- settle (not recorded) --------------------------------------------------------
    sim.forward()
    for _ in range(int(round(SETTLE_S / PHYSICS_DT))):
        control_step(0.0, 0.0, 0.0)

    # ---- simulate, keeping the body pose at each video frame -------------------------
    duration_s = drive_lr.shape[0] / CTRL_HZ
    frame_dt = 1.0 / (fps * slowdown)  # simulated seconds between video frames
    n_frames = max(1, int(np.floor(duration_s / frame_dt + 1e-9)))
    frame_steps = np.round(np.arange(n_frames) * frame_dt / PHYSICS_DT).astype(int)
    n_steps = int(frame_steps[-1]) + 1

    rec_qpos = np.zeros((n_frames, model.nq))
    rec = dict(
        t=np.zeros(n_frames),
        xy=np.zeros((n_frames, 2)),
        heading=np.zeros(n_frames),
        drive=np.zeros((n_frames, 2)),
        proboscis=np.zeros(n_frames),
    )
    wall_start = time.perf_counter()
    next_frame = 0
    for step in range(n_steps):
        t = step * PHYSICS_DT
        d_left = _resample(drive_lr[:, 0], t)
        d_right = _resample(drive_lr[:, 1], t)
        p = _resample(proboscis, t)
        if step == frame_steps[next_frame]:
            rec_qpos[next_frame] = data.qpos
            rec["t"][next_frame] = t
            rec["xy"][next_frame] = data.qpos[root_adr : root_adr + 2]
            # Heading = direction of the thorax's forward (x) axis on the ground plane.
            qw, qx, qy, qz = data.qpos[root_adr + 3 : root_adr + 7]
            rec["heading"][next_frame] = np.arctan2(
                2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)
            )
            rec["drive"][next_frame] = (d_left, d_right)
            rec["proboscis"][next_frame] = p
            next_frame += 1
            if next_frame == n_frames:
                break
        control_step(d_left, d_right, p)
    sim_wall_s = time.perf_counter() - wall_start
    rec["heading"] = np.unwrap(rec["heading"])

    # ---- render -----------------------------------------------------------------------
    # Look settings that live on the compiled model.
    model.vis.global_.fovy = CAMERA_FOVY_DEG
    model.vis.headlight.ambient[:] = HEADLIGHT_AMBIENT
    model.vis.headlight.diffuse[:] = HEADLIGHT_DIFFUSE
    model.vis.headlight.specular[:] = HEADLIGHT_SPECULAR
    model.vis.rgba.fog[:] = (*BACKGROUND_RGB, 1.0)
    model.vis.map.fogstart = FOG_START_MM  # in mm, because flygym pins the model extent to 1
    model.vis.map.fogend = FOG_END_MM

    cam_cfg = CAMERAS[camera]
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.elevation = cam_cfg["elevation"]
    cam.distance = cam_cfg["distance"]

    # The camera aims at a smoothed copy of the fly's path (smoothed both forwards and
    # backwards in time, so it does not lag), at a fixed height. By default its viewing
    # direction is fixed in the world: if the fly turns, you see it turn.
    sigma_frames = CAMERA_SMOOTH_S / frame_dt
    cam_xy = gaussian_filter1d(rec["xy"], sigma_frames, axis=0, mode="nearest")
    cam_heading = gaussian_filter1d(rec["heading"], sigma_frames, mode="nearest")
    cam_xy = cam_xy + cam_cfg["ahead_mm"] * np.stack(
        [np.cos(cam_heading), np.sin(cam_heading)], axis=1
    )
    cam_azimuth = np.full(n_frames, cam_cfg["azimuth"])
    if cam_cfg["follow_heading"]:
        cam_azimuth = cam_azimuth + np.degrees(cam_heading)

    renderer = mj.Renderer(model, height, width)  # hidden GLFW window on Windows
    renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
    render_data = mj.MjData(model)
    ffmpeg = _open_ffmpeg(out_path, width, height, fps)
    wall_start = time.perf_counter()
    try:
        for i in range(n_frames):
            render_data.qpos[:] = rec_qpos[i]
            update_render_geometry(model, render_data)
            cam.lookat[:] = (cam_xy[i, 0], cam_xy[i, 1], cam_cfg["lookat_z"])
            cam.azimuth = cam_azimuth[i]
            renderer.update_scene(render_data, cam)
            ffmpeg.stdin.write(renderer.render().tobytes())
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        renderer.close()
    render_wall_s = time.perf_counter() - wall_start
    if ffmpeg.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ffmpeg.returncode}")

    # ---- save -------------------------------------------------------------------------
    rec["fps"] = np.float64(fps)
    rec["slowdown"] = np.float64(slowdown)
    rec["ctrl_hz"] = np.float64(CTRL_HZ)
    rec["sugar_xy"] = np.array(sugar_xy if sugar_xy is not None else (np.nan, np.nan), float)
    np.savez(out_path.with_suffix(".npz"), **rec)

    print(
        f"{out_path.name}: {n_frames} frames, {rec['t'][-1]:.2f} simulated s, "
        f"physics {sim_wall_s:.1f} s wall ({rec['t'][-1] / max(sim_wall_s, 1e-9):.3f} sim s "
        f"per wall s), render+encode {render_wall_s:.1f} s wall"
    )
    return rec


# --------------------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------------------


def _mean_speed(rec, t_from=0.5):
    """Path length per simulated second (mm/s) after t_from, and net heading change."""
    keep = rec["t"] >= t_from
    if keep.sum() < 3:
        return float("nan"), float("nan")
    xy, t, heading = rec["xy"][keep], rec["t"][keep], rec["heading"][keep]
    # Path length is measured between points 0.1 s apart so body wobble is not counted.
    stride = max(1, int(round(0.1 / (t[1] - t[0]))))
    path = np.linalg.norm(np.diff(xy[::stride], axis=0), axis=1).sum()
    span = t[::stride][-1] - t[0]
    return path / span, np.degrees(heading[-1] - heading[0]) / (t[-1] - t[0])


def demo(out_dir="work/body", seconds=2.0, slowdown=4.0):
    out_dir = Path(out_dir)
    n = int(round(seconds * CTRL_HZ))
    t = np.arange(n) / CTRL_HZ
    ones, zeros = np.ones(n), np.zeros(n)

    clips = {
        # healthy: full drive both sides; proboscis ramps 0 -> 1 over the last 0.5 s
        "demo_healthy": (
            np.stack([ones, ones], axis=1),
            np.clip((t - (seconds - 0.5)) / 0.5, 0, 1),
        ),
        # weak: left 0.4, right 0.25 throughout
        "demo_weak": (np.stack([0.4 * ones, 0.25 * ones], axis=1), zeros),
        # stopped: both sides ramp from 1 down to 0 over the clip
        "demo_stopped": (np.stack([1 - t / t[-1], 1 - t / t[-1]], axis=1), zeros),
    }
    for name, (drive, prob) in clips.items():
        rec = run_body(drive, prob, out_dir / f"{name}.mp4", slowdown=slowdown)
        speed, turn = _mean_speed(rec)
        print(
            f"  {name}: moved {np.linalg.norm(rec['xy'][-1] - rec['xy'][0]):.2f} mm in "
            f"{rec['t'][-1]:.2f} s; after 0.5 s: {speed:.2f} mm/s along the path, "
            f"turning {turn:+.1f} deg/s (positive = to the left)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--demo", action="store_true", help="write three demo clips to work/body/")
    parser.add_argument("--out", default="work/body")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--slowdown", type=float, default=4.0)
    args = parser.parse_args()
    if args.demo:
        demo(args.out, args.seconds, args.slowdown)
    else:
        parser.print_help()
