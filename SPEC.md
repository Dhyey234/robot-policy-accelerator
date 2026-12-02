# Hardware-Accelerated Robotic Policy Inference specification

Hardware-Accelerated Robotic Policy Inference learns a camera-conditioned tabletop pick-and-place policy and implements its full learned inference network in SystemVerilog. The batch-one host path targets Ubuntu WSL on an i7-11370H and RTX 3050 Ti. The simulation is deterministic given an episode seed and an action sequence.

## Task and observations

Two colored pucks and two colored target rings occupy a normalized XY plane. Tasks request one of four puck and ring pairs. A closed-loop policy receives an RGB image, XY end-effector state, the gripper holding flag, and task identity at each decision. It returns XY displacement and a signed gripper command. Kinematic contact attaches a nearby puck. A release succeeds only if the requested puck is inside the requested target tolerance. Wrong releases and timeouts are failures.

The CPU camera frontend extracts palette centroids. A small MLP learns the full map from visual features, proprioception, and task bits to actions. This controlled environment isolates imitation and deployment effects. Its kinematic contact model omits inertia, three-dimensional occlusion, arm geometry, and physical grasp dynamics.

## Evidence

- Keep episode identities disjoint across training, validation, calibration, and testing.
- Report held-out closed-loop success and FP32–INT8 action differences on paired held-out expert observations.
- Report batch-one CPU and GPU timings with separate preprocessing, transfer, and inference boundaries where applicable.
- Count RTL cycles from accepted input to asserted output valid and validate exact INT8 output bytes against the software reference.
- Estimate device utilization and timing with an open-source FPGA flow. Use the tool-reported clock and measured RTL cycles for accelerator latency projections.
- Keep simulation outcomes, hardware estimates, and host measurements labeled throughout.
