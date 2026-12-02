# Interview prep

## Project walkthrough

“I built a camera-conditioned policy for a simulated pick-and-place task and co-designed its integer inference path. I trained a 1,699-parameter MLP by behavioral cloning, calibrated INT8 scales on separate data, and exported the trained weights to a four-lane SystemVerilog core. It matched the reference at every layer for 517 vectors. The CPU and GPU timings I report are measured on my laptop. The ECP5 latency comes from 484 simulated cycles and an out-of-context route's estimated clock.”

In a live walkthrough, show an RTL-driven episode. Follow the first observation from colored pixels to the 16-feature vector, the 16 INT8 input bytes, and the three returned action bytes. Point to the actual testbench assertion before showing a performance figure.

## Questions and strong answers

**Why choose a kinematic tabletop instead of starting with a full 3D simulator?**

It gives a deterministic closed-loop task with perception, task conditioning, multi-stage contact, and observable failure modes. The simulator is cheap enough to generate thousands of demonstrations on a laptop. The action interface is XY and gripper intent. A 3D extension would need arm kinematics, camera geometry, collisions, and physical contact.

**What does the model actually learn after the color frontend chooses the requested object?**

It learns motion from camera positions and gripper state, including phase-dependent switching and when to close or open. The task-conditioned centroid ordering removes the need to learn color segmentation. The head still decides all three action components. A strong ablation would compare raw pixels, unordered centroids with a task one-hot, and the existing conditioned frontend.

**Why can validation loss and closed-loop task success disagree?**

Validation loss uses expert-state observations and a weighted regression target. Rollout states depend on the learner's earlier actions. Two policies with similar validation loss can cross the gripper threshold at different times near contact. I would examine incorrect releases and timeouts by seed and compute grip-sign error as a function of distance to the threshold.

**Why is the bias INT32? What would break if you simply used the weight scale?**

Each product has units of `input_scale × weight_scale`, so the bias must have those same units before addition. Quantizing the bias at the weight scale changes its decoded contribution by a factor of the input scale if you add the resulting code directly. INT32 also gives headroom for the sum of products.

**Derive the signed rounding optimization.**

For positive divisor `m = 2^s`, an arithmetic shift calculates `floor(a/m)`. For `a ≥ 0`, shift `a + m/2`. For `a < 0`, shift `a + m/2 − 1`. The one-LSB adjustment puts negative half ties below the boundary, so they round away from zero. For shift 2 and accumulator −6, the second expression gives floor(−5/4) = −2. Python uses the absolute-magnitude formulation as an independent reference.

**How do you prove the activation and product signals are signed correctly?**

A packed bus is a bit container. Interpret each selected weight byte with `$signed`, multiply with a signed 8-bit activation into a signed 16-bit product, and explicitly sign-extend that product before accumulation. Then compare hidden byte arrays with the reference. All-negative and alternating-sign vectors help catch mistakes quickly.

**Where do the 484 cycles come from? What is the initiation interval?**

There are 17 output groups. Each costs the input width plus four cycles. The sums are 160, 288, and 36 cycles. That measures input handshake to output valid. A ready consumer retires the output on the next rising edge and the next input can be accepted one edge later, so initiation interval is 486 cycles without stalls.

**How do the CPU, GPU, and FPGA numbers compare fairly?**

Report resident-input to resident-output for the compute boundary. For CUDA also separate stream events, wall time with synchronization, one-way copies, and the host observation-to-action path. The FPGA number is a routed-clock projection from measured RTL cycles. A deployed comparison would time the board's device link plus the same preprocessing and decoding on the same observations. Different libraries also affect comparisons between FP32 and INT8.

**What limits this accelerator? How would you increase throughput?**

There are four MAC lanes and one 32-bit read per issue cycle. Scaling to eight lanes would need 64 weight bits per cycle and reorganized biases, but would roughly halve the group count for full hidden layers. Critical-path delay and routing fanout can change. An alternate optimization would overlap group setup and output storage with the following group using separate partial-sum contexts. An implementation should compare area, cycles, and routed time on identical trained weights.

## Debugging exercises

1. The integer software passes, but many negative RTL outputs differ by one. Inspect rounding around a negative half tie and check that an arithmetic right shift uses a signed left operand. Check saturation only after rounding.
2. RTL matches the first input and then fails when the consumer stalls. Inspect whether output data and valid stay stable before the output handshake. Check that internal addresses reset on each accepted input and that ready stays low while an output is pending.
3. INT8 clips a disproportionate number of head values on held-out observations. Inspect per-layer range exceedances and where the high errors occur. Compare percentile and maximum calibration on validation data, or train with quantization-aware fine-tuning before a fresh held-out test.
4. The GPU's event time looks lower but host observation-to-action takes longer. Measure transfers and synchronous wall time. Check whether batching or persistent device-resident inputs are actually possible within the control loop.
5. The requested clock is met with one routing seed but misses with another. Inspect the routed critical paths and resource placement. Report the target, seeds, and tool versions. Constrain the intended board interfaces and budget timing margin before implementation.
