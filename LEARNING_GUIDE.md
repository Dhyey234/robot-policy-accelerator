# Learning guide

## Imitation learning

A policy maps the current observation and task to an action. Behavioral cloning estimates this map from examples supplied by an expert. Collect the expert action at each observed state, predict it with the model, and minimize the difference by gradient descent. In Hardware-Accelerated Robotic Policy Inference the expert has privileged continuous positions. The learner receives image-derived centroids and proprioception. This distinction lets the expert teach subpixel motion even though the learner sees a rasterized camera.

Training and validation both compare predicted and expert actions. Training updates weights, while validation selects a checkpoint. Calibration observes activation ranges independently. Testing starts fresh episodes with disjoint seeds. Splitting at the episode level matters because adjacent observations from one demonstration share puck positions, task, and motion history.

**Worked example.** Suppose the gripper is at (−0.20, 0.10) and the selected puck is at (0.11, −0.03). The expert's displacement target is (0.31, −0.13). Before contact, its gripper score is proportional to 0.088 minus the largest absolute component of that displacement. The score is negative here, so the gripper stays open and the environment clips the X motion to +0.20 for this step. On the next decision the camera is rendered again and the policy corrects the remaining error.

Action prediction error during supervised validation is only one signal. In closed loop, the policy's own action changes what it sees next. A small error can move the wrist to a state rare in the demonstrations. This is covariate shift. Hardware-Accelerated Robotic Policy Inference perturbs expert XY motions during collection and still queries the expert for labels at the resulting states. This adds recovery examples. It does not do iterative learner rollouts with expert relabeling, which would be a DAgger-style extension.

## Robotic policy, perception, and control

A robot state may include position, velocity, joint angles, or contact estimates. The Hardware-Accelerated Robotic Policy Inference simulated robot uses XY position and a holding bit. The camera supplies the puck and ring positions. Task bits distinguish the desired puck and target. The policy uses the holding bit to switch between seeking and carrying phases without a recurrent memory. Each closed-loop action is followed by another observation. In an open-loop controller, the first observation would instead have to support a complete action sequence.

**Worked example.** A palette marker occupies pixels with x indices 11, 12, and 13 in a 40-pixel image. Their centroid is 12. The normalized coordinate is `2 × 12 / 39 − 1 ≈ −0.385`. The robot's X state could still be −0.402 because proprioception is continuous. The same feature slots represent the selected puck even when the task changes from red to blue.

The simulator's attach-and-release model teaches contact sequencing and feedback. A real manipulator would also need collision geometry, camera calibration, transforms, dynamics, actuation limits, and a contact model appropriate to its gripper. The measured success rate describes the seeded planar task.

## Neural network inference

A dense layer applies `y = W x + b`. A hidden ReLU maps negative results to zero. Two hidden layers let the network describe different local rules for approach and carrying, including the gripper threshold. On the final layer, a linear output preserves signed actions. Inference freezes these learned parameters and computes only the forward path.

**Worked example.** For `x = [0.25, −0.50]`, `w = [0.50, −0.25]`, and `b = 0.0625`, one neuron returns `0.125 + 0.125 + 0.0625 = 0.3125`. In the first Hardware-Accelerated Robotic Policy Inference layer, 32 neurons each take 16 such products. An entire inference has `16×32 + 32×32 + 32×3 = 1,632` weight–activation products and 67 bias additions, with 1,699 trainable scalars in total.

Inference latency and throughput answer different questions. Batch-one latency matters in a control loop that awaits the next action. Large batches can amortize launch and transfer overhead, but describe a different regime. CUDA events record stream time. Wall time for a CPU caller additionally reflects submission, synchronization, and any copies within the chosen boundary.

## Quantization and calibration

A symmetric integer quantizer represents a real value roughly as `real ≈ code × scale`. With zero point zero, signed multiplication works directly. A scale chosen from the largest absolute activation maps the calibrated maximum to code 127. Calibration runs a frozen FP32 model on representative samples. It changes numerical representation without training the model again.

**Worked example.** Take the previous neuron with input scale 1/32, weight scale 1/64, and output scale 1/128.

| Quantity | Value |
| --- | --- |
| Input codes | [8, −16] |
| Weight codes | [32, −16] |
| Bias code, using scale 1/2048 | 128 |
| Products and accumulated bias | `8×32 + (−16)×(−16) + 128 = 640` |
| Ratio of accumulator scale to output scale | 1/16, so shift right by four bits |
| Output code and decoded value | `40 × 1/128 = 0.3125` |

For a layer, Hardware-Accelerated Robotic Policy Inference chooses the largest feasible shift with a weight scale that avoids clipping the largest calibrated weight. That scale can be coarser than a weight-only scale. Independent weight scales per output channel would improve resolution in some rows, but would require extra metadata and potentially more varied requantization hardware.

The same FP32 and INT8 observations reveal numerical differences in actions. The same episode seeds reveal success degradation in closed loop. Both matter. A small gripper-score error near zero can change contact timing, while a larger displacement error may be absorbed by a later correction.

## Fixed-point arithmetic

The integer accumulator is a fixed-point quantity with real unit `input_scale × weight_scale`. Bias uses that same unit, so it can be added before requantization. Signed 8-by-8 products require a 16-bit representation. For 32 inputs with legal codes up to magnitude 128 and weights up to magnitude 127, the absolute product sum is bounded by `32 × 128 × 127 = 520,192`. Add the absolute bias and the rounding offset to prove that the chosen signed accumulator width is safe.

**Worked example.** An accumulator of −6 with shift 2 represents a rescaled value of −1.5. Round its magnitude using `(6 + 2) >> 2 = 2`, then restore the sign to give −2. With accumulator −2 and shift 2, ties away from zero gives −1. A signed arithmetic shift alone would round many negative fractions differently. After rounding, the head saturates to [−127, 127] and the hidden layers to [0, 127]. Saturation avoids wraparound.

A bit-exact reference specifies every choice that changes a bit, including signedness, width, rounding, saturation, byte packing, and the exact point where ReLU applies. Testing output tolerances in float space cannot detect a one-code disagreement reliably.

## Accelerator architecture

A multiply–accumulate (MAC) adds a product to a running sum. One serial lane could handle the network with small area and many cycles. Hardware-Accelerated Robotic Policy Inference uses four lanes, one for each of four output neurons. It broadcasts the same activation to all four lanes and reads the four weights together. Separate registers for memory reads and products break the path into stages. The accumulation path retires one set of products per cycle after the pipeline fills.

**Worked example.** A 16-input, 32-output layer has eight groups of four neurons. Each group takes one setup cycle, issues 16 reads, drains two pipeline cycles, and stores in one cycle. Its total is `8 × (16 + 4) = 160` cycles. The other layers add 288 and 36 cycles. At a 50 MHz clock, the 484-cycle compute time would be `484 / 50 = 9.68` microseconds. A post-route timing estimate provides a device-specific frequency assumption. A real board would require its own clock, integration, and timing checks.

Local storage changes bandwidth demand. A host still supplies the 16 input bytes and consumes three output bytes. The 64 intermediate activation bytes and the packed weight and bias tables stay within the core. Four MACs raise issue throughput while keeping the weight port at 32 bits. Resource use increases with more lanes or banks, and a shorter critical path can come at the cost of more cycles.

## Integration and evidence

Start with the FP32 checkpoint. Run calibration on a separate split. Export the two's-complement weights, biases, and right shifts and load the artifact in the software reference. Differential verification feeds the same encoded vectors to software and RTL. Compare the two hidden layers and output bytes. Testing negative values, saturation and near-zero values helps isolate common packing and rounding bugs. Backpressure tests prove that data stays valid until the consumer accepts it, and reset tests verify that a stale request cannot leak into a later episode.

Then connect inference to the real simulator loop. In the RTL demonstration the Python host sends bytes, clocks the RTL through simulation, receives and checks the result, dequantizes it, and advances the environment. RTL simulator wall time is a developer tool cost. Hardware latency is projected from cycle counts and the estimated frequency. Host benchmark wall time is measured directly on the PC.

## Practice questions

1. How would you detect demonstrator and learner coverage gaps even if validation loss was low?
2. Why is the gripper score a more sensitive target around zero than a large displacement command is near a clipped movement bound?
3. Which sign extensions are needed when a SystemVerilog part-select feeds an INT8 multiplier and its product enters an INT32 accumulator?
4. What changes if calibration underrepresents carried objects crossing a target?
5. How would you design the experiment to separate an INT8 arithmetic benefit from the advantage of using a different CUDA backend?
6. If you add four more lanes, how do weight ROM bandwidth, total cycle count, and clock timing change?

See [Interview prep](INTERVIEW_PREP.md) for model answers and debugging exercises.
