# Architecture

The project models a closed-loop path from simulator observations through host features, fixed-point policy inference and simulated actions.

```mermaid
flowchart LR
    E[Privileged expert] --> D[Seeded imitation dataset]
    S[Tabletop simulator] --> C[40 by 40 RGB and robot state]
    C --> F[Palette centroids and task conditioning]
    F --> D
    D --> T[FP32 behavioral cloning]
    T --> M[Best validation checkpoint]
    M --> Q[Calibration split and INT8 export]
    Q --> N[NumPy and CUDA integer inference]
    Q --> R[Packed ROM and SystemVerilog core]
    N --> V[Exact layer comparisons]
    R --> V
    M --> U[Host action and simulated motion]
    N --> U
    R --> U
    U --> S
```

## Observation and action contract

The headless simulator represents a two-dimensional tabletop. Red and blue pucks start apart from amber and mint target rings. A seeded task selects one puck and one ring independently. The policy must move the end-effector to the puck, close the gripper, transport the attached puck, and open within the requested ring tolerance. Movement per axis is limited to 0.20 normalized units. The gripper checks contact at the current pose before moving. Attachment and release each consume one decision without translation. An incorrect release terminates the episode. The horizon is 30 decisions.

Exact RGB palette matching over a 40 × 40 top-down image produces integer pixel sums and floating-point centroids. The gripper position and holding flag come from robot state. The task reorders the detected centroids so the selected puck and ring occupy consistent input slots. The detector has no access to simulator object coordinates. The expert has access to continuous positions for generating motion and gripper-score labels.

| Index | Feature |
| --- | --- |
| 0–1 | Requested puck XY from the camera |
| 2–3 | Requested ring XY from the camera |
| 4–5 | Other puck XY from the camera |
| 6–7 | Other ring XY from the camera |
| 8–9 | Gripper XY from robot state |
| 10 | Holding flag |
| 11–12 | Requested puck one-hot |
| 13–14 | Requested ring one-hot |
| 15 | Zero padding |

The MLP applies two 32-wide dense layers with ReLU and a three-wide linear head. The outputs are displacement X, displacement Y, and a gripper score. A nonnegative score requests a closed gripper. Simulator limits apply to all FP32, INT8, and RTL actions. The learned model contains 1,632 weights and 67 biases. Palette extraction, input encoding, output decoding, and actuation are host responsibilities.

## Integer contract

Each activation tensor has one symmetric scale and zero point zero. The tensor values written by the quantizer and by the RTL lie in [−127, 127]. The RTL input port also accepts the entire signed byte range, including −128. Weights use one symmetric scale per layer. Bias codes use the product of the layer input and weight scales.

For integer feature codes `xq`, weights `wq`, and bias `bq`, each neuron computes:

```text
acc  = bq + sum(xq[k] * wq[k])
mag  = (abs(acc) + 2**(shift-1)) >> shift
code = saturate(sign(acc) * mag, lower_bound, 127)
```

The lower bound is zero in a hidden layer and −127 in the head. Rounding is nearest with ties away from zero. RTL implements the same contract with a signed arithmetic shift of `acc + 2**(shift-1) - (acc < 0)`, avoiding the absolute-value and sign-restore carry paths. Calibration measures activation maxima on dedicated data. It chooses weight scales that make `input_scale * weight_scale / output_scale` an exact power of two for the exported right shift. The software checks a conservative bound for the signed accumulator, including partial sums and the rounding offset. The host converts output codes to normalized actions using the output scale.

## Accelerator datapath

```mermaid
flowchart LR
    I[Input register 16 bytes] --> A[One activation byte per cycle]
    H[Hidden activation banks] --> A
    W[On-chip weight ROM 416 × 32 bits] --> M[Four signed 8 × 8 multipliers]
    A --> M
    M --> P[Four product registers]
    P --> C[Four INT32 accumulators]
    B[On-chip packed biases] --> C
    C --> Q[Round shift saturate and ReLU]
    Q --> H
    Q --> O[Three action bytes]
```

Each output group has four neurons. The controller reads one activation and one 32-bit ROM word each issue cycle and broadcasts the activation to all lanes. ROM words are ordered by layer, output group, then input activation index. Lane zero occupies the low byte. The four signed INT32 biases for the group share a 128-bit word with lane zero in the low 32 bits. The final group pads a fourth lane with zeros. The RTL works with the trained weights configured as read-only initialization, so repeated requests reuse the weights and biases without external data movement.

The stream issues a synchronous read, registers four products, then retires those products into four accumulators. One group costs the input width plus four cycles (setup, two pipeline drain cycles, store). The first layer runs eight groups of 16, the second eight groups of 32, and the head one group of 32. The resulting schedule consumes `8 × 20 + 8 × 36 + 36 = 484` cycles from acceptance to output valid. Hidden activations remain in two local 32-byte banks. There is no intermediate host round trip. Each inference moves 16 input bytes and three output bytes across the abstract core interface. Weights and biases occupy 1,664 and 272 packed ROM bytes after lane padding.

Input and output handshake on the rising edge when valid and ready are high. Only one request is in flight. Output valid and output data hold under backpressure. The producer can offer the next request as soon as ready returns. With a ready consumer, successive input accepts can be 486 cycles apart. Reset aborts any in-flight or pending request and invalidates the output. The data buffers do not require reset because each request overwrites their live contents before they are used.

## Verification boundaries

- `robosilicon/fixed.py` defines exact integer operations and emits ROM and shift metadata.
- `rtl/tb_policy_accel.sv` checks all 67 hidden and output bytes per differential case, handshake timing, backpressure, and reset.
- `rtl/tb_policy_replay.sv` drives a clocked instance from Python. Each RTL-produced action advances the simulated environment. After each step the driver checks the raw bytes against the software reference.
- Yosys synthesizes the complete MLP. nextpnr places and routes the internal accelerator as an out-of-context ECP5 block. The estimate covers its routed internal clock domain and omits board pins, clock distribution outside the core, and host transfer.
