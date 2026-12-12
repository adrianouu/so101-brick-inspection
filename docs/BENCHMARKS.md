# Benchmarks

All values were measured during the hackathon on the Intel Core Ultra laptop that ran the demo.

## Task success

| Test | Result |
|---|---|
| Brick placed onto the plate | 10 / 10 |
| Defect check with Anomalib | 8 / 10 |
| Average time per task | 19 s |

Each test covers ten trials, so the numbers show that the system works but are too few for a precise success rate.

## Policy inference

| Runtime | Time per inference | Speed-up |
|---|---|---|
| PyTorch | 820 ms | 1.0× |
| PyTorch with `torch.compile` | 570 ms | 1.4× |
| OpenVINO | 430 ms | 1.9× |

One inference returns 50 actions. At 30 actions per second that covers about 1.7 s of motion, which leaves
enough time to compute the next chunk.

## Power and temperature

| Metric | Value |
|---|---|
| Average package power | 15 W |
| Energy per episode | 415 J |
| Average distance to the temperature limit | 12 °C |
| 95th-percentile worst case | 3 °C |

At 15 W, 415 J corresponds to about 28 s. The energy value therefore covers more than the 19 s of task execution.

![System measurements over five minutes](../assets/system_metrics.jpg)

The recording shows five minutes of continuous operation:

- **Power** stays around 15 W, with short peaks of about 20 W.
- **NPU** load appears as short, regular peaks, which fits one PatchCore run per inspected brick.
- **CPU** load stays at roughly 10 %, and memory use at just under 40 %.
- **Temperature** peaks at about 97 °C, close to the 100 °C limit. The throttle counter rises mainly during the first
  minute and then stays almost flat.
