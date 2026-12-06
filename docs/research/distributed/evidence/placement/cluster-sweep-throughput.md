| Model                  | Devices offered                  | Fits | Placement (layers)                                        | ms/token | net ms | tok/s |
| ---------------------- | -------------------------------- | ---- | --------------------------------------------------------- | -------: | -----: | ----: |
| Qwen3-14B Q4_K_M       | PC+Vega                          | yes  | pc-cpu 12, vega56 28                                      |       96 |    0.0 |  10.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 8, vega56 28, xbox-s-cpu 4                         |       64 |    2.9 |  15.6 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 3, vega56 28, xbox-s-gpu 9                         |       33 |    2.9 |  30.7 |
| Qwen3-14B Q4_K_M       | PC+Vega+Citadel                  | yes  | pc-cpu 7, vega56 28, citadel 5                            |       56 |    1.9 |  17.9 |
| Qwen3-14B Q4_K_M       | all (XboxS cpu)                  | yes  | pc-cpu 5, vega56 28, xbox-s-cpu 2, citadel 3, bastion 2   |       40 |    7.7 |  25.1 |
| Qwen3-14B Q4_K_M       | Xbox S alone (cpu)               | no   |                                                           |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega                          | no   |                                                           |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 25, vega56 28, xbox-s-cpu 11                       |      231 |    2.9 |   4.3 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 25, vega56 28, xbox-s-gpu 11                       |      231 |    2.9 |   4.3 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+Citadel                  | yes  | pc-cpu 20, vega56 28, citadel 16                          |      186 |    1.9 |   5.4 |
| Qwen3.6-27B Q4_K_M     | all (XboxS cpu)                  | yes  | pc-cpu 13, vega56 28, xbox-s-cpu 6, citadel 10, bastion 7 |      120 |    7.7 |   8.3 |
| Qwen3.6-27B Q4_K_M     | Xbox S alone (cpu)               | no   |                                                           |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega                          | no   |                                                           |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(cpu)               | no   |                                                           |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | no   |                                                           |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+Citadel                  | yes  | pc-cpu 24, vega56 20, citadel 20                          |      295 |    1.9 |   3.4 |
| Qwen3-32B Q4_K_M       | all (XboxS cpu)                  | yes  | pc-cpu 15, vega56 20, xbox-s-cpu 8, citadel 12, bastion 9 |      183 |    7.7 |   5.5 |
| Qwen3-32B Q4_K_M       | Xbox S alone (cpu)               | no   |                                                           |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega                          | no   |                                                           |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 12, vega56 13, xbox-s-cpu 5                        |       29 |    2.7 |  34.9 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 12, vega56 13, xbox-s-gpu 5                        |       29 |    2.7 |  34.9 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+Citadel                  | yes  | pc-cpu 10, vega56 13, citadel 7                           |       24 |    1.7 |  41.8 |
| Gemma-4-26B-A4B Q4_K_M | all (XboxS cpu)                  | yes  | pc-cpu 6, vega56 13, citadel 5, xbox-s-cpu 3, bastion 3   |       17 |    7.2 |  60.5 |
| Gemma-4-26B-A4B Q4_K_M | Xbox S alone (cpu)               | no   |                                                           |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega                          | no   |                                                           |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(cpu)               | no   |                                                           |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | no   |                                                           |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+Citadel                  | yes  | pc-cpu 15, vega56 12, citadel 13                          |       22 |    1.6 |  46.3 |
| Qwen3.6-35B-A3B Q4_K_M | all (XboxS cpu)                  | yes  | pc-cpu 10, vega56 12, xbox-s-cpu 5, citadel 8, bastion 5  |       14 |    7.0 |  69.3 |
| Qwen3.6-35B-A3B Q4_K_M | Xbox S alone (cpu)               | no   |                                                           |          |        |       |
