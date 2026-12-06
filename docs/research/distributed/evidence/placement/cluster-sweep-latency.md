| Model                  | Devices offered                  | Fits | Placement (layers)                  | ms/token | net ms | tok/s |
| ---------------------- | -------------------------------- | ---- | ----------------------------------- | -------: | -----: | ----: |
| Qwen3-14B Q4_K_M       | PC+Vega                          | yes  | pc-cpu 12, vega56 28                |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 12, vega56 28                |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 1, vega56 28, xbox-s-gpu 11  |       70 |    2.9 |  14.3 |
| Qwen3-14B Q4_K_M       | PC+Vega+Citadel                  | yes  | pc-cpu 12, vega56 28                |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | all (XboxS cpu)                  | yes  | pc-cpu 12, vega56 28                |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | Xbox S alone (cpu)               | no   |                                     |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega                          | no   |                                     |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 32, vega56 28, xbox-s-cpu 4  |      395 |    2.9 |   2.5 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 25, vega56 28, xbox-s-gpu 11 |      302 |    2.9 |   3.3 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+Citadel                  | yes  | pc-cpu 32, vega56 28, citadel 4     |      369 |    1.9 |   2.7 |
| Qwen3.6-27B Q4_K_M     | all (XboxS cpu)                  | yes  | pc-cpu 32, vega56 28, citadel 4     |      369 |    1.9 |   2.7 |
| Qwen3.6-27B Q4_K_M     | Xbox S alone (cpu)               | no   |                                     |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega                          | no   |                                     |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(cpu)               | no   |                                     |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | no   |                                     |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+Citadel                  | yes  | pc-cpu 24, vega56 20, citadel 20    |      601 |    1.9 |   1.7 |
| Qwen3-32B Q4_K_M       | all (XboxS cpu)                  | yes  | pc-cpu 24, vega56 20, citadel 20    |      601 |    1.9 |   1.7 |
| Qwen3-32B Q4_K_M       | Xbox S alone (cpu)               | no   |                                     |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega                          | no   |                                     |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 15, vega56 13, xbox-s-cpu 2  |       51 |    2.7 |  19.7 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 12, vega56 13, xbox-s-gpu 5  |       40 |    2.7 |  25.3 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+Citadel                  | yes  | pc-cpu 15, vega56 13, citadel 2     |       47 |    1.7 |  21.4 |
| Gemma-4-26B-A4B Q4_K_M | all (XboxS cpu)                  | yes  | pc-cpu 15, vega56 13, citadel 2     |       47 |    1.7 |  21.4 |
| Gemma-4-26B-A4B Q4_K_M | Xbox S alone (cpu)               | no   |                                     |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega                          | no   |                                     |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(cpu)               | no   |                                     |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | no   |                                     |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+Citadel                  | yes  | pc-cpu 15, vega56 12, citadel 13    |       42 |    1.6 |  24.0 |
| Qwen3.6-35B-A3B Q4_K_M | all (XboxS cpu)                  | yes  | pc-cpu 15, vega56 12, citadel 13    |       42 |    1.6 |  24.0 |
| Qwen3.6-35B-A3B Q4_K_M | Xbox S alone (cpu)               | no   |                                     |          |        |       |
