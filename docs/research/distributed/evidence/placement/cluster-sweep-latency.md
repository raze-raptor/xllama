| Model                  | Devices offered                  | Fits | Placement (layers)                            | ms/token | net ms | tok/s |
| ---------------------- | -------------------------------- | ---- | --------------------------------------------- | -------: | -----: | ----: |
| Qwen3-14B Q4_K_M       | PC+Vega                          | yes  | pc-cpu 12, vega56 28                          |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 12, vega56 28                          |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 1, vega56 28, xbox-s-gpu 11            |       70 |    2.9 |  14.3 |
| Qwen3-14B Q4_K_M       | PC+Vega+Bastion                  | yes  | pc-cpu 12, vega56 28                          |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 12, vega56 28                          |      118 |    0.0 |   8.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 1, vega56 28, xbox-s-gpu 11            |       70 |    2.9 |  14.3 |
| Qwen3-14B Q4_K_M       | Xbox S alone (cpu)               | no   |                                               |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega                          | no   |                                               |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 32, vega56 28, xbox-s-cpu 4            |      395 |    2.9 |   2.5 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 25, vega56 28, xbox-s-gpu 11           |      302 |    2.9 |   3.3 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+Bastion                  | yes  | pc-cpu 32, vega56 28, bastion 4               |      386 |    2.9 |   2.6 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 32, vega56 28, bastion 4               |      386 |    2.9 |   2.6 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 25, vega56 28, xbox-s-gpu 11           |      302 |    2.9 |   3.3 |
| Qwen3.6-27B Q4_K_M     | Xbox S alone (cpu)               | no   |                                               |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega                          | no   |                                               |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(cpu)               | no   |                                               |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | no   |                                               |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+Bastion                  | no   |                                               |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(cpu)+Bastion       | no   |                                               |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(gpu)+Bastion       | no   |                                               |          |        |       |
| Qwen3-32B Q4_K_M       | Xbox S alone (cpu)               | no   |                                               |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega                          | no   |                                               |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 15, vega56 13, xbox-s-cpu 2            |       51 |    2.7 |  19.7 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 12, vega56 13, xbox-s-gpu 5            |       40 |    2.7 |  25.3 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+Bastion                  | yes  | pc-cpu 15, vega56 13, bastion 2               |       50 |    2.7 |  20.1 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 15, vega56 13, bastion 2               |       50 |    2.7 |  20.1 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 12, vega56 13, xbox-s-gpu 5            |       40 |    2.7 |  25.3 |
| Gemma-4-26B-A4B Q4_K_M | Xbox S alone (cpu)               | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega                          | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(cpu)               | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+Bastion                  | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(cpu)+Bastion       | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(gpu)+Bastion       | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | Xbox S alone (cpu)               | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega                          | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(cpu)               | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(gpu, hypothetical) | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+Bastion                  | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 17, vega56 14, xbox-s-cpu 1, bastion 8 |       42 |    5.3 |  24.0 |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 17, vega56 14, xbox-s-gpu 6, bastion 3 |       33 |    5.3 |  30.0 |
| Qwen3.6-35B-A3B IQ4_XS | Xbox S alone (cpu)               | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega                          | no   |                                               |          |        |       |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 18, vega56 16, xbox-s-cpu 6            |       34 |    2.7 |  29.7 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 18, vega56 16, xbox-s-gpu 6            |       25 |    2.7 |  40.6 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+Bastion                  | yes  | pc-cpu 18, vega56 16, bastion 6               |       32 |    2.7 |  31.2 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 18, vega56 16, bastion 6               |       32 |    2.7 |  31.2 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 18, vega56 16, xbox-s-gpu 6            |       25 |    2.7 |  40.6 |
| Qwen3.6-35B-A3B Q3_K_M | Xbox S alone (cpu)               | no   |                                               |          |        |       |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega                          | yes  | pc-cpu 16, vega56 14                          |       37 |    0.0 |  27.2 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 16, vega56 14                          |       37 |    0.0 |  27.2 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 10, vega56 14, xbox-s-gpu 6            |       32 |    2.7 |  31.1 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+Bastion                  | yes  | pc-cpu 16, vega56 14                          |       37 |    0.0 |  27.2 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 16, vega56 14                          |       37 |    0.0 |  27.2 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 10, vega56 14, xbox-s-gpu 6            |       32 |    2.7 |  31.1 |
| Gemma-4-26B-A4B IQ4_XS | Xbox S alone (cpu)               | no   |                                               |          |        |       |
