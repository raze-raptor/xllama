| Model                  | Devices offered                  | Fits | Placement (layers)                             | ms/token | net ms | tok/s |
| ---------------------- | -------------------------------- | ---- | ---------------------------------------------- | -------: | -----: | ----: |
| Qwen3-14B Q4_K_M       | PC+Vega                          | yes  | pc-cpu 12, vega56 28                           |       96 |    0.0 |  10.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 8, vega56 28, xbox-s-cpu 4              |       64 |    2.9 |  15.6 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 3, vega56 28, xbox-s-gpu 9              |       33 |    2.9 |  30.7 |
| Qwen3-14B Q4_K_M       | PC+Vega+Bastion                  | yes  | pc-cpu 8, vega56 28, bastion 4                 |       64 |    2.9 |  15.7 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 6, vega56 28, xbox-s-cpu 3, bastion 3   |       49 |    5.8 |  20.5 |
| Qwen3-14B Q4_K_M       | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 3, vega56 28, xbox-s-gpu 8, bastion 1   |       29 |    5.8 |  34.2 |
| Qwen3-14B Q4_K_M       | Xbox S alone (cpu)               | no   |                                                |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega                          | no   |                                                |          |        |       |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 25, vega56 28, xbox-s-cpu 11            |      231 |    2.9 |   4.3 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 25, vega56 28, xbox-s-gpu 11            |      231 |    2.9 |   4.3 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+Bastion                  | yes  | pc-cpu 23, vega56 28, bastion 13               |      212 |    2.9 |   4.7 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 17, vega56 28, xbox-s-cpu 9, bastion 10 |      162 |    5.8 |   6.2 |
| Qwen3.6-27B Q4_K_M     | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 16, vega56 28, xbox-s-gpu 11, bastion 9 |      148 |    5.8 |   6.8 |
| Qwen3.6-27B Q4_K_M     | Xbox S alone (cpu)               | no   |                                                |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega                          | no   |                                                |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(cpu)               | no   |                                                |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(gpu, hypothetical) | no   |                                                |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+Bastion                  | no   |                                                |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(cpu)+Bastion       | no   |                                                |          |        |       |
| Qwen3-32B Q4_K_M       | PC+Vega+XboxS(gpu)+Bastion       | no   |                                                |          |        |       |
| Qwen3-32B Q4_K_M       | Xbox S alone (cpu)               | no   |                                                |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega                          | no   |                                                |          |        |       |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 12, vega56 13, xbox-s-cpu 5             |       29 |    2.7 |  34.9 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 12, vega56 13, xbox-s-gpu 5             |       29 |    2.7 |  34.9 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+Bastion                  | yes  | pc-cpu 11, vega56 13, bastion 6                |       27 |    2.7 |  37.7 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 8, vega56 13, bastion 5, xbox-s-cpu 4   |       23 |    5.5 |  44.4 |
| Gemma-4-26B-A4B Q4_K_M | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 8, vega56 13, xbox-s-gpu 5, bastion 4   |       19 |    5.5 |  52.3 |
| Gemma-4-26B-A4B Q4_K_M | Xbox S alone (cpu)               | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega                          | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(cpu)               | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(gpu, hypothetical) | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+Bastion                  | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(cpu)+Bastion       | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | PC+Vega+XboxS(gpu)+Bastion       | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q4_K_M | Xbox S alone (cpu)               | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega                          | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(cpu)               | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(gpu, hypothetical) | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+Bastion                  | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 13, vega56 14, bastion 7, xbox-s-cpu 6  |       15 |    5.3 |  65.8 |
| Qwen3.6-35B-A3B IQ4_XS | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 13, vega56 14, bastion 7, xbox-s-gpu 6  |       15 |    5.3 |  65.8 |
| Qwen3.6-35B-A3B IQ4_XS | Xbox S alone (cpu)               | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega                          | no   |                                                |          |        |       |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 18, vega56 16, xbox-s-cpu 6             |       18 |    2.7 |  55.9 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 18, vega56 16, xbox-s-gpu 6             |       18 |    2.7 |  55.9 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+Bastion                  | yes  | pc-cpu 15, vega56 16, bastion 9                |       17 |    2.7 |  57.2 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 11, vega56 16, bastion 7, xbox-s-cpu 6  |       14 |    5.3 |  70.5 |
| Qwen3.6-35B-A3B Q3_K_M | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 11, vega56 16, bastion 7, xbox-s-gpu 6  |       14 |    5.3 |  70.5 |
| Qwen3.6-35B-A3B Q3_K_M | Xbox S alone (cpu)               | no   |                                                |          |        |       |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega                          | yes  | pc-cpu 16, vega56 14                           |       34 |    0.0 |  29.6 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(cpu)               | yes  | pc-cpu 11, vega56 14, xbox-s-cpu 5             |       23 |    2.7 |  43.0 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(gpu, hypothetical) | yes  | pc-cpu 10, vega56 14, xbox-s-gpu 6             |       21 |    2.7 |  47.3 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+Bastion                  | yes  | pc-cpu 10, vega56 14, bastion 6                |       24 |    2.7 |  42.1 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(cpu)+Bastion       | yes  | pc-cpu 8, vega56 14, xbox-s-cpu 4, bastion 4   |       19 |    5.5 |  53.0 |
| Gemma-4-26B-A4B IQ4_XS | PC+Vega+XboxS(gpu)+Bastion       | yes  | pc-cpu 6, vega56 14, bastion 4, xbox-s-gpu 6   |       17 |    5.5 |  59.9 |
| Gemma-4-26B-A4B IQ4_XS | Xbox S alone (cpu)               | no   |                                                |          |        |       |
