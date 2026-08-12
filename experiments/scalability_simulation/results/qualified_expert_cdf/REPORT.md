# Qualified-expert CDF

`t_fix=0.3`, top-1 threshold reference, native top-k forced.

The empirical unit is one token at one MoE layer. `CDF(C)` is the fraction of routing decisions with at most C qualified experts; `tail` is the fraction for which C truncates the qualified pool.

## Quantiles

| Model | Trace | Decisions | Mean | P50 | P75 | P90 | P95 | P99 | P99.9 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek | gsm8k | 1,328,697 | 7.018 | 6 | 6 | 11 | 11 | 21 | 31 | 53 |
| deepseek | humaneval | 150,390 | 9.833 | 6 | 10 | 20 | 27 | 38 | 51 | 55 |
| deepseek | combined | 1,479,087 | 7.304 | 6 | 6 | 11 | 13 | 25 | 39 | 55 |
| qwen | gsm8k | 2,386,704 | 11.344 | 8 | 13 | 18 | 24 | 34 | 56 | 99 |
| qwen | humaneval | 212,448 | 12.125 | 8 | 12 | 23 | 32 | 51 | 72 | 93 |
| qwen | combined | 2,599,152 | 11.408 | 8 | 13 | 18 | 26 | 37 | 59 | 99 |

## C coverage

### deepseek

| C | GSM8K CDF | GSM8K tail | HumanEval CDF | HumanEval tail | Combined CDF | Combined tail |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 78.3183% | 21.6817% | 60.4801% | 39.5199% | 76.5046% | 23.4954% |
| 8 | 87.3707% | 12.6293% | 69.9973% | 30.0027% | 85.6042% | 14.3958% |
| 9 | 88.6729% | 11.3271% | 73.2914% | 26.7086% | 87.1089% | 12.8911% |
| 12 | 96.1896% | 3.8104% | 80.0040% | 19.9960% | 94.5439% | 5.4561% |
| 16 | 97.9585% | 2.0415% | 85.9253% | 14.0747% | 96.7349% | 3.2651% |
| 24 | 99.5033% | 0.4967% | 93.3500% | 6.6500% | 98.8776% | 1.1224% |
| 32 | 99.9305% | 0.0695% | 97.4307% | 2.5693% | 99.6763% | 0.3237% |
| 48 | 99.9995% | 0.0005% | 99.8437% | 0.1563% | 99.9837% | 0.0163% |
| 55 | 100.0000% | 0.0000% | 100.0000% | 0.0000% | 100.0000% | 0.0000% |
| 64 | 100.0000% | 0.0000% | 100.0000% | 0.0000% | 100.0000% | 0.0000% |

### qwen

| C | GSM8K CDF | GSM8K tail | HumanEval CDF | HumanEval tail | Combined CDF | Combined tail |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 56.6972% | 43.3028% | 62.2642% | 37.7358% | 57.1523% | 42.8477% |
| 10 | 67.4234% | 32.5766% | 71.7493% | 28.2507% | 67.7770% | 32.2230% |
| 12 | 73.9455% | 26.0545% | 77.5197% | 22.4803% | 74.2376% | 25.7624% |
| 14 | 80.9423% | 19.0577% | 81.5178% | 18.4822% | 80.9894% | 19.0106% |
| 16 | 86.0399% | 13.9601% | 84.3990% | 15.6010% | 85.9057% | 14.0943% |
| 24 | 95.0314% | 4.9686% | 91.1729% | 8.8271% | 94.7160% | 5.2840% |
| 32 | 97.4623% | 2.5377% | 95.0699% | 4.9301% | 97.2667% | 2.7333% |
| 48 | 99.7458% | 0.2542% | 98.7795% | 1.2205% | 99.6669% | 0.3331% |
| 64 | 99.9675% | 0.0325% | 99.7675% | 0.2325% | 99.9512% | 0.0488% |
| 96 | 100.0000% | <0.0001% | 100.0000% | 0.0000% | 100.0000% | <0.0001% |
| 99 | 100.0000% | 0.0000% | 100.0000% | 0.0000% | 100.0000% | 0.0000% |
| 128 | 100.0000% | 0.0000% | 100.0000% | 0.0000% | 100.0000% | 0.0000% |

## Interpretation

- The combined distribution is token-layer weighted and is therefore dominated by the larger GSM8K captures. Use the task-specific rows to assess workload sensitivity.
- These are vanilla router-score captures. They quantify score-qualified reallocation room, not how many assignments LASER actually moves or the resulting communication time.
- No ARC-Challenge router-score capture exists under the trace root, so ARC is not represented.
