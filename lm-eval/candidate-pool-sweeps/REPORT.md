# LASER candidate-pool score-preservation sweep

Date: 2026-07-28

## Result

The primary acceptance rule is:

`max(0, matched_topk_score - laser_score) < 0.03`

It must hold for GSM8K, ARC-Challenge, and HumanEval at all three requested
settings, `m=C-1`, `m=C-2`, and `m=C-3`.

| Model | Largest strict-valid C | Requested m values | Verdict |
|---|---:|---:|---|
| Mixtral (8 experts) | none | n/a | The smallest valid C is 4, and all three C=4 settings exceed 0.03 on at least one task. |
| DeepSeek (64 experts) | 64 | 63, 62, 61 | Pass; this is the physical ceiling. |
| Qwen (128 experts) | 128 | 127, 126, 125 | Pass; this is the physical ceiling. |

As a secondary, explicitly relaxed result, Mixtral's largest C under a
`score_drop <= 0.05` grace band is **C=4**, with configured `m=3,2,1`.
The runtime clamps the configured `m=1` to the model's top-k value of 2.

## Exact selected results

Scores are full-dataset scores. Parentheses contain the non-negative drop from
the matched top-k control.

| Model | C | m | GSM8K | ARC-Challenge normalized | HumanEval pass@1 | Max drop | Strict <0.03 |
|---|---:|---:|---:|---:|---:|---:|---|
| Mixtral top-k | - | - | 0.519333 | 0.493174 | 0.548780 | - | - |
| Mixtral | 4 | 3 | 0.507202 (0.012130) | 0.455631 (0.037543) | 0.512195 (0.036585) | 0.037543 | Fail |
| Mixtral | 4 | 2 | 0.507202 (0.012130) | 0.449659 (0.043515) | 0.512195 (0.036585) | 0.043515 | Fail |
| Mixtral | 4 | 1 | 0.521607 (0.000000) | 0.456485 (0.036689) | 0.500000 (0.048780) | 0.048780 | Fail |
| DeepSeek top-k | - | - | 0.427597 | 0.384812 | 0.475610 | - | - |
| DeepSeek | 64 | 63 | 0.417741 (0.009856) | 0.370307 (0.014505) | 0.475610 (0.000000) | 0.014505 | Pass |
| DeepSeek | 64 | 62 | 0.426080 (0.001516) | 0.390785 (0.000000) | 0.469512 (0.006098) | 0.006098 | Pass |
| DeepSeek | 64 | 61 | 0.429113 (0.000000) | 0.388225 (0.000000) | 0.475610 (0.000000) | 0.000000 | Pass |
| Qwen top-k | - | - | 0.705838 | 0.487201 | 0.932927 | - | - |
| Qwen | 128 | 127 | 0.707354 (0.000000) | 0.471843 (0.015358) | 0.939024 (0.000000) | 0.015358 | Pass |
| Qwen | 128 | 126 | 0.708870 (0.000000) | 0.476962 (0.010239) | 0.932927 (0.000000) | 0.010239 | Pass |
| Qwen | 128 | 125 | 0.710387 (0.000000) | 0.459898 (0.027304) | 0.945122 (0.000000) | 0.027304 | Pass |

## Mixtral boundary evidence

The requested positive m settings imply `C-3 >= 1`, so C=4 is the minimum
valid candidate-pool size. C=4 fails the strict rule, leaving no strict-valid
Mixtral value. Under the secondary 0.05 grace band, every larger physical C was
rejected by at least one required offset:

| C | Rejecting m | Rejecting task | Drop |
|---:|---:|---|---:|
| 5 | 3 | HumanEval | 0.067073 |
| 6 | 5 | HumanEval | 0.054878 |
| 7 | 5 | HumanEval | 0.079268 |
| 8 | 7 | ARC-Challenge normalized | 0.050341 |

Once one required offset failed, remaining missing offsets for that C were not
needed to reject the pool size.

## Evaluation protocol

- Full zero-shot GSM8K (1,319 examples), ARC-Challenge (1,172 examples), and
  HumanEval instruct (164 examples).
- Matched top-k controls used the same vLLM DP=2 / EP=2 serving path.
- LASER locality mode used `comm_cost_only=true`, `enable_locality=true`,
  `epsilon_high=1`, and `t_fix=0.3`.
- Only candidate-pool size C and the requested m offset changed.
- Metrics: GSM8K flexible-extract exact match, ARC-Challenge normalized
  accuracy, and HumanEval pass@1.
- One full evaluation was retained per configuration. Qwen C=128, m=125 is
  close to the strict boundary (0.027304 versus 0.03), so repeat trials are
  advisable before treating that margin as statistically robust.
