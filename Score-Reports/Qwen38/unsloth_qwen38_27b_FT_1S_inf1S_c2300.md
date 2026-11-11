## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_inf1S_c2300.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_inf1S_c2300.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 74.51% |
| Full Accuracy | 56.46% |
| Mean Semantic Similarity | 0.6707 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 1270

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 77.03% | 59.72% | 0.6726 |
| Indravajrā | 22 | 50.00% | 9.09% | 0.6025 |
| Mālinī | 9 | 33.33% | 22.22% | 0.6790 |
| Sragdharā | 21 | 9.52% | 0.00% | 0.7044 |
| Upendravajrā | 12 | 33.33% | 16.67% | 0.6289 |
| Vasantatilakā | 66 | 48.48% | 13.64% | 0.6560 |
| Vaṃśastha | 18 | 61.11% | 38.89% | 0.5720 |
| Śikhariṇī | 16 | 43.75% | 0.00% | 0.6372 |
| Śālinī | 7 | 42.86% | 0.00% | 0.7064 |
| Śārdūlavikrīḍita | 27 | 22.22% | 3.70% | 0.6389 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_inf1S_c2300.csv
