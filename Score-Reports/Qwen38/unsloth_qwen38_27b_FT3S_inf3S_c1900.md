## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf3S_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf3S_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 76.50% |
| Full Accuracy | 58.92% |
| Mean Semantic Similarity | 0.6734 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 1198

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 79.49% | 62.62% | 0.6749 |
| Indravajrā | 22 | 54.55% | 13.64% | 0.6584 |
| Mālinī | 9 | 33.33% | 11.11% | 0.6706 |
| Sragdharā | 21 | 9.52% | 0.00% | 0.6681 |
| Upendravajrā | 12 | 41.67% | 16.67% | 0.6285 |
| Vasantatilakā | 66 | 40.91% | 10.61% | 0.6436 |
| Vaṃśastha | 18 | 66.67% | 16.67% | 0.6351 |
| Śikhariṇī | 16 | 18.75% | 0.00% | 0.6056 |
| Śālinī | 7 | 42.86% | 0.00% | 0.7373 |
| Śārdūlavikrīḍita | 27 | 11.11% | 0.00% | 0.6784 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf3S_c1900.csv
