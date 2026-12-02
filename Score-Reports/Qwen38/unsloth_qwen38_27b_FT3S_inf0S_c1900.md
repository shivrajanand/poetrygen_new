## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf0S_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf0S_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 2 rows as 'problem' in 'out_meter'.


## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 33.92% |
| Full Accuracy | 18.47% |
| Mean Semantic Similarity | 0.6891 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 2
- Null meters        : 2377

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 36.24% | 19.81% | 0.6914 |
| Indravajrā | 22 | 4.55% | 0.00% | 0.6616 |
| Mālinī | 9 | 0.00% | 0.00% | 0.6197 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.5355 |
| Upendravajrā | 12 | 0.00% | 0.00% | 0.6784 |
| Vasantatilakā | 66 | 1.52% | 0.00% | 0.6969 |
| Vaṃśastha | 18 | 0.00% | 0.00% | 0.6942 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6571 |
| Śālinī | 7 | 14.29% | 0.00% | 0.7189 |
| Śārdūlavikrīḍita | 27 | 0.00% | 0.00% | 0.6225 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf0S_c1900.csv
