## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf0S_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf0S_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 29.43% |
| Full Accuracy | 13.67% |
| Mean Semantic Similarity | 0.7001 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 2519

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 31.28% | 14.66% | 0.7033 |
| Indravajrā | 22 | 0.00% | 0.00% | 0.6996 |
| Mālinī | 9 | 0.00% | 0.00% | 0.7571 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.5183 |
| Upendravajrā | 12 | 8.33% | 0.00% | 0.6792 |
| Vasantatilakā | 66 | 4.55% | 0.00% | 0.6657 |
| Vaṃśastha | 18 | 16.67% | 0.00% | 0.7461 |
| Śikhariṇī | 16 | 0.00% | 0.00% | 0.6351 |
| Śālinī | 7 | 14.29% | 0.00% | 0.7322 |
| Śārdūlavikrīḍita | 27 | 0.00% | 0.00% | 0.5929 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT3S_inf0S_c1400.csv
