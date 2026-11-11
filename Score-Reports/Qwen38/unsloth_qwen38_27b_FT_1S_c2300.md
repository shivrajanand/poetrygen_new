## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_c2300.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_c2300.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 2 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 34.94% |
| Full Accuracy | 20.49% |
| Mean Semantic Similarity | 0.6939 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 2
- Null meters        : 2319

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 37.16% | 21.98% | 0.6951 |
| Indravajrā | 22 | 0.00% | 0.00% | 0.6610 |
| Mālinī | 9 | 11.11% | 0.00% | 0.6566 |
| Sragdharā | 21 | 4.76% | 0.00% | 0.5959 |
| Upendravajrā | 12 | 0.00% | 0.00% | 0.7099 |
| Vasantatilakā | 66 | 4.55% | 0.00% | 0.7074 |
| Vaṃśastha | 18 | 11.11% | 0.00% | 0.7190 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6793 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7137 |
| Śārdūlavikrīḍita | 27 | 3.70% | 0.00% | 0.6377 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_c2300.csv
