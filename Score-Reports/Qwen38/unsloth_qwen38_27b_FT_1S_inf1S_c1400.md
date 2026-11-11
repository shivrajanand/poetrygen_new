## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_inf1S_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_inf1S_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 69.51% |
| Full Accuracy | 45.56% |
| Mean Semantic Similarity | 0.6846 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 1588

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 72.14% | 48.47% | 0.6869 |
| Indravajrā | 22 | 59.09% | 13.64% | 0.6554 |
| Mālinī | 9 | 11.11% | 0.00% | 0.6904 |
| Sragdharā | 21 | 19.05% | 0.00% | 0.6564 |
| Upendravajrā | 12 | 41.67% | 0.00% | 0.6302 |
| Vasantatilakā | 66 | 30.30% | 9.09% | 0.6567 |
| Vaṃśastha | 18 | 61.11% | 11.11% | 0.5883 |
| Śikhariṇī | 16 | 18.75% | 0.00% | 0.6464 |
| Śālinī | 7 | 57.14% | 0.00% | 0.7017 |
| Śārdūlavikrīḍita | 27 | 18.52% | 0.00% | 0.6741 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_1S_inf1S_c1400.csv
