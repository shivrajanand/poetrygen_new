## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_0S-CL1_c2100.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_0S-CL1_c2100.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 65.09% |
| Full Accuracy | 46.25% |
| Mean Semantic Similarity | 0.6785 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 1568

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 68.32% | 48.99% | 0.6789 |
| Indravajrā | 22 | 40.91% | 22.73% | 0.6432 |
| Mālinī | 9 | 33.33% | 11.11% | 0.7064 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.6812 |
| Upendravajrā | 12 | 25.00% | 8.33% | 0.6654 |
| Vasantatilakā | 66 | 28.79% | 12.12% | 0.6748 |
| Vaṃśastha | 18 | 22.22% | 5.56% | 0.6024 |
| Śikhariṇī | 16 | 0.00% | 0.00% | 0.6628 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7968 |
| Śārdūlavikrīḍita | 27 | 11.11% | 3.70% | 0.6950 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_0S-CL1_c2100.csv
