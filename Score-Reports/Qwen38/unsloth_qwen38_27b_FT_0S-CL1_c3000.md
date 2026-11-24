## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_0S-CL1_c3000.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_0S-CL1_c3000.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 5 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 66.74% |
| Full Accuracy | 47.69% |
| Mean Semantic Similarity | 0.6551 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 5
- Null meters        : 1522

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 70.27% | 50.79% | 0.6571 |
| Indravajrā | 22 | 36.36% | 13.64% | 0.6251 |
| Mālinī | 9 | 11.11% | 11.11% | 0.6456 |
| Sragdharā | 21 | 9.52% | 0.00% | 0.5946 |
| Upendravajrā | 12 | 25.00% | 16.67% | 0.5869 |
| Vasantatilakā | 66 | 21.21% | 6.06% | 0.6319 |
| Vaṃśastha | 18 | 5.56% | 0.00% | 0.5749 |
| Śikhariṇī | 16 | 18.75% | 0.00% | 0.6182 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7745 |
| Śārdūlavikrīḍita | 27 | 14.81% | 0.00% | 0.6614 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_0S-CL1_c3000.csv
