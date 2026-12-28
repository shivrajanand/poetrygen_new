## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/qwen38-27B-base-0S.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/qwen38-27B-base-0S.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 2919 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 0.00% |
| Full Accuracy | 0.00% |
| Mean Semantic Similarity | 0.6246 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 2919
- Null meters        : 0

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 0.00% | 0.00% | 0.6204 |
| Indravajrā | 22 | 0.00% | 0.00% | 0.6554 |
| Mālinī | 9 | 0.00% | 0.00% | 0.7229 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.6610 |
| Upendravajrā | 12 | 0.00% | 0.00% | 0.6444 |
| Vasantatilakā | 66 | 0.00% | 0.00% | 0.7044 |
| Vaṃśastha | 18 | 0.00% | 0.00% | 0.6744 |
| Śikhariṇī | 16 | 0.00% | 0.00% | 0.6628 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7151 |
| Śārdūlavikrīḍita | 27 | 0.00% | 0.00% | 0.6767 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/qwen38-27B-base-0S.csv
