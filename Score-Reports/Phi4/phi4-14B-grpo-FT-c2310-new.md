## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Phi4/phi4-14B-grpo-FT-c2310-new.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Phi4/phi4-14B-grpo-FT-c2310-new.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 93.70% |
| Full Accuracy | 92.36% |
| Mean Semantic Similarity | 0.6854 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 219

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 97.61% | 97.17% | 0.6898 |
| Indravajrā | 22 | 59.09% | 45.45% | 0.6300 |
| Mālinī | 9 | 22.22% | 11.11% | 0.6503 |
| Sragdharā | 21 | 23.81% | 4.76% | 0.5984 |
| Upendravajrā | 12 | 66.67% | 41.67% | 0.6161 |
| Vasantatilakā | 66 | 63.64% | 43.94% | 0.6136 |
| Vaṃśastha | 18 | 16.67% | 16.67% | 0.6034 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6158 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7572 |
| Śārdūlavikrīḍita | 27 | 18.52% | 11.11% | 0.6590 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Phi4/phi4-14B-grpo-FT-c2310-new.csv
