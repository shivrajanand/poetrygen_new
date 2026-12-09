## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S-r64_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S-r64_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 4 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 64.71% |
| Full Accuracy | 49.85% |
| Mean Semantic Similarity | 0.6747 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 4
- Null meters        : 1460

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 68.43% | 53.29% | 0.6760 |
| Indravajrā | 22 | 18.18% | 4.55% | 0.6585 |
| Mālinī | 9 | 11.11% | 11.11% | 0.6613 |
| Sragdharā | 21 | 9.52% | 0.00% | 0.6297 |
| Upendravajrā | 12 | 16.67% | 0.00% | 0.6641 |
| Vasantatilakā | 66 | 13.64% | 3.03% | 0.6559 |
| Vaṃśastha | 18 | 11.11% | 0.00% | 0.6787 |
| Śikhariṇī | 16 | 12.50% | 0.00% | 0.6546 |
| Śālinī | 7 | 14.29% | 0.00% | 0.7258 |
| Śārdūlavikrīḍita | 27 | 14.81% | 3.70% | 0.6338 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S-r64_c1900.csv
