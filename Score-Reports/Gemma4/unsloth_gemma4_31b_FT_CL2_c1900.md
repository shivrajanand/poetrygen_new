## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL2_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL2_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 2 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 62.42% |
| Full Accuracy | 43.58% |
| Mean Semantic Similarity | 0.6832 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 2
- Null meters        : 1645

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 65.75% | 46.42% | 0.6844 |
| Indravajrā | 22 | 18.18% | 9.09% | 0.6780 |
| Mālinī | 9 | 22.22% | 22.22% | 0.6608 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.6195 |
| Upendravajrā | 12 | 25.00% | 16.67% | 0.6885 |
| Vasantatilakā | 66 | 28.79% | 4.55% | 0.6851 |
| Vaṃśastha | 18 | 11.11% | 0.00% | 0.6575 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6215 |
| Śālinī | 7 | 14.29% | 0.00% | 0.7124 |
| Śārdūlavikrīḍita | 27 | 3.70% | 0.00% | 0.6593 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL2_c1900.csv
