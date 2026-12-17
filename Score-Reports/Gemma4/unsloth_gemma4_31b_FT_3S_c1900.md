## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_3S_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_3S_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 5 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 69.82% |
| Full Accuracy | 49.54% |
| Mean Semantic Similarity | 0.6730 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 5
- Null meters        : 1468

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 72.58% | 52.48% | 0.6747 |
| Indravajrā | 22 | 40.91% | 13.64% | 0.6920 |
| Mālinī | 9 | 22.22% | 11.11% | 0.6785 |
| Sragdharā | 21 | 4.76% | 0.00% | 0.5949 |
| Upendravajrā | 12 | 33.33% | 25.00% | 0.6135 |
| Vasantatilakā | 66 | 48.48% | 12.12% | 0.6444 |
| Vaṃśastha | 18 | 44.44% | 11.11% | 0.6340 |
| Śikhariṇī | 16 | 12.50% | 0.00% | 0.6256 |
| Śālinī | 7 | 28.57% | 14.29% | 0.7071 |
| Śārdūlavikrīḍita | 27 | 11.11% | 0.00% | 0.6875 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_3S_c1900.csv
