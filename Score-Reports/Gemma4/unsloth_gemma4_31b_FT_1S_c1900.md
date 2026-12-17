## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_1S_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_1S_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 10 rows as 'problem' in 'out_meter'.


## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 68.52% |
| Full Accuracy | 51.35% |
| Mean Semantic Similarity | 0.6722 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 10
- Null meters        : 1410

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 72.40% | 54.91% | 0.6735 |
| Indravajrā | 22 | 13.64% | 0.00% | 0.6854 |
| Mālinī | 9 | 33.33% | 11.11% | 0.6868 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.6177 |
| Upendravajrā | 12 | 16.67% | 0.00% | 0.6645 |
| Vasantatilakā | 66 | 22.73% | 3.03% | 0.6501 |
| Vaṃśastha | 18 | 16.67% | 5.56% | 0.6449 |
| Śikhariṇī | 16 | 18.75% | 6.25% | 0.5697 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7336 |
| Śārdūlavikrīḍita | 27 | 3.70% | 0.00% | 0.6879 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_1S_c1900.csv
