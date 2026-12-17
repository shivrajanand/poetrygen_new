## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL1_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL1_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 61.39% |
| Full Accuracy | 41.25% |
| Mean Semantic Similarity | 0.6821 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 1714

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 64.87% | 43.99% | 0.6841 |
| Indravajrā | 22 | 22.73% | 4.55% | 0.6718 |
| Mālinī | 9 | 22.22% | 11.11% | 0.7050 |
| Sragdharā | 21 | 4.76% | 0.00% | 0.5695 |
| Upendravajrā | 12 | 33.33% | 25.00% | 0.6626 |
| Vasantatilakā | 66 | 16.67% | 3.03% | 0.6739 |
| Vaṃśastha | 18 | 5.56% | 0.00% | 0.6614 |
| Śikhariṇī | 16 | 0.00% | 0.00% | 0.6076 |
| Śālinī | 7 | 14.29% | 0.00% | 0.7283 |
| Śārdūlavikrīḍita | 27 | 7.41% | 0.00% | 0.6412 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL1_c1900.csv
