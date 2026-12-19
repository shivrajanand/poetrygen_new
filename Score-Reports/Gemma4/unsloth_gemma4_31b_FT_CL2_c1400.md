## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL2_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL2_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 2 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 49.16% |
| Full Accuracy | 26.17% |
| Mean Semantic Similarity | 0.6786 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 2
- Null meters        : 2153

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 52.00% | 28.00% | 0.6833 |
| Indravajrā | 22 | 22.73% | 4.55% | 0.6694 |
| Mālinī | 9 | 11.11% | 0.00% | 0.5879 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.4418 |
| Upendravajrā | 12 | 8.33% | 0.00% | 0.6528 |
| Vasantatilakā | 66 | 15.15% | 1.52% | 0.6690 |
| Vaṃśastha | 18 | 16.67% | 0.00% | 0.6329 |
| Śikhariṇī | 16 | 0.00% | 0.00% | 0.6330 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7072 |
| Śārdūlavikrīḍita | 27 | 0.00% | 0.00% | 0.5147 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL2_c1400.csv
