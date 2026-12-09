## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S-r64_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S-r64_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 61.12% |
| Full Accuracy | 42.89% |
| Mean Semantic Similarity | 0.6850 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 1666

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 64.72% | 45.94% | 0.6853 |
| Indravajrā | 22 | 27.27% | 0.00% | 0.6743 |
| Mālinī | 9 | 11.11% | 11.11% | 0.7532 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.6322 |
| Upendravajrā | 12 | 0.00% | 0.00% | 0.6850 |
| Vasantatilakā | 66 | 16.67% | 1.52% | 0.6870 |
| Vaṃśastha | 18 | 0.00% | 0.00% | 0.6410 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.7095 |
| Śālinī | 7 | 14.29% | 0.00% | 0.6397 |
| Śārdūlavikrīḍita | 27 | 11.11% | 0.00% | 0.7038 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S-r64_c1400.csv
