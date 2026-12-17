## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_1S_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_1S_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 4 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 66.74% |
| Full Accuracy | 48.72% |
| Mean Semantic Similarity | 0.6705 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 4
- Null meters        : 1493

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 70.27% | 52.11% | 0.6717 |
| Indravajrā | 22 | 18.18% | 4.55% | 0.6416 |
| Mālinī | 9 | 11.11% | 11.11% | 0.6966 |
| Sragdharā | 21 | 9.52% | 0.00% | 0.6480 |
| Upendravajrā | 12 | 16.67% | 0.00% | 0.6277 |
| Vasantatilakā | 66 | 28.79% | 3.03% | 0.6524 |
| Vaṃśastha | 18 | 16.67% | 0.00% | 0.6339 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6126 |
| Śālinī | 7 | 28.57% | 0.00% | 0.6909 |
| Śārdūlavikrīḍita | 27 | 7.41% | 0.00% | 0.6948 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_1S_c1400.csv
