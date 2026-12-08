## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 2 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 66.12% |
| Full Accuracy | 48.41% |
| Mean Semantic Similarity | 0.6755 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 2
- Null meters        : 1504

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 69.57% | 51.71% | 0.6771 |
| Indravajrā | 22 | 18.18% | 0.00% | 0.6626 |
| Mālinī | 9 | 22.22% | 11.11% | 0.6826 |
| Sragdharā | 21 | 9.52% | 0.00% | 0.5939 |
| Upendravajrā | 12 | 0.00% | 0.00% | 0.6419 |
| Vasantatilakā | 66 | 31.82% | 4.55% | 0.6721 |
| Vaṃśastha | 18 | 16.67% | 11.11% | 0.6139 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6460 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7148 |
| Śārdūlavikrīḍita | 27 | 14.81% | 0.00% | 0.6577 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S_c1400.csv
