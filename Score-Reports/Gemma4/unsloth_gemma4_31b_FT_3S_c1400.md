## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_3S_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_3S_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 5 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 59.30% |
| Full Accuracy | 37.48% |
| Mean Semantic Similarity | 0.6899 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 5
- Null meters        : 1820

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 62.22% | 39.91% | 0.6910 |
| Indravajrā | 22 | 36.36% | 13.64% | 0.6890 |
| Mālinī | 9 | 0.00% | 0.00% | 0.6213 |
| Sragdharā | 21 | 9.52% | 4.76% | 0.6076 |
| Upendravajrā | 12 | 33.33% | 8.33% | 0.6526 |
| Vasantatilakā | 66 | 27.27% | 4.55% | 0.6965 |
| Vaṃśastha | 18 | 5.56% | 0.00% | 0.6887 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6714 |
| Śālinī | 7 | 14.29% | 0.00% | 0.6707 |
| Śārdūlavikrīḍita | 27 | 11.11% | 0.00% | 0.6882 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_3S_c1400.csv
