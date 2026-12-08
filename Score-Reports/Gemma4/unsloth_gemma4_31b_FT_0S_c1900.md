## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S_c1900.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S_c1900.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 6 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 67.83% |
| Full Accuracy | 49.13% |
| Mean Semantic Similarity | 0.6740 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 6
- Null meters        : 1479

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 71.26% | 52.41% | 0.6751 |
| Indravajrā | 22 | 31.82% | 4.55% | 0.6722 |
| Mālinī | 9 | 11.11% | 11.11% | 0.7159 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.6498 |
| Upendravajrā | 12 | 41.67% | 8.33% | 0.6221 |
| Vasantatilakā | 66 | 31.82% | 4.55% | 0.6548 |
| Vaṃśastha | 18 | 5.56% | 0.00% | 0.6484 |
| Śikhariṇī | 16 | 6.25% | 6.25% | 0.6318 |
| Śālinī | 7 | 28.57% | 0.00% | 0.6372 |
| Śārdūlavikrīḍita | 27 | 11.11% | 3.70% | 0.6974 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_0S_c1900.csv
