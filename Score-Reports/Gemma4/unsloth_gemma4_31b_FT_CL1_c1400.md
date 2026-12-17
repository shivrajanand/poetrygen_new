## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL1_c1400.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL1_c1400.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 50.87% |
| Full Accuracy | 26.55% |
| Mean Semantic Similarity | 0.6874 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 2143

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 53.69% | 28.26% | 0.6901 |
| Indravajrā | 22 | 9.09% | 9.09% | 0.6531 |
| Mālinī | 9 | 0.00% | 0.00% | 0.7067 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.5464 |
| Upendravajrā | 12 | 25.00% | 0.00% | 0.6541 |
| Vasantatilakā | 66 | 19.70% | 6.06% | 0.6953 |
| Vaṃśastha | 18 | 27.78% | 0.00% | 0.6182 |
| Śikhariṇī | 16 | 0.00% | 0.00% | 0.6271 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7580 |
| Śārdūlavikrīḍita | 27 | 3.70% | 0.00% | 0.5981 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Gemma4/unsloth_gemma4_31b_FT_CL1_c1400.csv
