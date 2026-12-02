## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen/Outputs/Phi4/Phi4-14B-upsampled-copy_FT-c785.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen/Outputs/Phi4/Phi4-14B-upsampled-copy_FT-c785.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 8 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 15.79% |
| Full Accuracy | 8.39% |
| Mean Semantic Similarity | 0.6338 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 8
- Null meters        : 2666

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 16.32% | 8.75% | 0.6332 |
| Indravajrā | 22 | 18.18% | 13.64% | 0.6482 |
| Mālinī | 9 | 11.11% | 11.11% | 0.6905 |
| Sragdharā | 21 | 4.76% | 0.00% | 0.6224 |
| Upendravajrā | 12 | 25.00% | 16.67% | 0.6757 |
| Vasantatilakā | 66 | 6.06% | 0.00% | 0.6510 |
| Vaṃśastha | 18 | 11.11% | 0.00% | 0.6010 |
| Śikhariṇī | 16 | 0.00% | 0.00% | 0.5731 |
| Śālinī | 7 | 0.00% | 0.00% | 0.6900 |
| Śārdūlavikrīḍita | 27 | 7.41% | 3.70% | 0.6603 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen/Outputs/Phi4/Phi4-14B-upsampled-copy_FT-c785.csv
