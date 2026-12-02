## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_CL2_c2600.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_CL2_c2600.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 69.99% |
| Full Accuracy | 51.56% |
| Mean Semantic Similarity | 0.6774 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 1413

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 73.36% | 54.76% | 0.6773 |
| Indravajrā | 22 | 40.91% | 13.64% | 0.6978 |
| Mālinī | 9 | 22.22% | 22.22% | 0.7079 |
| Sragdharā | 21 | 14.29% | 0.00% | 0.6698 |
| Upendravajrā | 12 | 41.67% | 16.67% | 0.6638 |
| Vasantatilakā | 66 | 34.85% | 12.12% | 0.6712 |
| Vaṃśastha | 18 | 11.11% | 0.00% | 0.6358 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.6955 |
| Śālinī | 7 | 14.29% | 0.00% | 0.7892 |
| Śārdūlavikrīḍita | 27 | 3.70% | 0.00% | 0.6767 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/unsloth_qwen38_27b_FT_CL2_c2600.csv
