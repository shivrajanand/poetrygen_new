## FILE DETAILS
------------------------------
- FILEPATH: Outputs/Qwen3_8/qwen38-27B-grpo-FT-c1540.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to Outputs/Qwen3_8/qwen38-27B-grpo-FT-c1540.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 2 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 93.87% |
| Full Accuracy | 90.68% |
| Mean Semantic Similarity | 0.6865 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 2
- Null meters        : 270

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 96.66% | 94.45% | 0.6904 |
| Indravajrā | 22 | 77.27% | 63.64% | 0.6406 |
| Mālinī | 9 | 44.44% | 33.33% | 0.7212 |
| Sragdharā | 21 | 19.05% | 9.52% | 0.6275 |
| Upendravajrā | 12 | 83.33% | 66.67% | 0.5739 |
| Vasantatilakā | 66 | 77.27% | 54.55% | 0.6284 |
| Vaṃśastha | 18 | 61.11% | 55.56% | 0.5646 |
| Śikhariṇī | 16 | 37.50% | 12.50% | 0.6159 |
| Śālinī | 7 | 57.14% | 14.29% | 0.6657 |
| Śārdūlavikrīḍita | 27 | 11.11% | 3.70% | 0.6830 |

All score/semsim updates saved back to Outputs/Qwen3_8/qwen38-27B-grpo-FT-c1540.csv
