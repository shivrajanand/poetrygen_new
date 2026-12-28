## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Phi4/unsloth_phi4_base-UT-0S.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Phi4/unsloth_phi4_base-UT-0S.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 238 rows as 'problem' in 'out_meter'.

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 0.34% |
| Full Accuracy | 0.03% |
| Mean Semantic Similarity | 0.6860 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 238
- Null meters        : 2680

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 0.22% | 0.04% | 0.6834 |
| Indravajrā | 22 | 0.00% | 0.00% | 0.6769 |
| Mālinī | 9 | 0.00% | 0.00% | 0.7002 |
| Sragdharā | 21 | 0.00% | 0.00% | 0.7129 |
| Upendravajrā | 12 | 0.00% | 0.00% | 0.7161 |
| Vasantatilakā | 66 | 4.55% | 0.00% | 0.7398 |
| Vaṃśastha | 18 | 0.00% | 0.00% | 0.7335 |
| Śikhariṇī | 16 | 6.25% | 0.00% | 0.7443 |
| Śālinī | 7 | 0.00% | 0.00% | 0.7546 |
| Śārdūlavikrīḍita | 27 | 0.00% | 0.00% | 0.7093 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Phi4/unsloth_phi4_base-UT-0S.csv
