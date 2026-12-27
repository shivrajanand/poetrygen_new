## FILE DETAILS
------------------------------
- FILEPATH: /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/qwen38-27B-grpo-FT-c2310.csv
- INPUT_COL: hi
- GROUND_TRUTH: meter_cd
- GROUND_TRUTH_SYLLABLES: syllable_count
- PRED_COL: model_out
- PRED_METER: out_meter
- PRED_SYLLABLES: pred_syllable_count

Problematic rows saved to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/qwen38-27B-grpo-FT-c2310.csv.
Letter '5' is ignored because models sometimes use it for avagraha (ऽ).
Marked 1 rows as 'problem' in 'out_meter'.
Detecting meters:   0%|          | 0/2919 [00:00<?, ?it/s]Detecting meters:   3%|▎         | 94/2919 [00:00<00:03, 921.24it/s]Detecting meters:   6%|▋         | 187/2919 [00:00<00:03, 716.40it/s]Detecting meters:   9%|▉         | 262/2919 [00:00<00:03, 728.15it/s]Detecting meters:  12%|█▏        | 352/2919 [00:00<00:03, 770.12it/s]Detecting meters:  15%|█▍        | 436/2919 [00:00<00:03, 792.84it/s]Detecting meters:  18%|█▊        | 518/2919 [00:00<00:03, 800.09it/s]Detecting meters:  21%|██        | 616/2919 [00:00<00:02, 856.49it/s]Detecting meters:  24%|██▍       | 703/2919 [00:00<00:02, 745.59it/s]Detecting meters:  27%|██▋       | 800/2919 [00:01<00:02, 804.65it/s]Detecting meters:  30%|███       | 884/2919 [00:01<00:02, 753.14it/s]Detecting meters:  33%|███▎      | 965/2919 [00:01<00:02, 745.20it/s]Detecting meters:  36%|███▌      | 1042/2919 [00:01<00:02, 673.75it/s]Detecting meters:  38%|███▊      | 1112/2919 [00:01<00:02, 665.06it/s]Detecting meters:  41%|████      | 1195/2919 [00:01<00:02, 708.50it/s]Detecting meters:  43%|████▎     | 1268/2919 [00:01<00:02, 659.89it/s]Detecting meters:  46%|████▌     | 1342/2919 [00:01<00:02, 681.01it/s]Detecting meters:  48%|████▊     | 1412/2919 [00:01<00:02, 680.42it/s]Detecting meters:  51%|█████     | 1481/2919 [00:02<00:02, 648.02it/s]Detecting meters:  53%|█████▎    | 1547/2919 [00:02<00:02, 600.76it/s]Detecting meters:  55%|█████▌    | 1609/2919 [00:02<00:02, 507.56it/s]Detecting meters:  57%|█████▋    | 1663/2919 [00:02<00:02, 510.59it/s]Detecting meters:  60%|█████▉    | 1737/2919 [00:02<00:02, 558.43it/s]Detecting meters:  62%|██████▏   | 1816/2919 [00:02<00:01, 618.84it/s]Detecting meters:  64%|██████▍   | 1882/2919 [00:02<00:01, 628.66it/s]Detecting meters:  67%|██████▋   | 1947/2919 [00:02<00:01, 593.60it/s]Detecting meters:  69%|██████▉   | 2020/2919 [00:03<00:01, 601.96it/s]Detecting meters:  71%|███████▏  | 2085/2919 [00:03<00:01, 614.61it/s]Detecting meters:  74%|███████▎  | 2149/2919 [00:03<00:01, 621.44it/s]Detecting meters:  76%|███████▌  | 2223/2919 [00:03<00:01, 643.80it/s]Detecting meters:  78%|███████▊  | 2288/2919 [00:03<00:01, 618.77it/s]Detecting meters:  81%|████████  | 2366/2919 [00:03<00:00, 664.07it/s]Detecting meters:  85%|████████▍ | 2472/2919 [00:03<00:00, 777.03it/s]Detecting meters:  88%|████████▊ | 2564/2919 [00:03<00:00, 799.34it/s]Detecting meters:  91%|█████████ | 2650/2919 [00:03<00:00, 816.36it/s]Detecting meters:  95%|█████████▍| 2761/2919 [00:03<00:00, 900.80it/s]Detecting meters:  98%|█████████▊| 2852/2919 [00:04<00:00, 823.48it/s]Detecting meters: 100%|██████████| 2919/2919 [00:04<00:00, 698.86it/s]
Loading weights:   0%|          | 0/391 [00:00<?, ?it/s]Loading weights: 100%|██████████| 391/391 [00:00<00:00, 8820.90it/s]

## Overall Evaluation

| Metric | Value |
|--------|------:|
| Half Accuracy | 86.78% |
| Full Accuracy | 82.49% |
| Mean Semantic Similarity | 0.6924 |

(supporting detail)
- Total samples      : 2919
- Problem rows       : 1
- Null meters        : 510

## Meter-wise Evaluation

| Meter | Samples | Half Accuracy | Full Accuracy | Mean Semantic Similarity |
|-------|--------:|--------------:|--------------:|-------------------------:|
| Anuṣṭubh | 2721 | 88.79% | 86.11% | 0.6966 |
| Indravajrā | 22 | 77.27% | 54.55% | 0.6585 |
| Mālinī | 9 | 55.56% | 33.33% | 0.6800 |
| Sragdharā | 21 | 19.05% | 9.52% | 0.6598 |
| Upendravajrā | 12 | 83.33% | 33.33% | 0.6193 |
| Vasantatilakā | 66 | 78.79% | 46.97% | 0.6309 |
| Vaṃśastha | 18 | 94.44% | 66.67% | 0.5303 |
| Śikhariṇī | 16 | 31.25% | 6.25% | 0.6124 |
| Śālinī | 7 | 28.57% | 0.00% | 0.7239 |
| Śārdūlavikrīḍita | 27 | 18.52% | 0.00% | 0.6642 |

All score/semsim updates saved back to /home/shivraj-pg/poetrygen_new/Outputs/Qwen3_8/qwen38-27B-grpo-FT-c2310.csv
