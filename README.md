# DABM-Net

DABM-Net detects telecom fraud by combining an hour–date behavioral tensor with
a vector of user-level context features. The default configuration uses eight
temporal channels covering call and SMS counts by type, call duration, and
distinct contact counts, plus ten global features including regional diversity,
data usage, and average revenue per user (ARPU) statistics.

DSFF uses each user's global context to reweight the temporal features. CBMC
combines activity levels, temporal changes, and local deviations into an
anomaly-aware hour–date matrix.
DTTI-Net adaptively combines patterns across consecutive hours and across days
at the same hour, along with the discrepancy between the two representations,
to estimate each user's fraud probability.

## Dataset Information

### Data source and availability
The datasets are available in the:
[dataset release](https://github.com/codeatong/dabm/releases/tag/data-v1.0). \
https://github.com/codeatong/dabm/dataset



### Dataset overview

| Item | Value |
|---|---|
| Users | 6,106 |
| Non-fraud users | 4,144 |
| Fraud users | 1,962 |
| Labels | 0 = non-fraud; 1 = fraud |
| Observation period | August 1, 2019–March 31, 2020 |

## Code Information

| File | Description |
|---|---|
| `train_dabm_net.py` | Model training and evaluation |
| `dabm/data_process.py` | Temporal tensor and metadata construction |
| `dabm/dsff.py` | Normalization and Dual-Scale Feature Fusion |
| `dabm/cbmc.py` | Temporal behavior matrix construction |
| `dabm/dtti_net.py` | Dual-topology temporal interaction and classification |
| `requirements.txt` | Python dependencies and versions |


## Usage Instructions---Running the code

Run the commands from the repository root.

### 1. Install dependencies
<!--
Use Python 3.8.19.
python3.8 -m venv .venv
source .venv/bin/activate
-->
```bash
python -m pip install -r requirements.txt
```

### 2. Prepare the data
Use the dataset files in the `dataset/` and data-v1.0 directory , then run the code for data processing.
 

<!--Place `voc_merge_all.csv` (calls), `train_sms.csv` (SMS), and
`all_feat_new.csv` (user features and labels) in `dataset/`.
-->
<!--
python -m dabm.data_process \
  --temporal-output dataset/calendar_temporal_tensor.npy \
  --metadata-output dataset/calendar_metadata.npz
-->

```bash
python -m dabm.data_process
```
The command generates:

- `calendar_temporal_tensor.npy`: raw aggregated temporal features
  with shape `[N, 8, 24, 244]`.
- `calendar_metadata.npz`: user identifiers, labels, global features,
  feature names, and preprocessing metadata.

If both files have already been generated using the same data and
configuration, proceed directly to training. The tensor and metadata
must preserve the same user ordering.
If you already have both generated files in `dataset/`, go directly to training.

### 3. Train and evaluate
Execute the following command to train the model, and you will obtain the final result. 
The parameter settings have been provided in the article. 
You can also adjust the parameters and re-train the model.

<!--Run the 80/20 telecom experiment with seed 42. The trainer evaluates the
final checkpoint on the held-out test users automatically. -->
<!--python -m dabm.train_dabm_net \
  --temporal-path dataset/calendar_temporal_tensor.npy \
  --metadata-path dataset/calendar_metadata.npz \
  --protocol train80 --seed 42 --split-seed 42 \
  --target-training-instances 12000 --test-time-views 3 \
  --device cuda --output-dir runs/seed_42 
  -->
```bash
python train_dabm_net.py \
  --protocol train80 \
  --epochs 500 \
  --batch-size 16 \
  --learning-rate 1e-4 \
  --weight-decay 1e-5 
```
The split is stratified by label. This example uses no training-set
expansion and one test-time view per user.

The `train80` protocol has no separate validation partition and uses
the checkpoint from the predefined final epoch. Test metrics logged
during training are not used by the script to select the checkpoint.

Evaluation is performed automatically after training. The reported
metrics include Accuracy, Precision, Recall, F1-score, and ROC-AUC.

Use the configuration associated with the manuscript's final results
when reproducing the reported experiments.

To view all available arguments:

```bash
python train_dabm_net.py --help
python -m dabm.data_process --help
```

### 4. View the results
The result after running will be saved in the specified path (if specified), 
and a corresponding csv file will be generated.

<!--Open `runs/seed_42/comparison_summary.csv` for the test metrics. The
`runs/seed_42/train_80_test_20_aug_12000_tta_3/` directory contains
`final_model.pt`, `split_indices.npz`, and `test_predictions.csv`.
-->

## Reproducibility

Use consistent data versions, feature configurations, and user ordering.