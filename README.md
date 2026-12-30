# Spoken digit recognition

Which digit did the speaker say? [Open the notebook](40_Code.ipynb) to see how a one-second recording becomes a prediction from 0 to 9. A convolutional network learns patterns in the sound spectrum, then a bidirectional GRU tracks how those patterns change over time.

**Status** · Completed EE708 team project, Group 40, IIT Kanpur.

## Training run

The notebook trained on **37,800 labelled clips** and generated **16,200 test predictions**. Average training loss fell from 1.1672 to 0.8283 over 20 epochs.

![Training loss drops sharply in the first five epochs and then declines more slowly through epoch 20.](docs/training-loss.png)

> [!IMPORTANT]
> The reported macro F1 of 0.9998 measures performance on the training clips with augmentation disabled. The notebook uses those same clips to choose the checkpoint. Performance on unseen speakers or clips remains unverified.

## From audio to a digit

```mermaid
flowchart TD
    A["1 second of mono audio at 16 kHz"] --> B["Log-Mel spectrum and two delta channels"]
    B --> C["Residual CNN with channel attention"]
    C --> D["Two-layer bidirectional GRU"]
    D --> E["Temporal mean and 10 digit scores"]
```

- **Input** · Each clip is resampled, then padded or trimmed to 16,000 samples. The log-Mel spectrum and its first and second temporal differences form a 3 × 128 × 101 tensor.
- **Training** · The loader masks time and frequency bands on the Mel channel and standardises each channel separately. Training uses Mixup, label smoothing, AdamW and a cosine learning rate schedule.
- **Prediction** · The network combines residual blocks with squeeze-and-excitation attention. The classifier uses the mean of the GRU outputs across time.

## Run on Kaggle

1. Import `40_Code.ipynb` into a fresh Kaggle notebook. A GPU is recommended. The code falls back to CPU when CUDA is unavailable.
2. Attach the `digitrecognition-ee708` competition data using an account with access. Recordings and model weights are excluded from this repository.
3. Check the layout below. Every training ID needs a matching WAV file. The loader skips missing files, which can misalign features and labels.
4. Skip the optional file listing in the first cell. Run the main cell to build features, train, evaluate and write predictions.
5. Open `/kaggle/working/submission.csv` and check the `id` and `label` columns against the test filenames.

<details>
<summary>Input folders, dependencies and generated files</summary>

```text
/kaggle/input/competitions/digitrecognition-ee708/
├── train.csv                     # id, label
├── train_audio/train_audio/      # <id>.wav
└── test_audio/test_audio/        # <id>.wav
```

The saved run used Python 3.12. It imports PyTorch, librosa, NumPy, pandas, scikit-learn, Matplotlib, seaborn and tqdm. If the runtime lacks a dependency, install it in a setup cell before training.

```python
%pip install torch librosa numpy pandas scikit-learn matplotlib seaborn tqdm
```

Under `/kaggle/working/`, the notebook writes `mel_cache_v2/`, `best_model.pt`, `confusion_matrix.png` and `submission.csv`. Start with an empty cache when the inputs or file order change. The cache uses fixed filenames and test IDs follow directory order.

</details>

## Repository layout

| File | Contents |
| --- | --- |
| [40_Code.ipynb](40_Code.ipynb) | Feature extraction, model, training log and predictions |
| `docs/training-loss.png` | Plot drawn from the 20 saved epoch losses |
