# Cancer image anomaly detection

Four convolutional autoencoders — brain, breast, lung, skin — that flag medical images as
anomalous by how badly they reconstruct them, served through a Flask app and a Streamlit app.
Originally a master's project; this repository is the cleaned-up version.

> **Research demonstration only.** This is not a medical device. It must not be used for
> diagnosis, screening, or any clinical decision. The models were built for a student project,
> operate on 48×48 images, and have not been validated for any medical purpose.

---

## How it works

Each autoencoder is trained to reconstruct images of healthy tissue. At inference an image is
reconstructed and the mean squared error between input and output is compared against a
per-organ threshold. A large error means the image does not look like what the model learned
to reproduce, and is reported as **Anomalous**.

Both front-ends show the error, the threshold and their ratio, not just the verdict — a ratio
near 1.0 means the call was marginal, which a bare label hides.

### Architecture

All four checkpoints share one architecture, **13,939 parameters** each:

```
input 48×48×3
  Conv 3×3 ×32  same  relu  →  MaxPool 2  → 24
  Conv 3×3 ×16  same  relu  →  MaxPool 2  → 12
  Conv 3×3  ×8  same  relu  →  MaxPool 2  →  6      bottleneck 6×6×8 = 288 values
  Conv 3×3  ×8  same  relu  →  Upsample 2 → 12
  Conv 3×3 ×16  same  relu  →  Upsample 2 → 24
  Conv 3×3 ×32  same  relu  →  Upsample 2 → 48
  Conv 3×3  ×3  same  sigmoid
```

That is a 24× compression through the bottleneck. One layer is named
`Conv7_Decoder_without_padding`; the name is wrong — the checkpoint declares `same` padding,
like every other convolution. `tests/test_parity.py` asserts this so the misnomer cannot
mislead anyone again.

**Colour space matters.** The models were trained on images converted to CIE Lab by OpenCV and
then divided by 255 — not RGB. Feeding RGB produces reconstruction errors that are not
comparable to the thresholds. `src/preprocess.py` reproduces the original pipeline exactly.

### No TensorFlow required

The checkpoints are Keras 2.3.1 HDF5 files. Rather than pin the project to a 2019 stack,
`src/cae.py` reads the weights with `h5py` and runs the forward pass in PyTorch. The
architecture is small and fully specified by the checkpoint's own `model_config`, so this is
exact rather than approximate — `tests/test_parity.py` compares against Keras numerically when
TensorFlow happens to be installed, and otherwise checks the declared architecture, parameter
count, output shape and output range.

## Provenance: what this repository does not contain

Being direct about this, because it affects how the numbers should be read.

The original **training code and training data were not preserved**. What survives is the four
checkpoints and the serving code. As a result:

- The accuracy figures in the checkpoint filenames (`CAE_98_skin`, `CAE_89%_breast`,
  `CAE_87%_brain`, `CAE_85%_lungs`) **cannot be reproduced or verified from anything here**.
  They are kept in the filenames as a historical record, not as a claim. Do not cite them.
- The datasets those figures were measured on are unknown.
- The models cannot be retrained from this repository as it stands.

### Thresholds and what they are worth

| organ | threshold |
|---|---|
| brain | 0.01145 |
| breast | 0.003288 |
| lung | 0.005264 |
| skin | 0.002203 |

These are inherited from the original project and **nothing here derives them**. How they were
chosen is not recorded. They are almost certainly percentiles of reconstruction error on some
validation set, but that is an inference, not a fact. Treat them as provisional.

## External validation

Because the original data is unrecoverable, the honest option is not reproduction but external
validation: run the existing checkpoints against public datasets and report what happens.
`notebooks/kaggle_external_validation.ipynb` does this on Kaggle.

It reports **AUROC and average precision**, which do not depend on the threshold and therefore
answer "does reconstruction error separate these classes at all?", separately from accuracy at
the deployed threshold, which answers "is the cut-off in the right place?". The filenames
conflate those two questions; they are not the same.

The notebook auto-discovers whatever datasets are attached, prints an inventory for you to
check before computing anything, and filters BUSI's `_mask.png` segmentation files. Candidate
datasets: `subhajournal/busi-breast-ultrasound-images-dataset` (normal / benign / malignant)
and `adityamahimkar/iqothnccd-lung-cancer-dataset`.

`evaluate.py` runs the same analysis from the command line:

```bash
python evaluate.py --model "models/CAE_89%_breast_model_18_08.h5" \
                   --normal data/BUSI/normal \
                   --abnormal data/BUSI/malignant data/BUSI/benign \
                   --app-threshold 0.003288 --out results/breast.json
```

> **Results: not yet filled in.** This section will carry the measured AUROC per organ once the
> notebook has been run on the real datasets. Until then this repository makes no performance
> claim at all, which is the correct state for it to be in.

## Layout

```
app.py                                  Flask front-end
app2.py                                 Streamlit front-end (the hosted demo)
evaluate.py                             command-line evaluation
src/cae.py                              weight loading + PyTorch inference
src/preprocess.py                       Lab conversion and resizing, matching the original
src/config.py                           organs, thresholds, limits, disclaimer
models/*.h5                             the four Keras checkpoints
notebooks/kaggle_external_validation.ipynb
tests/test_parity.py
templates/, static/                     Flask views and stylesheet
```

## Running it

```bash
pip install -r requirements.txt

python app.py              # Flask, http://127.0.0.1:7000
streamlit run app2.py      # Streamlit
python tests/test_parity.py
```

Deployment uses `gunicorn app:app` (see `Procfile`).

## Limitations

1. **48×48 inputs.** Most diagnostic texture is destroyed before the model sees anything. This
   bounds what any architecture could achieve at this resolution, independently of training.
2. **13,939 parameters.** Teaching scale, not clinical scale.
3. **Anomaly detection is not classification.** The models were trained to reconstruct, not to
   discriminate, so a high error means "unusual", which is not the same as "malignant".
4. **Single threshold per organ.** No calibration, no confidence, no abstention. The ratio
   shown in the UI is the closest thing to a confidence signal here.
5. **Unknown training distribution**, so any evaluation on new data confounds model quality
   with dataset shift.

## Licence

MIT — see `LICENSE`.
