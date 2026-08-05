# Predictive Maintenance via Acoustic Anomaly Detection
This repository contains an unsupervised machine learning pipeline designed to detect mechanical failures in industrial machinery using purely acoustic data. By learning the "healthy" acoustic signature of a machine, the model can identify structural damage, friction, or operational wear without requiring historical failure data.

The project evaluates four different industrial fan motors from the MIMII Dataset (used in the DCASE 2020 Challenge). By optimizing the feature extraction pipeline and bottleneck capacity, this model significantly outperforms standard unsupervised baselines.

## Key Features & Methodology
**Unsupervised Learning:** Uses machine-specific Dense Autoencoders to reconstruct normal sounds. Anomalies are detected by measuring the reconstruction error (Mean Squared Error).

**Acoustic Feature Engineering:** Converts raw .wav audio into Log-Mel Spectrograms (n_fft=1024, n_mels=128).

**Temporal Context:** Slices the audio into 5-frame rolling windows, capturing the dynamic mechanical rhythm rather than static frequency snapshots.

**Explainable AI (XAI):**
Implements Latent Space visualization (PCA & t-SNE) to prove manifold separation.
Utilizes 90th-percentile temporal spike detection to pinpoint the exact milliseconds a failure occurs.

## Results
By completely removing Batch Normalization (which masks critical absolute amplitude shifts) and tuning the bottleneck layer to 8 neurons, the model achieves the following ROC-AUC scores, outperforming standard challenge baselines:

*Machine id_06: 0.87 AUC*

*Machine id_02: 0.81 AUC*

*Machine id_04: 0.62 AUC*

*Machine id_00: 0.53 AUC*

## How to Run
**Option 1: Run on Kaggle**

Because the dataset is over 4GB, the easiest way to reproduce these results is through Kaggle.

**1.** Download `predictive-maintenance-acoustic-anomaly.ipynb`.

**2.** Go to Kaggle and click New Notebook.

**3.** Go to File > Import Notebook and upload the `.ipynb` file.

**4.** On the right panel, click Add Data, search for `predictive-maintenance-acoustic-anomaly.ipynb`, and add it to the environment.

**5.** Click Run All. The first cell contains a `!wget` command that will automatically download and extract the MIMII dataset directly into your Kaggle environment.

**Option 2: Run Locally**

If you want to run this on your local machine:

1. Clone this repository:
   ```bash
   git clone [https://github.com/ErenYrdmc/predictive-maintenance-acoustic-anomaly.git]
   cd predictive-maintenance-acoustic-anomaly

2. Install the required dependencies:
   ```bash
   pip install numpy pandas librosa scikit-learn tensorflow matplotlib tqdm

3. Download the MIMII dataset manually (or let the `!wget` command in the first cell do it).

4. Launch Jupyter Notebook and run the cells:
   ```bash
   jupyter notebook predictive-maintenance-acoustic-anomaly.ipynb
