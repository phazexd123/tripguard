# TripGuard ML: Travel Disruption Risk Prediction Using MLP and TabNet

## Project Description

Unexpected hotel cancellations and flight delays disrupt travel plans and operations. This project predicts both booking cancellation risk and flight delay risk using deep learning models and serves them in a cyber-terminal Streamlit web app.

**Dataset:** Hotel Booking Demand dataset (`data/raw/hotel_bookings.csv`).

* Cancellation models are trained directly on real hotel reservation records.

* Delay models use a `hotel_bookings_proxy` schema derived from `data/raw/hotel_bookings.csv` rather than live ATC flight-delay telemetry.

## Installation

```
git clone https://github.com/phazexd123/tripguard.git
cd tripguard
pip install pdm
pdm install
pdm run streamlit run src/tripguard_app.py

```

Without PDM: `pip install -r src/requirements.txt` then `streamlit run src/tripguard_app.py`.

On Windows, you can also run:
.\\scripts\\run_tripguard.ps1

## Models

* **MLP (Keras/TensorFlow)**: feedforward neural network with BatchNormalization and Dropout layers.

* **TabNet (PyTorch TabNet)**: attentive tabular neural network for structured booking and route features.

* **Ensemble**: unweighted mean probability across loaded TabNet and MLP models with an adjustable decision threshold (`0.10`–`0.90`).

## Results (delay proxy test set, 5,000 rows)

| Model | data_source | auc | accuracy | precision | recall | f1 | tn | fp | fn | tp | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| mlp | hotel_bookings_proxy:data\\raw\\hotel_bookings.csv | 0.8811 | 0.8170 | 0.9873 | 0.6772 | 0.8034 | 2216 | 24 | 891 | 1869 | 
| tabnet | hotel_bookings_proxy:data\\raw\\hotel_bookings.csv | 0.8846 | 0.8174 | 0.9936 | 0.6736 | 0.8029 | 2228 | 12 | 901 | 1859 | 

![Test Comparison](C:\Users\User\Documents\Dashboar UAP\assets\Screenshot 2026-12-29 114754.png)
![TabNet and MLP Confusion Matrices](C:\Users\User\Documents\Dashboar UAP\assets\Screenshot 2026-12-29 113006.png)

![Test Comparison](assets/comparison model.png)
![TabNet and MLP Confusion Matrices](assets/comparison matrix.png)

Best delay model by AUC: **delay_tabnet** (`0.8846`). Best delay model by F1: **delay_mlp** (`0.8034`).Limitations

## Live Demo

https://YOUR-APP.streamlit.app
