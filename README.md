# IsyaratKu

An educational desktop game for learning the **Indonesian Sign Language (BISINDO)** alphabet. Show a letter to your webcam and the game recognizes it in real time. The interface is in Indonesian.

Undergraduate thesis project: *"Game Edukasi Mengeja Alfabet Bahasa Isyarat Indonesia (BISINDO) Menggunakan Hand Gesture Recognition"*, Information Systems (Game Technology), Universitas Katolik Soegijapranata, Semarang, 2026. **Built with AI assistance**.

## Download (Windows)

Get `IsyaratKu_v1.0_Windows.zip` from the [Releases page](https://github.com/Tejo0/IsyaratKu/releases/latest), extract it, and run `IsyaratKu.exe`. A webcam is required.

<img width="856" height="461" alt="image" src="https://github.com/user-attachments/assets/f1f4eea3-f67b-483c-af14-6999ec44c0f0" />
<img width="856" height="458" alt="image" src="https://github.com/user-attachments/assets/f3e3f3af-7d3f-4060-ab47-2484e2e4226f" />



## Features

- **Dictionary (Kamus A-Z):** hint photos for all 26 letters.
- **Learn mode:** practice one letter at a time. The game says "Benar!" when your sign is recognized, then moves on.
- **Spelling quiz (Kuis Eja Kata):** sign a word letter by letter. Three categories: animals (23 words), fruits (17), and jobs (16), each with a picture hint.
- **Multiple-choice quiz (Kuis Pilihan Ganda):** 20 questions about Deaf culture and BISINDO, answered by signing A, B, C, or D.
- **Low-light warning** when the camera image is too dark.

## How it works

1. **Hand tracking:** MediaPipe Holistic finds both hands and the shoulders in each webcam frame.
2. **Features:** the 21 landmarks of each hand (x, y, z) become 126 numbers per frame. Positions are centered on the midpoint between the shoulders and scaled by shoulder width, so results depend less on camera distance.
3. **Model:** 30 consecutive frames go into a stacked LSTM network built with Keras: three LSTM layers (64, 128, 64 units) with dropout (0.2), two dense layers (64, 32), and a softmax output over 27 classes (A-Z plus a neutral "nothing" gesture). Optimizer: Adam, loss: categorical cross-entropy.
4. **Smoothing:** a sign is accepted only when confidence is above 0.8 and the same prediction repeats for 5 frames in a row.
5. **Interface:** the game screens are built with Kivy.

## Dataset and results

| Item | Value |
| --- | --- |
| Classes | 27 (26 letters + "nothing") |
| Recordings | 30 sequences per class, 30 frames each |
| Total | 810 sequences (24,300 frames) |
| Split | 80% train / 20% test (stratified): 162 test sequences, 6 per class |
| Test accuracy | **98.77%** (160 of 162 correct) |
| Misclassified | J predicted as R, U predicted as O |

Sign references were taken from BISINDO videos. Training used early stopping (patience 30, best weights restored, max 250 epochs).

## Project structure

| File | Purpose |
| --- | --- |
| `main.py` | The game (Kivy app, screens, recognition loop) |
| `isyaratku.kv` | Kivy layout and styling |
| `1_data_collection.py` | Record webcam sequences for a sign |
| `2_model_training.py` | Train the LSTM and save `action.h5` |
| `3_model_test.py` | Test recognition in a plain webcam window |
| `action.h5` | Trained model |
| `assets/` | Fonts, hint images, quiz images |

## Run it

Requires a webcam and **Python 3.11** (tested on Windows).

```bash
git clone https://github.com/Tejo0/IsyaratKu.git
cd IsyaratKu
python -m venv venv
.\venv\Scripts\Activate.ps1      # Windows PowerShell (macOS/Linux: source venv/bin/activate)
python -m pip install -r requirements.txt
python main.py
```

Package versions are pinned on purpose:
- **MediaPipe 0.10.21:** newer versions removed the `mp.solutions` API the game uses.
- **TensorFlow 2.17.1 + tf-keras:** `action.h5` was saved with Keras 2, so `main.py` sets `TF_USE_LEGACY_KERAS=1` before loading it.

## Train on your own signs

```bash
python 1_data_collection.py   # run once per sign, creates the MP_Data folder
python 2_model_training.py    # trains and saves action.h5
python 3_model_test.py        # webcam test window
```

`MP_Data/` is not included in this repository. The list `ALL_ACTIONS` in `main.py` must match the sorted folder names inside `MP_Data` (same order), because the model's outputs follow that order.

## Troubleshooting

- `module 'mediapipe' has no attribute 'solutions'`: you have a newer MediaPipe. Reinstall with `requirements.txt`.
- `Unrecognized keyword arguments passed to LSTM`: Keras 3 is loading the model. Make sure `tf-keras` is installed and `TF_USE_LEGACY_KERAS` is set before TensorFlow is imported.
- Camera opens but nothing is recognized: check lighting and keep your hands around chest level, as in the "Cara Bermain" screen.

## Limitations

- The test set is small (6 sequences per sign), so 98.77% is an estimate with wide uncertainty.
- The same split is used for validation and testing, so the score is slightly optimistic.
- Data was recorded by a small number of people, so accuracy may drop for other users, hand sizes, and lighting.
- Training showed a sudden loss spike around epoch 60. Early stopping restored the best earlier weights.
- BISINDO varies by region, and some signs are visually similar (for example M/N and S/T).

## Future work

- Record data from more people, backgrounds, and lighting conditions.
- Use a separate validation set and report per-class results.
- Add numbers, common words, and sentences.
- Build an Android/iOS version using Kivy's cross-platform support.

## Credits

Hand tracking by [MediaPipe](https://developers.google.com/mediapipe). UI by [Kivy](https://kivy.org). Font: Poppins.
