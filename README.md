# Waterfetcher

A webcam-based handwashing game prototype built with OpenCV and MediaPipe. It tracks up to two hands, awards points for two proximity-based gestures, and displays a timer and session result.

> This is an experimental demo. Its gesture checks do not verify that hands are clean or that proper handwashing technique was performed.

## Setup

- Python with support for the packages listed in `requirements.txt`
- A webcam
- A graphical desktop environment

Install dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
```

On Windows, if `python` is not available, use `py` in its place.

## Run the webcam game

```bash
python webcam_test.py
```

Allow the program to access your camera. The game opens a full-screen window and mirrors the camera image. It starts when it detects hands and targets a 20-second session. The displayed score increases when the script detects the configured fingertip and palm-proximity gestures. If no hands are detected for more than 3 seconds after the session starts, the mission fails. Press **Q** to quit.

## Training script

`train_handwash.py` is a TensorFlow/Keras training script, but it is not currently self-contained: it imports `classify_dataset.py`, `dataset_utilities.py`, and `generator_timedistributed.py`, which are not included in this repository. It also expects preprocessed training and test data under `kaggle-dataset-6classes-preprocessed/frames/`. Supply those modules and data before attempting training.

Training can generate model files and may require substantial disk space and compute. Do not commit datasets or generated model artifacts unless you intend to publish them.

## Project files

- `webcam_test.py` — webcam hand-tracking game
- `train_handwash.py` — model training workflow (requires the external project modules and dataset described above)
- `requirements.txt` — Python dependencies
