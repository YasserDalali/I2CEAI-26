#!/usr/bin/env python3
"""
PPE Detection — YOLOv8 & YOLOv4 Research Entry Point
=====================================================

Setup (no training):
    ./setup.sh
    python yolo.py                  # same as: python run_experiment.py --stage setup

Google Colab (GPU training):
    Upload PPE_YOLOv8_YOLOv4_Colab.ipynb to Colab
    Runtime → Change runtime type → T4 GPU → Run all

Run pipeline locally when ready:
    python run_experiment.py --stage data
    python run_experiment.py --stage train
    python run_experiment.py --stage eval
"""
from run_experiment import main

if __name__ == "__main__":
    raise SystemExit(main())
