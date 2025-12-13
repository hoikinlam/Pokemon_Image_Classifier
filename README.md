# Pokemon Image Classification

## Project Overview
This project aims to classify Gen 1 Pokémon images into their corresponding Pokémon classes using a convolutional neural network (CNN). The goal is to study how architectural choices, data augmentation, and training strategies affect classification performance.

The full dataset is too large, so a smaller subset of 2 differenet Pokemon classes (small_data) is provided. All experiments use a consistent train/validation/test split and configurable hyperparameters via YAML files.   

## Links to Submission Materials
[Final Report](https://docs.google.com/document/d/1OuxXOm4KFVf1pArTaJ-qPEbM7_GxqXVFUZhdTI7n-LI/edit?usp=sharing)    
[Presentation Slides](https://docs.google.com/presentation/d/1BnkfW83QaRM8dWSSNar_HB-6qBV6idN8b6dcp6y72O0/edit?usp=sharing)

## Dataset Preparation
**1. Download Dataset**
[Pokemon Image Dataset](https://www.kaggle.com/datasets/echometerhhwl/pokemon-gen-1-38914)

**2. Dataset Splitting**
Run "python3 dataset_split.py" to split dataset into train/val/test sets.

**3. Dataset Cleaning**
Run "python3 dataset_clean.py" to remove corrupted images and ensure consistent image formats.

## Configurations
All experiments are controlled via YAML config files in configs directory.
YAML files include:
* baseline
* aug - Data Augmentation (On/Off)
* bn_dropout - Batch Normalization and Dropout
* full - All Improvements Enabled
* full_no_aug - Full without Data Augmentation
* full_no_dropout - Full without Dropout
* best - High Capacity

## Training and Evaluation
To train the model: "python3 train.py --config configs/{choose_config}.yaml"      
To evaluate the model: "python3 eval.py --config configs/{choose_config}.yaml --checkpoint runs/{choose_config}/checkpoints/best.pt"

## Evaluation Outputs
For each experiment, eval.py produces corresponding config yaml in runs directory with:
* Test Accuracy
* Per-class Precision/Recall/F1
* Sample Batch of Incorrectly Classified Pokemons
* Sample Batch of Correctly Classified Pokemons

## Project Workflow Summary
1. Download Dataset
2. Split Dataset (dataset_split.py)
3. Clean Dataset (dataset_clean.py)
4. Train and Evaluate Baseline Model
5. Train and Evaluate Other Models
6. Analyze Results