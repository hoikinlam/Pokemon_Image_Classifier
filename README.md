This project aims to differentiate different classes of Pokemons.

The original dataset can be split into train, validate, and test sets with dataset_split.py. However, since the dataset is very large (uploading issues), we currently only trained and tested on a smaller subset of classes and their images (small_data directory).

There is a config file to modify parameters (learning rate, epochs, etc)

To train the baseline, run: python train.py --config configs/baseline.yaml
To test and evaluate, run: python eval.py --checkpoint checkpoints/baseline.pt
