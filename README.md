# MNIST training in JAX and PyTorch

How much time does a larger batch save, and how does it affect test accuracy? The [benchmark notebook](benchmark.ipynb) trains two 784 → 256 → 128 → 10 networks for eight epochs. Both use ReLU activations and stochastic gradient descent with a learning rate of 0.1.

![Test accuracy and steady epoch time by batch size](recorded/comparison.png)

## Recorded GPU run

| Batch | JAX accuracy | PyTorch accuracy | JAX time / epoch | PyTorch time / epoch |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 97.39% | 97.69% | 1.35 s | 1.04 s |
| 256 | 93.76% | 95.38% | 0.55 s | 0.35 s |
| 1,024 | 80.41% | 91.12% | 0.16 s | 0.12 s |

The [original measurements](recorded/results.csv) separate the first epoch from the mean of the remaining seven. Larger batches took less time per epoch and made fewer parameter updates. The two implementations also initialize weights differently. These numbers describe this run and hardware.

## Run the comparison

Use a fresh Python 3.11 environment and run the notebook from this directory.

```sh
python -m pip install -r requirements.txt
jupyter lab benchmark.ipynb
```

The notebook downloads MNIST through torchvision, reserves 10,000 training images for validation and uses the standard 10,000-image test set. It writes new measurements to `results/`. The recorded course run used the Keras MNIST loader. Check the device printed by each framework before comparing timings.

## Repeatability experiment

The [five-seed experiment](seeds/train.py) trains a separate, smaller PyTorch model with Adam for three epochs. The plots show training loss and accuracy across runs. From the root, run the following commands to plot the included logs.

```sh
cd seeds
python plot.py
```

Run `python train.py` from the same folder to generate fresh logs and checkpoints. Run the plot script again once all five runs have finished.

[CPU verification run](recorded/cpu-check.csv) · All six configurations were also run locally with the torchvision loader. Timings depend on the hardware.
