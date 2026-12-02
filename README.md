# FLARE

Code accompanying **From Last-Layer to Cross-Layer: One-Shot Joint Classifier Reconstruction for Federated Learning**.

**Accepted to the Main Technical Track of AAAI 2027 (AAAI-27).**

FLARE reconstructs a classifier after federated training using features from multiple layers of a frozen backbone. Clients compute local feature statistics, including cross-layer terms. The server aggregates these statistics and solves a joint ridge regression problem with adaptive cross-layer coupling.

## Getting started

Clone the repository and install the dependencies in your Python environment.

```bash
git clone https://github.com/KeyStand/FLARE.git
cd FLARE
python -m pip install torch torchvision numpy datasets transformers
```

The examples use `cuda:0`. Set `--device cpu` to run without a GPU. If you run out of memory, lower `--batch_size`.

### Image classification on CIFAR-10

```bash
python main_img.py --download --device cuda:0
```

The script loads the bundled FedAvg-trained MobileNetV2 checkpoint and the saved client partition from [`FL_TaskInfo/`](FL_TaskInfo/). It downloads CIFAR-10 into `./data` when needed. Remove `--download` if CIFAR-10 is already available in the selected `--data_dir`.

The script reports the loaded global model's test accuracy, the FLARE adaptive joint ridge accuracy, and the improvement in percentage points. Use `--checkpoint` to supply another compatible MobileNetV2 checkpoint and `--ridge_reg` to set the ridge regularization coefficient.

### Text classification on AG News

```bash
python main_text.py --device cuda:0 --batch_size 32
```

The script loads `bert-base-uncased` and AG News through Hugging Face, caches them in `./data/hf_cache`, and generates a Dirichlet client partition. Use `--cache_dir` to select a different cache. Use `--num_clients`, `--dirichlet_alpha`, and `--seed` to control the partition. The final line reports FLARE joint classification accuracy.

Both entry points use layers 1–4 for reconstruction. Use `python main_img.py --help` or `python main_text.py --help` for the full list of arguments.

## Repository layout

| Path | Contents |
| --- | --- |
| [`main_img.py`](main_img.py) | CIFAR-10 reconstruction and evaluation |
| [`main_text.py`](main_text.py) | AG News reconstruction and evaluation |
| [`algorithm/`](algorithm/) | Feature extraction, statistics aggregation, and classifier reconstruction |
| [`models/`](models/) | MobileNetV2 model definition |
| [`FL_TaskInfo/`](FL_TaskInfo/) | Saved CIFAR-10 client indices and FedAvg checkpoint |

## Citation

```bibtex
@inproceedings{liu2027flare,
  title     = {From Last-Layer to Cross-Layer: One-Shot Joint Classifier Reconstruction for Federated Learning},
  author    = {Liu, Zhenyan and Zhang, Hua and Gao, Haoran and Zhou, Huiyu and
               Shen, Zongliang and Li, Qi and Zhu, Hongliang and Wang, Yongji and Tian, Zian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
