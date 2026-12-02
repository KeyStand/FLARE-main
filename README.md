# FLARE_main User Guide

`FLARE_main` provides two entry points:

- `main_text.py`: text task, using AG News and BERT to extract multi-layer features and perform FLARE joint reconstruction
- `main_img.py`: image task, using image data and CNN-style backbones to extract multi-layer features and perform FLARE joint reconstruction

## 1. Text Task

### Run

```bash
python main_text.py
```

### Key Arguments

- `--model_name`: pretrained text model name, default `bert-base-uncased`
- `--cache_dir`: Hugging Face cache directory
- `--device`: execution device, default `cuda`
- `--batch_size`: batch size
- `--workers`: number of data loader workers
- `--max_length`: maximum text length
- `--num_clients`: number of clients
- `--dirichlet_alpha`: Dirichlet parameter for client data partitioning
- `--pooling`: feature pooling method, default `cls`
- `--seed`: random seed

### Dependencies

The text task typically requires:

- `datasets`
- `transformers`
- `torch`
- `numpy`

## 2. Image Task

### Run

```bash
python main_img.py
```

### Key Arguments

- `--dataset`: image dataset name
- `--model` or related model arguments: choose the backbone network
- `--checkpoint`: path to the model weights to load
- `--device`: execution device
- `--batch_size`: batch size
- `--workers`: number of data loader workers
- `--num_clients`: number of clients
- `--dirichlet_alpha`: client data partition parameter
- `--ridge_reg`: Ridge regularization coefficient
- `--seed`: random seed

### Dependencies

The image task typically requires:

- `torch`
- `numpy`
- `datasets` if a Hugging Face dataset is used
- the corresponding vision model definition and checkpoint

## 3. Output Description

Both tasks print two main metrics:

- `Original joint classification accuracy`: joint Ridge result before FLARE adaptive cross-layer shrinkage is applied
- `FLARE joint classification accuracy`: joint reconstruction result after FLARE is applied

## 4. Usage Tips

- Make sure the selected `device` is available, especially `cuda`
- Make sure the dataset can be downloaded or is already cached in `cache_dir`
- If you use a local checkpoint, verify that the path is correct
- If you only want a quick smoke test, start with a smaller `num_clients` and `batch_size`

## 5. FAQ

### Q1. Why does it still report missing dependencies after installation?

Check whether the current Python environment matches the one where the dependencies were installed.

### Q2. Why does the image task report that the checkpoint cannot be found?

Pass `--checkpoint` explicitly on the command line, or verify that the default path contains the expected weights file.

### Q3. Why does the text task need to download data from the internet?

Because it uses the Hugging Face `ag_news` dataset by default; if it is not cached locally, it will be downloaded on first run.

## 6. High-Level Workflow

1. Load the dataset
2. Partition client data using a Dirichlet distribution
3. Extract multi-layer features
4. Compute per-layer and cross-layer second-order statistics
5. Build the joint Ridge classifier
6. Report the original and FLARE joint classification accuracies
