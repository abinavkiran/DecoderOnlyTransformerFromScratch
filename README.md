# Decoder-Only Transformer From Scratch

This repository contains a step-by-step implementation of a Decoder-Only Transformer (starting with a Bigram Language Model baseline) built from scratch in PyTorch. The project is inspired by Andrej Karpathy's *MakeMore* and *Zero to Hero* series.

## Features & Implementation Steps

- **Dataset**: Uses the Tiny Shakespeare dataset (`input.txt`) as the training corpus.
- **Tokenization**: Implements character-level vocabulary and mapping dictionary definitions (`stoi` / `itos`) to encode input text into integer tokens and decode predicted tokens back to characters.
- **Batching**: Sets up batch generation (`get_batch`) with configurable parameters for `block_size` (context length) and `batch_size`.
- **Baseline Model**:
  - Implements a basic `BigramLanguageModel` extending PyTorch's `nn.Module`.
  - Configures Cross-Entropy loss computation on batched targets.
- **Training & Generation**:
  - Utilizes PyTorch's `AdamW` optimizer for parameters update.
  - Autoregressive text generation using softmax probabilities and multinomial sampling (`torch.multinomial`).

## Repository Structure

* [BasicDecoderOnlyTransformer.ipynb](file:///D:/DecoderOnlyTransformerFromScratch/BasicDecoderOnlyTransformer.ipynb) - Interactive Jupyter Notebook containing training steps, logic explanations, and model outputs.
* [README.md](file:///D:/DecoderOnlyTransformerFromScratch/README.md) - Project documentation.

## Getting Started

### Prerequisites

You need the following installed:
- Python 3.8+
- PyTorch
- Jupyter Notebook / JupyterLab

### Running the Notebook

1. Clone the repository:
   ```bash
   git clone https://github.com/abinavkiran/DecoderOnlyTransformerFromScratch.git
   cd DecoderOnlyTransformerFromScratch
   ```
2. Launch Jupyter:
   ```bash
   jupyter notebook BasicDecoderOnlyTransformer.ipynb
   ```
3. Run all cells sequentially to download the dataset, inspect parameters, train the model, and generate text sample outputs.
