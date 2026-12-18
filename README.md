# Gemma-video-classifier-1

**A small, fast video action classifier built from Google's
[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2).**

Give it a clip and it tells you **which of 735 human actions** is happening, with a calibrated probability.
It runs fully on-device, and on a Mac it runs on the **Apple Neural Engine**.

## Download

| Format | Runs on |
|---|---|
| [Core ML](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-CoreML) | Apple Neural Engine, no PyTorch needed |
| [MLX fp16](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-MLX-fp16) | Apple GPU |
| [PyTorch bf16](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-pytorch-bf16) | CUDA, MPS or CPU |

Usage instructions are on each model page.

## Results

Measured on clips the model did not see during training:

| Test | Top-1 | Top-5 |
|---|---|---|
| UCF101 (101 actions) | **92.2 %** | 98.7 % |
| Kinetics-700 (700 actions) | **60.0 %** | 83.2 % |

## Speed

On a **Mac mini M4**, video decoding included:

| | Per video | Videos per second |
|---|---|---|
| MLX, GPU | 333 ms | 3.0 |
| **Core ML, Neural Engine** | **162 ms** | **6.2** |

- **2.1× faster** than the GPU version, with the same answer on 200 of 200 test videos.
- **About 270 MB of memory**, roughly one browser tab.
- **304 M parameters.**

## Limitations

- It gives one main action per clip.
- It sees 4 frames, so it can miss very short gestures.
- Labels are in English.
- It is not meant for decisions about people.

## License

Apache 2.0.
