# Gemma-video-classifier-1

**Video in, action out: a small, fast video action classifier that runs on your own machine.**

## Download

| Format | Runs on |
|---|---|
| [Core ML](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-CoreML) | Apple Neural Engine (Mac), fastest |
| [MLX fp16](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-MLX-fp16) | Apple GPU (Mac) |
| [PyTorch bf16](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-pytorch-bf16) | NVIDIA GPU, Apple MPS or CPU |

Usage instructions are on each model page.

## What it does

- **Recognises 735 human actions** from a short clip: sports, music, dance, cooking, crafts, housework, animals
  and everyday activities.
- **Returns the action, a short English description and a confidence you can trust**: the probabilities are
  calibrated, so 80 % means it is right about 8 times out of 10.
- **Runs fully on your own machine.** No internet, no API, and your videos never leave the device.
- **Small and fast:** 304 M parameters, built from Google's
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2).
- **Reads facial expressions** frame by frame across a whole video: happy, sad, angry, surprised, scared,
  disgusted or neutral, in about 0.1 s per frame on a Mac mini M4
  (MLX and PyTorch versions).

## What you can use it for

- **Organise a video library:** tag every clip by what is happening in it.
- **Search footage:** find the clips where someone is surfing, cooking or playing guitar.
- **Follow reactions:** see how a face's expression changes over a video, second by second.
- **Sports, fitness and hobby apps** that react to what the user is doing.
- **Private, on-device video understanding** for apps that cannot send video to the cloud.

## Results

Measured on clips the model never saw during training:

| Test | Top-1 | Top-5 |
|---|---|---|
| UCF101 (101 actions) | **92.2 %** | 98.7 % |
| Kinetics-700 (700 actions) | **60.0 %** | 83.2 % |

Calibration error drops from 0.228 to **0.036** after calibration (0 is perfect).

## Speed

On a **Mac mini M4**, video decoding included:

| | Per video | Videos per second |
|---|---|---|
| MLX, GPU | 333 ms | 3.0 |
| **Core ML, Neural Engine** | **162 ms** | **6.2** |

The Core ML version gives the same answer as the GPU version on 200 of 200 test videos and uses **about 270 MB
of memory**, roughly one browser tab.

## License

Apache 2.0, same as the base model [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2).
This is an independent derivative, not made or endorsed by Google. Gemma is a trademark of Google LLC.
Please do not use it to identify or monitor people.
