# Gemma-video-classifier-1

**Video in, action out: a small, fast video action classifier that runs on your own machine.**

![Moment search: type a sentence and it jumps to that second of the video](media/moment-search.gif)

*Moment search in a 15-minute video by Prince Canuma, "I Built a Free JARVIS That Controls My Entire Mac".*

## Download

| Format | Runs on |
|---|---|
| [Core ML](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-CoreML) | Apple Neural Engine (Mac), fastest |
| [MLX fp16](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-MLX-fp16) | Apple GPU (Mac) |
| [PyTorch bf16](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-pytorch-bf16) | NVIDIA GPU, Apple MPS or CPU |

Usage instructions are on each model page. The code is also here, in [`mlx/`](mlx) and [`pytorch/`](pytorch). It needs the
weights from Hugging Face: download a model and pass its folder with `--model`.

```bash
pip install -r mlx/requirements.txt
hf download Z3NN001/Gemma-video-classifier-1-MLX-fp16 --local-dir Gemma-video-classifier-1-MLX-fp16
python mlx/decision_gemma_mlx.py classify clip.mp4 --model Gemma-video-classifier-1-MLX-fp16
```

## What it does

- **Recognises 735 human actions** from a short clip: sports, music, dance, cooking, crafts, housework, animals
  and everyday activities.
- **Returns the action, a short English description and a confidence you can trust**: the probabilities are
  calibrated, so 80 % means it is right about 8 times out of 10.
- **Runs fully on your own machine.** No internet, no API, and your videos never leave the device.
- **Small and fast:** 304 M parameters, built from Google's
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2).
- **Searches your videos by text:** type what you want to see, in English or Spanish, and it finds the clips. 94 % of
  searches have a match in the top 10, and searching 13,748 indexed videos takes about 12 ms on a Mac mini M4
  (MLX version).
- **Moment search:** type "someone scoring a goal" and it gives you the second in the video (MLX version). On a Mac mini M4 it
  prepares a 15-minute video once, in 2 min 26 s, and then each search takes about 8 ms.
- **Finds text on screen:** type the words of a title, a sign or a caption and it takes you to them (MLX version).
- **Finds similar videos:** give it one clip and it returns others of the same action.
- **Answers yes or no** to a sentence such as "a person riding a horse" (MLX version).
- **Learns your own labels from 5 example videos** of each, with no GPU training: 93 % accuracy with 5 labels, 85 %
  with 20.
- **Chooses from your own list of options**, on videos and images (MLX version).
- **Reads facial expressions in close-ups**, frame by frame, when the face fills most of the picture: happy, sad, angry, surprised, scared,
  disgusted or neutral, in about 0.1 s per frame on a Mac mini M4
  (MLX and PyTorch versions).

## See it in action

**Text on screen.** Type the words of a title and it takes you to them.

![Typing the words of a title and jumping to that second](media/text-on-screen.gif)

| Recognise actions | Search a library of videos |
|---|---|
| <img src="media/actions.gif" width="400" alt="Recognising actions in short clips"> | <img src="media/search-a-library.gif" width="400" alt="Searching 13,748 videos with a sentence"> |
| **Find similar videos** | **Teach it your own labels** |
| <img src="media/similar-videos.gif" width="400" alt="Finding videos similar to one clip"> | <img src="media/your-own-labels.gif" width="400" alt="Learning four labels from five videos of each"> |
| **Ask with your own options** | **Yes or no** |
| <img src="media/your-own-options.gif" width="400" alt="Choosing from a written list of options"> | <img src="media/yes-or-no.gif" width="400" alt="Answering yes or no to a sentence about the video"> |

**Emotions, second by second,** from four options written in plain English. AI-generated video by Javi Lopez, shown at 2x.

![Emotions read second by second in an AI-generated video](media/emotions.gif)

**Eyes for a text-only model.** A 1.2B language model (LFM2.5) answers questions about a video it cannot see, because this
model looks for it. Both together use 1.9 GB of memory.

![A text-only model answering questions about a video](media/eyes-for-a-text-model.gif)

## What you can use it for

- **Organise a video library:** tag every clip by what is happening in it.
- **Sort by your own categories:** show it 5 videos of each and it files the rest.
- **Search footage:** find the clips where someone is surfing, cooking or playing guitar.
- **Jump to a moment:** go straight to the goal, the jump or the fall in a video.
- **Follow reactions:** see how the expression changes over a close-up video of a face, second by second.
- **Sports, fitness and hobby apps** that react to what the user is doing.
- **Private, on-device video understanding** for apps that cannot send video to the cloud.

## Results

Measured on clips the model never saw during training:

| Test | Top-1 | Top-5 |
|---|---|---|
| UCF101 (101 actions) | **92.2 %** | 98.7 % |
| Kinetics-700 (700 actions) | **60.0 %** | 83.2 % |

Calibration error drops from 0.228 to **0.036** after calibration (0 is perfect).

The results above come from a head trained only on the training clips. The released head is trained on all
47,286 clips.

**New functions**, also on clips that were not used as examples:

| Test | Accuracy |
|---|---|
| Text search over 17,531 videos: a match in the top 10 | **94 %** |
| Text search over 17,531 videos: first result is right | **69 %** |
| Your own labels, 5 example videos each, 5 labels | **93 %** |
| Your own labels, 5 example videos each, 20 labels | **85 %** |
| Similar videos: one of the same action in the first 5 | **72 %** |
| Finding the moment: right on the first try, 13 searches in a 1-minute video with 10 scenes | **13 of 13** |
| Finding on-screen titles by their words, in a 15-minute video | **5 of 5** |
| Naming each scene of that video, from 20 written options | **9 of 10** |
| Yes/no questions about the action | **79 %** |

**Images, choosing from a written list of options**, with no training on them (about 300 to 400 random images per test):

| Test | Options | Top-1 |
|---|---|---|
| Objects (Caltech-101) | 101 | **89 %** |
| Cat and dog breeds (Oxford-IIIT Pet) | 37 | **82 %** |
| Sports | 100 | **77 %** |
| Food dishes (Food-101) | 101 | **75 %** |
| Places (SUN397) | 397 | **66 %** |

Facial expressions, 7 classes: **56 %** on 700 small FER2013 faces (best on neutral, surprise and happy).
Use it on close-ups of a face: in wide shots it looks at the whole scene, not at the face.

It reads text on screen, so a caption can also change the answer. Moment search always returns its best match, even when
the scene is not in the video.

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
