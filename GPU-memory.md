# GPU memory breakdown

The stages run one after another, so what you need is the largest stage, not their sum. Peak GPU memory on our
examples (7 to 88 frames, measured on an NVIDIA GH200):

| Stage | Peak GPU memory |
| - | - |
| Gemma 4 31B on a local vLLM server (2D boxes) | a GPU with 80 GB or more (the weights alone take 60 GiB) |
| SAM 3 (2D masks) | up to 7.4 GiB |
| 3D reconstruction with [LoopMap](https://github.com/facebookresearch/loopmap) and Pi3X (default) | up to 35 GiB |
| 3D reconstruction with our paper's pipeline (`recon.method=ours`) | up to 41 GiB |
| IDFormer, the multicut and BoxerNet (objects and 3D boxes) | up to 4.1 GiB |

Without Gemma, the largest stage is the 3D reconstruction: up to 35 GiB by default, or 41 GiB with our pipeline,
whose peak comes from the camera-conditioned Pi3X step. Longer videos need more. Our own part of the method, IDFormer
and the multicut, needs no more than about 4 GiB.
