# Learning Affinities, Optimizing Identities: Minimum Cost Multicut for 3D Object Mapping

![Teaser GIF](examples/teaser.gif)

[Project page](https://multicut-3dobjmap.github.io/)  [Arxiv](https://arxiv.org/abs/2612.23742v2)

Given multi-view RGB images of a static scene and class queries, this project finds target objects and returns their point clouds and 3D bounding boxes in a shared coordinate system, building a 3D object map of the scene. It works on **diverse indoor and outdoor scenes** and **open-vocabulary categories**, and runs at **zero API cost**.

Instead of scaling up end-to-end training, we exploit the combinatorial structure of this problem, solvin it as a [minimum cost multicut](https://en.wikipedia.org/wiki/Correlation_clustering) problem. [Gemma 4](https://deepmind.google/models/gemma/gemma-4/) and [SAM 3](https://ai.meta.com/research/sam3/) find 2D masks in every frame. Our IDFormer then predicts how likely each pair of masks is to show the same object, and the [RAMA](https://github.com/pawelswoboda/RAMA) optimizes minimum cost multicut to find a globally near-optimal partition. Each cluster becomes an object, lifted to a 3D point cloud and a bounding box.


## Installation

```bash
git clone https://github.com/ChenYutongTHU/3D-Object-Mapping-via-Minimum-Cost-Multicut.git && cd 3D-Object-Mapping-via-Minimum-Cost-Multicut
bash scripts/setup.sh              # fetches the submodules and applies our patches
bash scripts/download_weights.sh   # puts the weights into weights/ (three models are gated, see INSTALL.md)
bash scripts/download_examples.sh  # the example scenes (~1.8 GB), see Examples
```

See [INSTALL.md](INSTALL.md) for more details.

### GPU requirements


Each stage has a different peak GPU memory; [GPU-memory.md](GPU-memory.md) has the breakdown. Gemma 4 is by far the
largest: running it locally needs a GPU with 80 GB or more. `scripts/run_video.sh` counts the GPUs you make visible
and picks one of the first two setups below. It doesn't check their memory, so on a smaller GPU you have to ask for
the hosted Gemma yourself.

- **Two GPUs with 80 GB or more** (recommended): Gemma's vLLM server runs on the second GPU. Starting it takes 2 to 3
  minutes, and meanwhile the first GPU already reconstructs the scene. The first run still waits for most of the
  startup, but the server stays up afterwards, so every later run on the same machine uses it right away.

- **One GPU with 80 GB or more**: Gemma and the rest of the pipeline take turns on it, so the server has to start
  again in every run, which adds 2 to 3 minutes. Fine for one scene, but slow when you process many.

- **A smaller GPU**: use Google's hosted Gemma by adding `--gemma-api` (see below). Gemma then needs no GPU at all,
  and the rest of the pipeline needs up to 35 GiB, for the 3D reconstruction. Hosted Gemma is slower, because the
  free tier allows only a few requests per minute.

**Using the hosted Gemma**

1. Get a free API key at https://aistudio.google.com/apikey (sign in with a Google account, then "Create API key").
2. Make it available to the run. Keep it out of any file you commit:

    ```bash
    export GEMINI_API_KEY=<your key>
    ```

3. Add --gemma-api to the command:

    ```bash
    bash scripts/run_video.sh --video <your video> --categories "boat" --out out/my_scene --gemma-api
    ```

## Examples

`scripts/download_examples.sh` downloads our example scenes with their frames, reconstructions and Gemma's boxes.
To run them:

```bash
bash scripts/run_examples.sh <examples folder>
```

This loads the saved reconstruction and 2D boxes, runs IDFormer and the multicut, and estimates the 3D point clouds and boxes. Each scene's result is written to `out/examples/<scene>/viewer.html`, and the script checks that it matches our own result.

To recompute an example from its frames, reconstruction and Gemma included, run it like any of your own videos
(next section), on `<examples folder>/<scene>/frames/images` with `--categories <examples folder>/<scene>/categories.json`.


## Run it on your own video

```bash
export CUDA_VISIBLE_DEVICES=0,1   # one GPU works too, but a second one keeps Gemma's server running between runs
bash scripts/run_video.sh --video <a video, or a folder of photos> --categories "cow,tree,fence" --out out/my_scene
```

For example, on the harbour photos that come with this repository:

```bash
bash scripts/run_video.sh --video examples/harbor/images --categories examples/harbor/categories.json --out out/harbor
```

Then open `out/harbor/viewer.html`.

Categories work much better when each has a short definition, as in `examples/harbor/categories.json`:

```json
[{"name": "boat", "definition": "A boat or ship on or at the water (rowing boats, sailing boats, motor boats, passenger ships).",
  "instance_rule": "One instance per hull."}]
```

Leave out `--categories` and Gemma proposes the categories itself. [configurations.md](configurations.md) explains
this and every other option: using only part of a video, the reconstruction method, the hosted Gemma, small and
crowded objects, and more.

### Outputs

| File | What's in it |
| - | - |
| `viewer.html` | The input next to Gemma's 2D boxes, with one frame slider for both, and below them the objects in 3D: show boxes and points, colour by object or category, save a PNG. |
| `viewer_2d.html` | Linked from `viewer.html`: one row per multicut cluster with its masks over time, including the clusters and masks that were filtered out, and why. |
| `objects.json` | One line per object: its label, how many views it was seen in, and its 3D box. |
| `objects.bin` | The full objects (masks per view, boxes), to load in Python with `torch.load`. |
| `association.json` | The multicut's clusters per category. |
| `categories.json` | The categories Gemma proposed, if you didn't give any. |
| `recon/` | The camera poses and a metric point map per frame (`recon.bin`), and `recon_info.json`. |
| `proposals/` | Gemma's boxes (`boxes.json`) and SAM 3's masks. |


## Limitations

- **Static scenes only.** Objects that move during the video break the reconstruction and the association. Mapping
  dynamic objects is future work.
- **Geometry is only as good as the reconstruction.** Errors of the 3D reconstruction (LoopMap and Pi3X, or our
  paper's pipeline) carry over to the objects. Each object's point cloud also covers only the surfaces the camera
  saw. For complete shapes, an object-level generation model such as
  [MV-SAM3D](https://github.com/devinli123/MV-SAM3D), or a VLM agent, can turn each object's 2D masks into a full
  mesh.
- **Detection is only as good as the 2D models.** Objects that Gemma 4 misses or SAM 3 segments poorly cannot be
  recovered later. Stronger image models will improve the results directly.

Section S6 of our paper, Limitations and Future Directions, discusses these in more detail.


## License

Our code is released under the [MIT license](LICENSE). The pipeline also uses models from others, and several of them
are for non-commercial use only, so the pipeline as a whole is for non-commercial research. [license.md](license.md)
lists every component and its license.
