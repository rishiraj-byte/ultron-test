# brainai_data -- v2.B round 12's data, on the PC

Made from the laptop over Tailscale SSH. The PC downloads and picks; the laptop's
GPU encodes and trains. Nothing here belongs to the other projects on this PC.

| what | from (Hugging Face) | terms |
|---|---|---|
| `audioset/part_02..13` | danjacobellis/audioset_opus_24kbps | labels CC-BY-4.0, audio research use |
| `more3.parquet` | benjamin-paine/imagenet-1k-256x256 | ImageNet: non-commercial research |
| `sketch2.parquet` | songweig/imagenet_sketch | ImageNet-Sketch: research use |

`fetch.log` is the progress. `labels.parquet`, `picks.json` and `clips.parquet`
are what passes between the two machines. To resume a stage after a restart:
`.venv/bin/python pc_fetch.py sounds` (or `photos`, `sketches`).
