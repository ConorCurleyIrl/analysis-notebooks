# Analysis notebooks

Analysis templates written for a team to pick up and use on their own data. Each one opens in Colab, runs on the sample data first, then shows what to change for yours.

By [Conor Curley](https://www.linkedin.com/in/ccurleyds/), Head of Data & Analytics, Melbourne.

<!-- Add after the full run: ![One-page dashboard from the video notebook: objects by class, objects over time, line crossings, origin to destination, activity heatmap](video-ai/dashboard.png) -->

| Notebook | The question | What you'll learn | Runtime | Open |
|---|---|---|---|---|
| [Video analytics with YOLO](video-ai/cv_analytics_showcase.ipynb) | How many road users pass, where do they go, how long do they stay and how fast do they move, and how far can you trust each number? | Turn video into a tidy table with one row per object per frame, check counts without labels, cross-check against Ultralytics Solutions, and convert pixels to metres | Full run: about 35 min on a laptop CPU, faster on a Colab GPU. Quick mode: a few minutes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ConorCurleyIrl/analysis-notebooks/blob/main/video-ai/cv_analytics_showcase.ipynb) |

## How each notebook is laid out

1. **Question**: what the analysis answers, and for whom.
2. **Data**: what goes in, and what to check before analysing it.
3. **Method**: the steps, with a short *How to read this* note above every chart.
4. **Quality checks**: how far to trust each number before reporting it.
5. **Result**: the numbers, a summary table and exported files.
6. **Caveats**: what the method leaves out.

Each one ends with how to use it on your own data.

## Video analytics with YOLO

This is the analysis side of [Pathsense](https://pathsense-844854370219.australia-southeast1.run.app), an app that counts and classifies road users in video. One tracking pass turns a video into a table. Everything after that is pandas: counts, line crossings, dwell time, origin and destination, heatmaps and real-world speed. Each number is checked without labels, cross-checked against Ultralytics' built-in Solutions, and tested against what the road can physically carry.

**In Colab:** open it with the badge above and choose `Runtime → Change runtime type → T4 GPU` (CPU works, more slowly). The configuration cell is a form: pick a sample clip or paste a direct link to your own .mp4, choose the model and tracker, and tick `QUICK` for a first run in minutes. Then `Runtime → Run all`.

**Locally:** use Python 3.12 and install the pinned versions:

```
pip install -r video-ai/requirements.txt
```

The Ultralytics version is pinned on purpose. Its Solutions API changes between point releases.

## Licences and credits

- The code in this repo is under the [MIT licence](LICENSE).
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and its model weights are under [AGPL-3.0](https://www.ultralytics.com/license). The notebook downloads them at run time. None are stored here.
- The sample clips are from Roboflow's open-source [supervision](https://github.com/roboflow/supervision) examples. The notebook downloads them at run time.
