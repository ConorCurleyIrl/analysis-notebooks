# Notebooks

**[`cv_analytics_showcase.ipynb`](cv_analytics_showcase.ipynb)**: video analytics with YOLO, from pixels to a tidy table. One tracking pass turns a video into a table with one row per object per frame. Everything after that is pandas: counts, line crossings, dwell time, origin and destination, heatmaps and real-world speed. Each number is checked without labels, cross-checked against Ultralytics' built-in Solutions, and tested against what the road can physically carry.

- [Open in Colab](https://colab.research.google.com/github/ConorCurleyIrl/video_analyzer/blob/master/notebooks/cv_analytics_showcase.ipynb) and choose a T4 GPU runtime. Run all takes about 5 minutes and includes the annotated videos.
- [Read it with every chart already run](https://nbviewer.org/github/ConorCurleyIrl/video_analyzer/blob/master/notebooks/cv_analytics_showcase.executed.ipynb): `cv_analytics_showcase.executed.ipynb` is the same notebook with its outputs saved. The annotated videos are removed from that copy to keep it small enough to render on GitHub.

![One-page dashboard from the notebook: objects by class, objects over time, line crossings, origin to destination, activity heatmap](images/dashboard.png)

It's the analysis side of [Pathsense](https://pathsense-844854370219.australia-southeast1.run.app), the deployed app in this repo.

`archive/` holds an earlier draft that this notebook replaces.
