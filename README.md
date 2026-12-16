# cembio_pa14_infection_dynamics

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Project exploring the effect of CeMbio gut colonization on PA14 infection dynamics in C. elegans

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         src and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── src   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes src a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------


## Reproducing the analysis

1. Create the two conda environments (`make create_environment`):
   ```
   conda env create -f environment.yml           # cembio-range-expansion: everything except worm segmentation
   conda env create -f environment-wormyolo.yml  # wormyolo: wormYOLO inference and napari annotation
   ```
   `environment*.yml` pin the packages the code imports. The exact package sets used on the lab PC
   (Windows x64) are in `environments/*.win-64.lock.yml`. The environments are shared with the sibling
   `cembio-range-expansion` project.
2. Run the notebooks in `notebooks/` in numeric order: `0.xx` exploratory, `1.xx` image processing,
   segmentation and survival analysis, `2.xx` figures and tables. Notebooks with the `wormyolo-napari`
   kernel (0.05, 0.11, 1.04, 1.11, 2.07, 2.09) use the `wormyolo` environment; all others use
   `cembio-range-expansion`.

The wormYOLO checkpoint used for worm segmentation (`1.04`) is
`models/wormyolo/2026-09-16_11-28-46_cembio_gut_colonization_bbbc010_assisted_pretrain_combined_dataset/weights/best.pt`.
It was trained in the `cembio-range-expansion` project.

## License

Code in this repository is released under the MIT License (see `LICENSE`).

wormYOLO (https://github.com/1490560350/WormYOLO-Count), a fork of Ultralytics YOLO, is licensed
under AGPL-3.0. It is installed separately into the `wormyolo` environment and is not
redistributed here.
