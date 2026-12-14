# Methods: Imaging and image analysis

Bracketed items `[like this]` could not be recovered from the acquisition metadata or the code and need to be filled in.

## Time-lapse imaging of worms in HandKAchip devices

Worms infected with *P. aeruginosa* PA14 inside HandKAchip microfluidic devices were imaged on-chip by widefield time-lapse microscopy. Each device lane (one bacterial condition and worm strain per lane) was imaged as a tiled mosaic at every time point, together with an empty ("blank") lane that served as the brightfield reference. Imaging was done at [temperature] °C. Two microscope setups were used.

**Zeiss ZEN acquisitions (2025).** Images were acquired on a motorized inverted Zeiss Axio Observer.Z1 controlled by ZEN 2012 (blue edition). Brightfield images were taken under transmitted halogen illumination (1.5–1.9 V lamp setting). Fluorescence images were taken under epifluorescence illumination from [light source], using Zeiss filter set 38 HE (eGFP; excitation 450–490 nm, emission 500–550 nm) for the green channel and filter set 64 HE (mPlum; excitation 574–599 nm, emission 612–682 nm) for the red channel. Images were recorded as 16-bit with 1 × 1 binning. Mosaic tiles overlapped by 10% (nominal). Run-specific settings:

| Run | Objective | Camera | Pixel size | Channels (exposure) | Interval / duration |
|---|---|---|---|---|---|
| 2025-03-13 | Plan-Neofluar 2.5×/0.075 | Hamamatsu ORCA-R2 (C10600-10B), 1344 × 1024 px | 2.58 µm | BF (15 ms), GFP (500 ms), RFP (500 ms) | 2 h, 36 time points |
| 2025-06-20 | Achroplan 10×/0.25 | Hamamatsu ORCA-Flash4.0 (C11440-22C), 2048 × 2048 px | 0.65 µm | BF (15 ms), GFP (300 ms), RFP (500 ms) | 2 h, then 1 h after t = 25; 32 time points over three acquisition blocks (run restarted twice) |
| 2025-07-17 | EC Plan-Neofluar 2.5×/0.085 and N-Achroplan 10×/0.25, alternating | ORCA-Flash4.0 (C11440-22C) | 2.6 µm (2.5×), 0.65 µm (10×) | 2.5×: BF only (15 ms). 10×: BF (15 ms), GFP (200 ms), RFP (300 ms) | 2.23 h, 40 time points (0–86.9 h) |

**Micro-Manager acquisitions (2026).** Images were acquired on a Zeiss microscope stand fitted with an EC Plan-Neofluar 10×/0.30 objective, an ASI motorized XY stage, and a Hamamatsu C16240-20UP camera (4432 × 2368 px, 16-bit, 1 × 1 binning; nominal 0.46 µm/px). The system was controlled by Micro-Manager 2.0.1. Brightfield used transmitted halogen illumination. The green and red fluorescence channels used Arduino-switched [LED light source] with an ASI FW-1000 emission filter wheel ([filter specifications]) and a [72 C/Y/DR] dichroic. Each of 12 lanes was imaged as a grid of 40–48 tiles with 25% overlap. Channels were acquired at every time point every 6 h for 14 time points (0–78 h). Exposures were BF 60 ms, green 800 ms, and red 900 ms for the 2026-05-28 run, and BF 30 ms, green 300 ms, and red 100 ms for the 2026-06-02 run. No autofocus was used.

The green channel captured [mClover-labelled CeMbio isolates / OP50]; the red channel captured [reporter].

## Image pre-processing

All processing was done in Python (tifffile, aicspylibczi, NumPy, OpenCV) and Fiji (v2.16.0, driven through PyImageJ).

*Tile export.* Mosaic tiles were exported from each acquisition as 16-bit, three-channel (BF/GFP/RFP) TIFFs, one per tile per time point. Tile grid positions came from the CZI mosaic metadata for ZEN acquisitions. For Micro-Manager acquisitions they came from the position-list grid indices, mapped to image axes according to the camera's orientation on the stage. Before export, the tile layout of each Micro-Manager acquisition was checked automatically by comparing stage step size with the camera field of view. An acquisition failed the check if the implied overlap between neighbouring tiles was outside 5–50%.

*Flat-field correction.* Each tile was corrected per channel as

  I_corr = (I_raw − D) / F × max(F),

where D is the darkfield and F is the darkfield-subtracted flat-field reference for that channel. The result was clipped to the 16-bit range. D was the per-pixel median of three dark frames, or zero for the 2025-06-20 and 2025-07-17 10× runs, for which no darkfield matching the camera was acquired. The brightfield F was the per-pixel median of the blank-lane tiles at the first time point. Fluorescence F was the per-pixel median of three to five images of [uniform fluorescent reference] acquired on the same system. These were acquired on 2025-03-10 for the ORCA-R2 runs, 2025-06-26 for the ORCA-Flash4.0 runs, and 2026-04-14 for the Micro-Manager runs. The 2025-07-17 10× run used the 2025-06-26 references (same microscope, camera, and filter sets). The 2025-07-17 2.5× brightfield images were stitched without correction because no matching references were acquired.

*Stitching.* Tiles were stitched with the Fiji Grid/Collection Stitching plugin (Preibisch et al., 2009). For each experiment, tile positions were first registered on the brightfield channel of a single reference lane and time point. Registration used phase correlation with sub-pixel accuracy, a starting overlap of 25%, regression threshold 0.30, max/avg displacement threshold 2.5, and absolute displacement threshold 3.5. The resulting registered tile configuration was then applied unchanged to every lane and time point, with linear-blending fusion. All images from one run therefore share the same mosaic geometry. Stitched images were cropped to the largest rectangle fully covered by image data, measured on the reference mosaic, plus an 8-px safety margin. Lanes with a different tile grid were measured separately. Final images were 16-bit, three-channel, and up to ~11,000 × 28,000 px (~5 × 13 mm).

## Manual scoring of worm survival

Survival was scored manually on the stitched images in napari (v0.7). For each lane, all time points were loaded as a single time-lapse stack, with BF, GFP, and RFP displayed as overlaid channels (contrast set to the 0.05–99.95th percentiles of the first time point). At every time point the annotator clicked each worm and labelled it alive or dead, scrubbing between consecutive time points to judge movement. [State the death criterion, e.g. no change in position or posture between consecutive frames.] Clicked positions were saved in native-resolution pixel coordinates with their time point and status, and a subset was checked by cropping the native image at the saved coordinates. For the restarted 2025-06-20 run, acquisition blocks were placed on one timeline using the recorded wall-clock time of each frame.

## Automated worm segmentation

Worms were segmented from the brightfield channel with wormYOLO, an Ultralytics YOLO instance-segmentation model. The model was pre-trained with BBBC010 *C. elegans* images and fine-tuned on manually annotated whole-worm tiles from *C. elegans* gut-colonization images. Training used 256-px inputs, Adam (learning rate 0.001), batch size 8, horizontal-flip and mosaic augmentation, and up to 100 epochs with early stopping (patience 10).

For inference, each brightfield image was rescaled to 8 bits between its 1st and 99th intensity percentiles. Each image was then tiled at native resolution into overlapping tiles sized to correspond to the model's 256-px input at its training scale (7.43 µm/px; 4137-px tiles at 0.46 µm/px, 2928-px tiles at 0.65 µm/px), with 60% overlap between neighbouring tiles. Detections above a confidence of [0.5] were kept, except those within 3.7 µm of their tile border, so that only worms seen whole within a tile were retained. Duplicate detections from overlapping tiles were merged when their masks had IoU ≥ 0.3. Masks were also merged when ≥ 75% of one was contained in another and the smaller one lay within 7.8 µm of its tile border. Instance masks were upsampled to native resolution by nearest-neighbour interpolation. They were then morphologically closed (0.9 µm disk), and internal holes were filled when their area was smaller than half the square of the worm's body half-width (90th percentile of the within-mask distance transform). Larger holes, which correspond to worms curled into a loop, were left open. Blank lanes were not segmented.

## Quantification of worm fluorescence

For each segmented worm, the total (integrated), mean, median, 95th-percentile, maximum, and standard deviation of raw camera counts were measured in the GFP and RFP channels within the worm's mask. No background or autofluorescence subtraction was applied. Raw totals are therefore compared only within a run.

To keep bright bacterial aggregates lying outside a worm from being counted as gut signal, bright GFP objects were identified in each image by Otsu thresholding of all non-zero pixels. Fragments within 2.5 µm of each other were merged into one object. An image was analysed for aggregates only if its Otsu threshold was at least 2× the median pixel value and no more than 10% of the image lay above it. Images failing these criteria contained no bright objects and were not processed for aggregates. A bright object touching a worm's mask was excluded from that worm's sum if less than 50% of the object's area lay inside the mask. Worms touching an excluded object of ≥ 100 µm² were flagged. Totals were reported both with and without exclusion.

## Software

Python 3 with NumPy, SciPy, scikit-image, OpenCV, tifffile, aicspylibczi, dask, pandas, Ultralytics, and napari; Fiji 2.16.0 (Grid/Collection Stitching) via PyImageJ; ZEN 2012 (blue edition); Micro-Manager 2.0.1.
