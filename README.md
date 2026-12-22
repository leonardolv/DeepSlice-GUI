# DeepSlice Desktop GUI

A desktop interface for guided brain-section atlas alignment, visual curation and QuickNII-compatible export, built on the collaborative DeepSlice engine.

## First alignment (desktop)

1. Install from a checkout of this repository in a clean Python 3.11 environment using `python -m pip install .`. The [upstream installation instructions](#installation) follow below.
2. Launch `deepslice-gui` (or `python -m DeepSlice.gui.app`).
3. Add two or more **coronal** section images. Each file must have a unique filename, even if stored in a different folder: results use filenames for curation and export. Use JPG, PNG or TIFF and check file order. Section numbering is optional; when enabled the numbers must be valid and unique.
4. Choose **Mouse (Allen CCFv3)** or **Rat (Waxholm, beta)** and confirm the species matches your specimens. Rat ensemble mode is disabled; secondary-only weights are intended for comparison. Models may download on first use.
5. Review the configuration, run alignment and wait for processing to complete. Inspect the curation plots, bad-section flags and atlas overlay; do not treat automatic alignment as ground truth.
6. In Export, choose a new output directory/name, write QuickNII JSON (or legacy XML) and CSV, and open the result in QuickNII for review. Keep the original images available; the exported registration references their filenames.

### Try a synthetic practice session (no model download)

After installation, run this from the checkout in PowerShell. Choose a new
folder; the script refuses to overwrite an existing destination.

```powershell
.\.venv\Scripts\python.exe scripts\create_synthetic_demo.py --output-dir .\synthetic-demo
.\.venv\Scripts\deepslice-gui.exe
```

1. Click **Load Session** and select
   `synthetic-demo/synthetic-practice.deepslice-session.json`.
2. Inspect the three geometric inputs in Add Images and the preloaded
   alignment in the workspace. Skip Run Alignment; no inference is needed.
3. Go to Export. Choose a new directory and basename, then click
   **Export Predictions**. JSON is the recommended QuickNII format; CSV is
   always written alongside it. Legacy XML can also be exported.
4. The generated inputs are illustrations, not histology, and their geometry
   is arbitrary. They demonstrate interface and serialization, not accuracy
   or real alignment. Do not use the generated results for scientific work.
   Keep the generated folder in place because the session stores absolute
   image paths; regenerate it if you move it.

The Windows smoke runs this exact generated session through the installed
GUI and retains synthetic offscreen screenshots as short-lived CI artifacts.
No patient images, external model downloads or atlas accuracy claims are involved.

### Windows clean install (CPU)

Run from the repository checkout using 64-bit Python 3.11 in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\deepslice-gui.exe
```

The Windows desktop smoke workflow installs a fresh, non-editable package and
launches the GUI offscreen from outside the checkout. It writes and reads
synthetic QuickNII JSON/XML and CSV files from the actual Export button.
It does **not** download model weights, perform inference, assess alignment
accuracy, or open standalone QuickNII. For real inference, choose an authorized
mouse coronal image set, disable ensemble for a first CPU run, allow the
official EBRAINS weights configured in this project to download, and check the
resulting overlay and QuickNII export against the original images. Rat inference
is beta and remains a separate validation.

This GUI follows the five-stage workflow already in the app. It does not add another wizard. Downstream QuickNII and QUINT use is described in the original DeepSlice documentation below. Please retain the original citations and atlas acknowledgments.

---

## DeepSlice engine and upstream documentation

[![DOI](https://zenodo.org/badge/274122364.svg)](https://zenodo.org/badge/latestdoi/274122364)
![PyPI - Version](https://img.shields.io/pypi/v/DeepSlice)
![Pepy Total Downloads](https://img.shields.io/pepy/dt/DeepSlice)


![Alt](docs/images/DeepSlice_github_banner.png "DeepSlice Banner")
DeepSlice is a python library which automatically aligns mouse histology with the allen brain atlas common coordinate framework (and now rat brain histology to the Waxholm rat brain atlas, though this is in beta).
The alignments are viewable, and refinable, using the [QuickNII](https://www.nitrc.org/projects/quicknii "QuickNII") software package.
DeepSlice requires no preprocessing and works on any stain, however we have found it performs best on brightfield images.
At present one limitation is that it only works on Coronally cut sections, we will release an update in the future for sagittal and horizontally cut histology.
![Alt](docs/images/process.PNG) 
DeepSlice automates the process of identifying exactly where in the brain a section lies, it can accomodate non-orthogonal cutting planes and will produce an image specific annotation for each section in your brain.  
## Citation
If you use DeepSlice in your work please cite [Carey et al, 2023](https://www.nature.com/articles/s41467-023-41645-4). It may also be useful if you mention the version you use :)

In addition, you should also remember to cite [Wang et al, 2020](https://doi.org/10.1016/j.cell.2020.04.007) if you use the Allen CCFv3 atlas for the Mouse model and [Kleven et al, 2023](https://www.nature.com/articles/s41592-023-02034-3) if you use the Waxholm Atlas of the Sprague Dawley Rat for the Rat model.

## Workflow 
DeepSlice is fully integrated with the <a href="https://quint-workflow.readthedocs.io/en/latest/QUINTintro.html" >QUINT workflow.</a>  Quint helps you register, segment and quantify brain wide datasets! &nbsp; 🐭🧠🔬💻🤖

## Web Application
If you would like to use DeepSlice but don't need your own personal installation, check out [**DeepSlice Flask**](https://www.DeepSlice.com.au), a web application which will allow you to upload your dataset and download the aligned results. Some more advanced options are only available in the Python package. The web interface was developed by [Michael Pegios](https://github.com/ThermoDev/).

## Desktop GUI
DeepSlice now includes a desktop interface for end-to-end alignment and curation.

Launch from terminal:

```bash
deepslice-gui
```

or:

```bash
python -m DeepSlice.gui.app
```

Training workflow CLI:

```bash
deepslice-train --images ./my_dataset/images --output-dir ./training_run --dry-run
```

Optional supervised baseline fitting (requires label file with columns filename/path + ox..vz):

```bash
deepslice-train --images ./my_dataset/images --labels ./my_dataset/labels.csv --output-dir ./training_run --epochs 5 --trainer baseline-cnn --batch-size 8
```

Optional Xception fine-tuning (same labels format):

```bash
deepslice-train --images ./my_dataset/images --labels ./my_dataset/labels.csv --output-dir ./training_run --epochs 5 --trainer xception-finetune --freeze-base-epochs 1 --finetune-learning-rate 1e-4
```

The command always writes grouped split and run metadata manifests, and when `--epochs > 0` it trains the selected trainer and saves model/history artifacts.

#### Training output artifacts

After `deepslice-train` finishes, `--output-dir` will contain:

```
training_run/
├── training_split_manifest.json     # train/val/test image lists with leakage-free groups
├── training_run_metadata.json       # CLI args, effective batch size, split counts, timing
├── checkpoints/                     # best-epoch Keras checkpoints (when --epochs > 0)
│   └── deepslice_training_model.keras
├── training_history.json            # per-epoch loss / mae values for plotting
└── deepslice_training_model.keras   # final model (also saved as the best checkpoint)
```

The split manifest is deterministic for a given `--seed` + `--group-mode` combination,
so re-running with `--dry-run` first lets you inspect the planned split before
committing GPU time. `effective_batch_size` in the metadata reflects automatic
clamping when the requested `--batch-size` exceeds the number of training samples.

Argument validation runs at parse time: `--train-fraction`, `--val-fraction`,
`--lr-factor` must be in `[0, 1]`; `--gamma` in `[0.5, 2.0]`; `--learning-rate`,
`--finetune-learning-rate`, `--min-lr` must be strictly positive. The CLI
rejects out-of-range values up-front instead of letting them propagate to TF.

GUI workflow stages:

1. Ingestion: drag-and-drop folders/files, filename index parsing, pre-flight validation.
2. Configuration: Mouse (Allen CCFv3) or Rat (Waxholm Rat Atlas), prediction mode toggles.
3. Prediction: threaded execution with progress updates.
4. Curation: linearity plot, outlier detection, bad-section flags, angle and spacing controls.
5. Export: QuickNII-compatible JSON (default) or legacy XML, with CSV always exported.

Additional GUI capabilities:

* Atlas volume preview in curation (mouse: nissl/stpt, rat: MRI), including first-run download progress.
* Optional atlas-on-histology blend view with adjustable opacity for fast visual fit checks.
* Composite per-slice confidence score that combines residual, angular consistency, spacing consistency, and Gaussian center weighting.
* Drag-and-drop manual section reordering with undo/redo snapshots.

Run tests:

```bash
pytest
```

Notes:

* Coronal orientation is currently supported in the main pipeline.
* Existing QuickNII JSON/XML can be loaded for re-curation.
* TIFF input is supported alongside JPG/PNG.

## Rat Support (Beta)

Rat alignment targets the Waxholm Space atlas of the Sprague Dawley rat brain
(Kleven et al., 2023; 39 um isotropic voxels, 512 x 1024 x 512). The rat
pipeline shares the same preprocessing, prediction, curation and export code
as the mouse pipeline, but is currently labelled **Beta** in the GUI for the
following reasons:

* **Weights are still being refined.** The current rat model files
  (`RatModelInProgress.h5`, `RatModelScratch.h5`) were trained on a smaller
  histology set than the mouse model and have not yet been benchmarked
  against a held-out expert-curated validation set.
* **Ensemble inference is disabled** for rat (`ensemble_status.rat = false`
  in `DeepSlice/metadata/config.json`). Only single-model prediction is
  available; the ensemble checkbox in the GUI is disabled when rat is
  selected.
* **Only the T2*-weighted MRI volume is bundled** for the atlas-preview
  overlay. Mouse offers both Nissl and STPT previews.
* **Tests cover rat code paths** (see `tests/test_weight_loader.py` and
  `tests/test_curation_state_rat.py`), but accuracy gates and a nightly
  benchmark against expert QUINT alignments are not yet in place.

If you use the rat workflow, please cite Kleven et al. (2023) for the
Waxholm atlas in addition to the DeepSlice citation. Feedback and
validation datasets are welcome via the issue tracker — they directly feed
into the roadmap to remove the Beta label.

## [Installation: How to install DeepSlice](#installation)

## [Usage: How to align using DeepSlice](#basic-usage)
## [For a jupyter notebook example check out](examples/example_notebooks/DeepSlice_example.ipynb)

**Happy Aligning :)**


<br>


<a name='Installation'></a> 
<h1> Installation </h1>
<!-- This h2 must be bold  -->

<h2 style="font-weight: bold; text-decoration: underline"> From PIP  </h2>
This is the easy and recommended way to install DeepSlice, first make sure you have Python 3.11 installed and then simply:

```bash
pip install DeepSlice
```

DeepSlice supports Python 3.9-3.12. For best compatibility with TensorFlow-backed inference, use Python 3.11 or 3.12.
And you're ready to go! 🚀 Check out the PyPi package [here](https://pypi.org/project/DeepSlice/)

If you run into any problems create a github issue and I will help you solve it.

<br>

<a name='BasicUsage'></a>    
# Basic Usage                                                                                                         
## On start                                                                                                                         
After cloning our repo and navigating into the directory open an ipython session and import our package.                 
```python                                                                                                                
from DeepSlice import DSModel     
```                                                                                                                      
Next, specify the species you would like to use and initiate the model.                                                                    
```python                                                                                                                
species = 'mouse' #available species are 'mouse' and 'rat'

Model = DSModel(species)
```                                                                             

---
**Important**

* Sections in a folder must all be from the same brain

* DeepSlice uses all the sections you select to inform its prediction of section angle. Thus it is important that you do not include sections which lie outside of the Allen Brain Atlas. This include extremely rostral olfactory bulb and caudal medulla. **If you include these sections in your selected folder it will reduce the quality of all the predictions**.
* If you are not using the web version and would like to include these sections in your alignment, you can now label them as "bad sections" (see below), which will tell DeepSlice not to weight these sections in the propagation.

* The sections do not need to be in any kind of order. 

* The model downsamples images to 299x299, you do not need to worry about this but be aware that there is no benefit from using higher resolutions.

------

## Predictions

Now your model is ready to use, just direct it towards the folder containing the images you would like to align.            
<br/> eg:                                                                                                                
```bash                                                                                                              
    
 ├── your_brain_folder
 │   ├── brain_slice_1.png 
 │   ├── brain_slice_2.png     
 │   ├── brain_slice_3.png
```                                                                                                                      
<br />To align these images using DeepSlice simply call                                                                  
```python                                                                                                                
folderpath = 'examples/example_brain/GLTa/'
#here you run the model on your folder
#try with and without ensemble to find the model which best works for you
#if you have section numbers included in the filename as _sXXX specify this :)
Model.predict(folderpath, ensemble=True, section_numbers=True)    
#This is an optional stage if you have damaged sections, or hemibrains they may negatively effect the 
#propagation for the entire dataset simply set the bad sections here using a string which is unique to 
#those each section you would like to label as bad. DeepSlice will not include it in the propagation 
#and instead it will infer its position based on neighbouring sections.
Model.set_bad_sections(bad_sections=["_s094", "s199"])
#If you would like to normalise the angles (you should)
Model.propagate_angles()                     
#To reorder your sections according to the section numbers 
Model.enforce_index_order()    
#alternatively if you know the precise spacing (ie; 1, 2, 4, indicates that section 3 has been left out.    
#Furthermore if you know the exact section thickness in microns this can be included instead of None
#if your sections are numbered rostral to caudal you will need to specify a negative section_thickness      
Model.enforce_index_spacing(section_thickness = None)
#now we save which will produce a json file which can be placed in the same directory as your images 
#and then opened with QuickNII. 
Model.save_predictions(folderpath + 'MyResults')                                                                                                             



```
## Acknowledgements
We are grateful to Ann Goodchild for her time-saving blunt assessments of many failed prototypes, for the motivation provided by Dr William Redmond, and especially to Veronica Downs, Freja Warner Van Dijk and Jayme McCutcheon, whose Novice alignments were instrumental to this work. We would like to thank Gergely Csúcs for providing his expertise and many atlasing tools. Work in the authors’ laboratories is supported by the National Health & Medical Research Council of Australia, the Hillcrest Foundation, and Macquarie University (SMcM), and from the European Union’s Horizon 2020 Framework Program for Research and Innovation under the Specific Grant Agreement No. 945539 (Human Brain Project SGA3) and the Research Council of Norway under Grant Agreement No. 269774 (INCF, JGB). We are grateful to Macquarie University for access to their HPC resources, essential for production of early DeepSlice prototypes.



