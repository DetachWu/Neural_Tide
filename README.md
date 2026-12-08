# Neural Tide

An EEG art installation turns a short interval of activity into a print of forty waves. Look for the way a crest travels across adjacent lines. Each line responds to its neighbours, so the drawing reads as one moving surface.

<img src="tide.png" width="380" alt="Forty stacked waves rendered from synthetic signals">

**Reproduce the print** with Python from this directory.

```sh
python -m pip install -r requirements.txt
python demo.py
```

[The demo](demo.py) synthesizes a twelve-second swell with a fixed random seed and writes `tide.png`. No headset, recording or network connection is needed after installation.

[The renderer](waves.py) takes a time-by-channel matrix, interpolates the curves, adds neighbouring motion and enforces a minimum gap so the lines remain legible on paper. The image is an artistic interpretation with no clinical meaning.

This public edition isolates the print algorithm from the installation. Participant recordings, interaction logs, live acquisition and fabrication controls stay outside this repository.
