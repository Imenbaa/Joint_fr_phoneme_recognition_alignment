# JointRecAlign: step-by-step guide

JointRecAlign listens to French recordings and writes, for each one, a **Praat TextGrid** with:

- the **phones** it hears and their **boundaries** (10 ms resolution),
- the **pauses**,
- for each phone, the **5 most likely phones** according to the model, with their probabilities.

No transcript is needed. This guide needs no programming knowledge: you copy two commands
once, then type one command per corpus.

## 1. Install (once, about 10 minutes)

You need an internet connection and about 2 GB of free disk space (7 GB on a Linux computer with an
NVIDIA graphics card).

**On a Mac.** Open the **Terminal** app (Applications › Utilities › Terminal), paste this line,
press Enter, and wait until it finishes:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**On Windows.** Open **PowerShell** (Start menu, type "PowerShell"), paste this line, press
Enter, and wait until it finishes:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**On Linux.** Open a terminal and use the Mac line.

This installs [uv](https://docs.astral.sh/uv/) (free, open source, made by Astral, whose site is
astral.sh), a small tool that installs JointRecAlign and the Python it needs, without changing
anything else on your computer: it brings its own Python 3.12, keeps JointRecAlign and its packages
in a separate folder, and does not need git.

If you would rather not run a script from the internet (or your IT department does not allow
it), install uv in one of these ways instead:

| | |
|---|---|
| Mac with [Homebrew](https://brew.sh) | `brew install uv` |
| Windows | `winget install --id=astral-sh.uv -e` |
| any computer that already has Python | `pip install uv` (or `pipx install uv`) |

Then **close the Terminal / PowerShell window, open a new one**, and paste:

```
uv tool install --torch-backend auto --python 3.12 JointRecAlign
```

`--torch-backend auto` installs the version of PyTorch (the library the model runs on) that suits your
computer: without an NVIDIA graphics card, the small one; with one, the one that uses it. Without
this option, a Linux computer would get the NVIDIA version (about 5 GB more) even with no NVIDIA card.

It installs about 0.7 to 1 GB of software (several minutes; about 6 GB on a Linux computer with an
NVIDIA graphics card). Finally, download the model (1.2 GB, also only once):

```
JointRecAlign download
```

The model is stored in a cache folder (`~/Library/Caches/JointRecAlign` on a Mac,
`%LOCALAPPDATA%\JointRecAlign` on Windows, `~/.cache/JointRecAlign` on Linux). If you skip
this step, it is downloaded the first time you transcribe.

### Using an NVIDIA graphics card on Windows

The program works without a graphics card; with an NVIDIA card it is several times faster. When
you transcribe, the first lines say `Running on the GPU` or `Running on the CPU`. If your computer
has an NVIDIA card and it says `the CPU`, `--torch-backend auto` did not pick the version of PyTorch
that uses the card. Install it explicitly, in PowerShell:

```
uv tool install --force --torch-backend cu128 --python 3.12 --with torch==2.9.0 --with torchaudio==2.9.0 JointRecAlign
```

`cu128` is the PyTorch build for CUDA 12.8. It works with recent cards, including the RTX 50 series,
which need it; it needs an up-to-date NVIDIA driver (update it with the NVIDIA app if needed).
This download is larger (a few GB).

To check that the card is used, paste:

```
& "$env:APPDATA\uv\tools\jointrecalign\Scripts\python.exe" -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
```

It should print `True` and the name of your card. If it prints `False`, update the NVIDIA driver
and run the install line again.

## 2. Transcribe recordings

Open a Terminal / PowerShell window. Type `JointRecAlign transcribe`, a space, then **drag the
folder of your recordings onto the window** (it writes its path), and press Enter:

```
JointRecAlign transcribe /path/to/my_recordings
```

Every audio file of the folder is transcribed (WAV, FLAC, MP3, OGG or AIFF; any sampling rate;
mono or stereo). The results go to a new folder `JointRecAlign` **inside that folder**, so your
own TextGrids are never overwritten. You can also give single files, or choose the results
folder with `-o`:

```
JointRecAlign transcribe recording1.wav recording2.wav
JointRecAlign transcribe my_recordings -o results
```

**What you see** (an example). First every file is checked, then transcribed, then a summary:

```
Checking 3 recordings
  WARNING my_recordings/ABC_02.wav: sampled at 8000 Hz, below the model's 16 kHz: expect lower accuracy
  ERROR   my_recordings/ABC_03.wav: cannot read the audio (...)
Checked 3 recordings: 2 can be transcribed, 1 cannot, 1 warnings
Loading the model
Running on the CPU
[1/2] ABC_01: 78.4 s of audio, 543 phones, 41 pauses (12.3 s)
[2/2] ABC_02: 65.0 s of audio, 466 phones, 35 pauses (10.1 s)

Summary
  3 recordings: 2 transcribed, 1 NOT transcribed
  not transcribed: my_recordings/ABC_03.wav: cannot read the audio (...)
  warning: my_recordings/ABC_02.wav: sampled at 8000 Hz, below the model's 16 kHz: expect lower accuracy
  results: my_recordings/JointRecAlign
```

A file that cannot be read never stops the others. The same summary is saved in
`JointRecAlign.log` in the results folder.

To only **check** the files, without transcribing (fast, no model):

```
JointRecAlign validate my_recordings
```

### With plots: `--report`

```
JointRecAlign transcribe my_recordings --report
```

also writes one web page per recording, and `index.html` listing them. Double-click
`index.html` (it opens in your browser, no internet needed): a table of the recordings, sortable,
with how many phones each has and how many the model was unsure about. Click a name to see:

- the **waveform** with the recognised **phones** and **pauses** under it; hover over a phone to
  see its 5 candidates, click it to hear it. Zoomed in to a few hundredths of a second, the
  waveform shows the samples themselves;
- the **spectrogram**, drawn for the part on screen, as in Praat (wideband 5 ms or narrowband
  30 ms window, 0–5 or 0–8 kHz, darker = more energy), with the recognised boundaries (and, with
  `--reference`, yours) over it; hover over it to read the frequency and the level;
- the **attention** of the model: which phone each moment of the audio is attached to; the
  line is the path that gives the boundaries;
- the **phone posteriors**: how probable every phone is at each moment;
- the **top 5 of each phone**: its five candidates, 1st at the top, coloured by probability; with
  `--reference`, a green outline when your phone is the 1st candidate, a red one when it is among
  the others.

Drag to scroll, ⌘/Ctrl + mouse wheel to zoom, space to play. The address of the page follows the
view (e.g. `ABC_01.html#12.5-14.5`): copy it to show someone the same place.

Open the pages in a web browser (Safari, Chrome, Firefox, Edge). Other viewers, such as
JupyterLab's, block the plots and the sound.

The pages play the audio from where it was when the report was made, so keep the recordings in
place. If you want to move the results, or copy them to another computer (for example from a
server to your laptop), add `--copy_audio`: each recording is then copied into an `audio` folder
inside the results, and the pages play that copy.

```
JointRecAlign transcribe my_recordings --report --copy_audio -o results
```

### Comparing with your own transcription: `--reference`

If you have reference TextGrids (hand-made or from another aligner) with a phone tier, put them in
a folder with the same names as the recordings (`ABC_01.TextGrid` for `ABC_01.wav`) and add
`--reference`:

```
JointRecAlign transcribe my_recordings --report --reference my_textgrids
```

The summary then gives, for the corpus, the phone error rate (PER), how many boundaries are within
20 ms and 50 ms of yours, the median boundary error and how well the pauses match; the same figures
per recording are in `comparison.csv` and in the report, where your phones appear under the
model's (amber: different phone; red: phone only one of you has) and in red on the plots.
`confusion.csv` shows which phone the model wrote for each of your phones, for the whole corpus:
one row per phone of yours, one column per phone of the model, and how often each pair occurs
(the `deleted` column: your phone has no phone of the model; the `inserted` row: a phone of the
model has none of yours). It opens in Excel, LibreOffice or R; with `--report`, `index.html`
draws it as a coloured table, where the darkest cells are the most frequent errors (hover a cell
for its count and percentage).

- The tier used is the one named `phones` (or `phonemes`, `phonèmes`...), else the first one; choose
  it with `--ref_tier my_tier`.
- Empty intervals and labels such as `SIL`, `sil`, `sp`, `_`, `#` are pauses.
- If your symbols differ from the model's, add a map file (see "The model's phones" below).
  Labels that are not phones (noise, laughter...) can be left out with `--skip_labels noise,laugh`;
  the phones and pauses the model finds inside those intervals are then left out of the scores too.
- Your TextGrids are never modified.

#### The model's phones

The model writes 34 French phones (in IPA):

| | |
|---|---|
| oral vowels | `i e ɛ a ɔ o u y ø œ ə` |
| nasal vowels | `ɑ̃ ɛ̃ ɔ̃` |
| semi-vowels | `j w` |
| consonants | `p b t d k ɡ f v s z ʃ ʒ m n ɲ ŋ l ʁ` |

It has no `ɥ` (it writes `y`), no `œ̃` (it writes `ɛ̃`) and no `r` or `ʀ` (it writes `ʁ`); its `ɡ`
is the IPA letter, not the keyboard `g`.

**When your reference phones are not written with these symbols, add a map file.** Every
reference label that is not one of these phones counts as an error: the phone error rate goes up
(how many boundaries are within 20 ms and 50 ms does not change). The summary at the end of the run, also written in
`JointRecAlign.log`, lists these labels with how often they occur. Write a file `map.json` that
gives, for each of your labels, the model's phone, for example:

```
{"g": "ɡ", "ɥ": "y", "œ̃": "ɛ̃", "r": "ʁ", "a~": "ɑ̃", "E": "ɛ"}
```

and run the command again with `--ref_map map.json`. Labels you do not list are kept as they are.

### When you know what was said: `align`

`transcribe` recognises the phones itself. If you already know which phones were pronounced
(read words, logatomes such as /wawa/, a hand-made transcription without boundaries), give them to
the model and it only places the boundaries and the pauses (forced alignment):

```
JointRecAlign align my_recordings --phones my_phones
```

`my_phones` holds, for each recording, either a TextGrid with a phone tier (`ABC_01.TextGrid`,
the times do not matter) or a text file with the phones separated by spaces (`ABC_01.txt`
containing `w a w a`). The results are the same files as with `transcribe`, with exactly your
phones in the `phones` tier.

- Write the phones in IPA (`ɑ̃`, `ʁ`, `ʃ`...). `g`, `r` and `ʀ` are also accepted, and `ɥ` is read
  as `y` (the model writes it so). For other symbols, write a small file `map.json`, e.g.
  `{"a~": "ɑ̃", "H": "y"}`, and add `--phones_map map.json`; an unknown symbol stops that
  recording with a message that lists it.
- Pauses (`_`, `#`, `SIL`, empty intervals...) are left out: the model finds them itself.
- The `confidence` and `top2`...`top5` tiers still give what the **model** hears inside each
  phone. When they disagree with your phone (your phone is not the 1st candidate, or the 1st one is
  far below 1), the model did not hear it there: check that place first.
- `--report` and `--reference` work as with `transcribe`; `--phones_tier` chooses the tier.

`JointRecAlign --help` and `JointRecAlign transcribe --help` list all the options.

## 3. Read the results

For each recording `name.wav`, the results folder holds:

- `name.TextGrid`, to open in Praat with the recording, with 7 tiers:

  | tier | content |
  |---|---|
  | `phones` | the phone the model hears |
  | `confidence` | the model's probability for that phone |
  | `top2` ... `top5` | the next candidates, e.g. `p 0.050` |
  | `pauses` | `SIL` on every pause |

- `name.csv`, the same as a table (one row per phone), to open in Excel, LibreOffice or R;
- with `--report`: `name.html` and `index.html` (see above);
- `JointRecAlign.log`: the summary of the run.

### How far to trust the candidates

The probabilities are the model's own: the first phone is usually given 0.99 or more, even when it
is wrong, so do not read them as percentages. What is informative is the **order** of the
candidates. Compared with reference phone transcriptions of 4 kinds of French speech the model
never saw in training, when the first phone is wrong, the right phone is the 2nd candidate in 29
to 57 % of the cases and in the top 5 in 53 to 79 %, depending on the kind of speech.

So when you correct a phone, look at `top2` and `top3` first.

The model hears standard French phones. It does not mark diacritics or non-native or
pathological variants.

## 4. Update or remove

```
uv tool upgrade JointRecAlign          (newer version)
uv tool uninstall JointRecAlign        (remove the program)
```

To remove the model too, delete its cache folder (see step 1).

## Licence

The program is under the MIT licence. The model is under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): free for non-commercial use,
with attribution.
