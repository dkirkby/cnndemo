# Lecture 4 case study: getting started

This page gets the case study notebook, `finetune.ipynb`, running on your own
laptop. You fine-tune ResNet-18, a convolutional network pretrained on
ImageNet, to classify 21 kinds of aerial scenes.

**Do steps 1–5 before class.** They download about 700 MB (about 3.5 GB on
Linux), most of it PyTorch and the images, and a lecture hall's network is no place for that.
Step 6 is what you do in class.

Every command goes in a terminal:

- **Mac:** Terminal (in Applications → Utilities).
- **Windows:** PowerShell (Start menu → type "PowerShell").
- **Linux:** your usual terminal.

Commands that differ between systems are given once for each. All the
others are the same everywhere.

## What you need

| | Mac | Windows | Linux |
| --- | --- | --- | --- |
| **Computer** | Apple silicon (M1 or later), macOS 14 or later | 64-bit Intel or AMD processor, Windows 10 or 11 | 64-bit (x86-64 or ARM), glibc 2.28 or later: any mainstream distribution from 2019 on (`ldd --version` prints it) |
| **Download** | about 700 MB | about 700 MB | about 3.5 GB (see below) |
| **Disk** | about 2 GB | about 2 GB (estimated) | several GB more than on a Mac |
| **Runs on** | the Apple GPU | the CPU | an NVIDIA GPU if you have one, otherwise the CPU |
| **Tested** | yes, on two MacBook Pros | not yet | not yet |

- **Intel Macs** and **Windows on ARM** (Snapdragon laptops, for example) are
  not supported: PyTorch 2.15, which this project uses, has no build for
  either.
- **On Linux**, PyTorch includes NVIDIA's CUDA libraries, whether or not you
  have an NVIDIA GPU. That is what makes the download about 3.5 GB.
- **On Windows**, the PyTorch that gets installed uses the CPU only, even if
  the laptop has an NVIDIA GPU. The notebook runs fine on a CPU, just more
  slowly. For a sense of scale, on the CPUs of the two MacBook Pros tested,
  the linear probe took 43–52 seconds and each training epoch 28–35 seconds,
  so the five-epoch fine-tune takes a few minutes. Many laptop CPUs are
  slower.

Windows and Linux are not tested yet. If a step fails, the error message is
what helps: bring it to class or office hours.

## 1. Install git

git downloads the project's code.

**Mac:**

```
xcode-select --install
```

If it says the command line tools are already installed, you already have
git.

**Windows:**

```
winget install --id Git.Git -e --source winget
```

Or download the installer from [git-scm.com](https://git-scm.com/download/win)
and accept its defaults. **Then close PowerShell and open a new one**, so it
finds `git`.

**Linux:** use your distribution's package manager. On Ubuntu or Debian:

```
sudo apt install git
```

On Fedora: `sudo dnf install git`.

Check that it worked, on any system:

```
git --version
```

## 2. Install uv

uv installs Python and every package the notebook needs. It keeps all of
them inside the project's folder, so nothing else on your computer changes.
These commands come from
[uv's installation page](https://docs.astral.sh/uv/getting-started/installation/).

**Mac or Linux:**

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On a Mac with Homebrew, `brew install uv` also works.

**Windows:**

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Or `winget install --id=astral-sh.uv -e`.

**Then close the terminal and open a new one**, and check that it worked:

```
uv --version
```

You do not need to install Python yourself, and you never need `pip` for this
project.

## 3. Get the code

Go to the folder where you want the project. Your home folder is fine: a new
terminal starts there. Then run:

```
git clone https://github.com/dkirkby/cnndemo.git
cd cnndemo
```

On Windows, keep the path short, like `C:\Users\<you>\cnndemo`. Some packages
have deeply nested files, and Windows can refuse paths longer than 260
characters.

**Every command from here on runs inside the `cnndemo` folder.** If you open
a new terminal later, `cd cnndemo` first.

## 4. Set up the Python environment

```
uv sync
```

This downloads Python 3.12 (if you do not already have it) and the exact
package versions listed in `uv.lock`, most of it PyTorch. It puts them in a
`.venv` folder inside `cnndemo`. It takes a few minutes, longer on Linux.

You never need to "activate" the environment: putting `uv run` in front of a
command runs it inside the environment.

## 5. Download the data and the weights

```
uv run cnndemo data
```

It asks before each of the two downloads (type `y` and press Enter), and
checks each file's SHA-256 afterward:

- **the UC Merced Land Use images**: 317 MiB, from a copy on Hugging Face.
  They are unpacked into `cnndemo/data/`.
- **ResNet-18's ImageNet weights**: 44.7 MiB, from download.pytorch.org,
  into PyTorch's cache folder in your home folder (`.cache/torch`).

It finishes by printing the split, the same for everyone in the class:
`split: {'train': 1260, 'val': 420, 'test': 420}`.

**Before class, you are done once this command finishes without an error.**

## 6. Open the notebook

```
uv run jupyter lab notebooks/finetune.ipynb
```

JupyterLab opens in your web browser, with the notebook. Run the cells in
order, from the top: click in a cell and press **Shift+Enter**.

- The first code cell prints `device:`, which is where the network runs:
  `mps` is the Apple GPU, `cuda` an NVIDIA GPU, and `cpu` the processor.
- It then loads all 2,100 images. Once it reports how many it loaded, the
  setup is working.

The notebook explains each step: a linear probe, then a five-epoch full
fine-tune, then what the model gets wrong, your results next to the
instructor's, and what fine-tuning did to ResNet-18's ImageNet answers. Its
last section, which is optional, exports your model so you can run it in the
[browser demo](https://dkirkby.github.io/cnndemo/).

**To stop**, close the browser tab, then press **Ctrl+C** in the terminal
(and answer `y` if JupyterLab asks). **To come back later:**

```
cd cnndemo
uv run jupyter lab notebooks/finetune.ipynb
```

## If something goes wrong

- **`git`, or `uv`, is "not recognized" or "command not found"**: open a new
  terminal. The installers change your PATH, and terminals that were already
  open do not see the change.
- **`uv sync` says there is no matching distribution for torch**: your
  computer is one PyTorch 2.15 does not support. That means an Intel Mac,
  macOS older than 14, Windows on ARM, or a 32-bit system.
- **Windows: importing torch fails with a DLL error** (for example, one that
  names `fbgemm.dll` or `c10.dll`): install Microsoft's
  [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)
  (the X64 version), then try again.
- **`uv run cnndemo data` stops partway through a download**: run it again.
  Files already downloaded and checked are kept, and an incomplete download
  starts over.
- **`uv run cnndemo data` says "expected 2,100 images"**: unpacking the
  images was interrupted. Delete the folder `cnndemo/data/UCMerced_LandUse`
  (not the zip next to it) and run the command again.
- **The notebook's first code cell fails with `FileNotFoundError`**: step 5
  has not finished. Run `uv run cnndemo data` again, from inside the
  `cnndemo` folder, then restart the notebook (Kernel → Restart Kernel).
- **JupyterLab does not open a browser**: the terminal prints a link starting
  `http://localhost:8888/lab?token=`. Paste it into your browser.

## Removing it all afterward

Everything is in the `cnndemo` folder, apart from ResNet-18's weights (45 MB)
in PyTorch's cache. From the folder that **contains** `cnndemo`:

**Mac or Linux:**

```
rm -rf cnndemo
rm ~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth
```

**Windows:**

```
Remove-Item -Recurse -Force cnndemo
Remove-Item $HOME\.cache\torch\hub\checkpoints\resnet18-f37072fd.pth
```

uv also keeps a cache of everything it downloaded. To clear it, run
`uv cache clean`. To remove uv itself, see
[uv's uninstall instructions](https://docs.astral.sh/uv/getting-started/installation/#uninstallation).
