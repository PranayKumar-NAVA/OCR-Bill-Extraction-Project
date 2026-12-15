# OCR and RapidOCR Basics

## What is OCR?

OCR means **Optical Character Recognition**. It is the process of reading text from an image, photograph, scan, or PDF page.

For example:

```text
Image containing "TOTAL 500"
        |
        v
OCR engine
        |
        v
Detected text: "TOTAL 500"
```

OCR normally has two stages:

1. **Text detection**
   - Finds areas that contain text.
   - Returns bounding boxes or polygons around text regions.

2. **Text recognition**
   - Reads the characters inside each detected region.
   - Returns recognized text and a confidence score.

A typical OCR result is:

```json
{
  "box": [[100, 50], [200, 50], [200, 70], [100, 70]],
  "text": "Invoice",
  "conf": 0.98
}
```

- `box` contains the position of the detected text.
- `text` contains the recognized characters.
- `conf` is the confidence score from `0` to `1`.

A score of `0.98` indicates high confidence, but confidence is not the same as proven accuracy. Blur, shadows, tilted pages, uncommon fonts, handwriting, and poor-quality images can reduce OCR accuracy.

In this project, preprocessing is performed before OCR. Preprocessing cleans, resizes, contrasts, denoises, and, when required, deskews the image. The preprocessed image is then passed to RapidOCR, PaddleOCR, and EasyOCR.

## OCR in `src/ocr.py`

The OCR script in [ocr.py](/d:/Assignment-1/OCR-1/src/ocr.py) supports three engines:

| Engine | Runtime |
|---|---|
| RapidOCR | ONNX Runtime |
| PaddleOCR | PaddlePaddle |
| EasyOCR | PyTorch |

The engines return different native result formats. `ocr.py` converts each result into a common format containing `box`, `text`, and `conf`.

For every image, the script may create:

- `.jpg`: image with colored text boxes.
- `.txt`: recognized text grouped into visual lines.
- `.json`: raw box, text, and confidence information.
- `summary.json`: timing, memory, line, box, and confidence statistics.

The text box color shows confidence:

- Green: confidence greater than or equal to `0.9`.
- Orange: confidence from `0.7` to below `0.9`.
- Red: confidence below `0.7`.

## What is RapidOCR?

RapidOCR is an OCR package that runs already-exported OCR models with ONNX Runtime.

In this project, [RapidOCREngine](/d:/Assignment-1/OCR-1/src/ocr.py:40) initializes it as follows:

```python
from rapidocr_onnxruntime import RapidOCR

self.engine = RapidOCR()
```

It then sends an image to the engine:

```python
result, _ = self.engine(img_bgr)
```

RapidOCR normally runs these stages:

```text
Preprocessed image
        |
        v
Text detection model
        |
        v
Text regions
        |
        v
Text recognition model
        |
        v
Text and confidence
```

The detection model finds text locations. The recognition model reads characters from those locations. RapidOCR returns one result containing the text polygon, recognized text, and confidence.

## How RapidOCR uses ONNX

ONNX is an open format for representing machine-learning models. ONNX Runtime is the engine that loads and executes ONNX models.

For RapidOCR, the general model flow is:

```text
PaddleOCR-compatible PP-OCR model
        |
        | exported beforehand
        v
ONNX model files
        |
        v
rapidocr-onnxruntime package
        |
        v
ONNX Runtime
        |
        v
Text, box coordinates, and confidence
```

The ONNX conversion does not happen inside [ocr.py](/d:/Assignment-1/OCR-1/src/ocr.py). The RapidOCR package and its model resources contain the already-exported ONNX model files.

When `RapidOCR()` is created, the package loads its default ONNX models and initializes ONNX Runtime inference. The script then calls the engine for each image.

## RapidOCR package versions

The versions declared in [requirements.txt](/d:/Assignment-1/OCR-1/requirements.txt) are:

| Component | Version | Purpose |
|---|---:|---|
| `rapidocr-onnxruntime` | 1.4.4 | Provides the RapidOCR wrapper and model resources |
| `onnxruntime` | 1.23.2 | Executes the ONNX OCR models |

These are separate pieces of version information:

- `rapidocr-onnxruntime 1.4.4` is the Python package version.
- `onnxruntime 1.23.2` is the runtime library version.
- The detection and recognition model versions are determined by the ONNX model files included with the RapidOCR package.

The project does not specify custom RapidOCR model names. Therefore, `RapidOCR()` uses the package's default ONNX detection and recognition models.

## RapidOCR versus direct PaddleOCR

RapidOCR and direct PaddleOCR can use related PP-OCR technology, but they use different inference runtimes.

```text
PaddleOCR
Image -> PaddleOCR API -> PaddlePaddle runtime -> Text

RapidOCR
Image -> RapidOCR API -> ONNX Runtime -> Text
```

For this project:

- RapidOCR package: `rapidocr-onnxruntime==1.4.4`
- ONNX Runtime: `onnxruntime==1.23.2`
- Direct PaddleOCR: `paddleocr==3.8.0`
- PaddlePaddle runtime: `paddlepaddle==3.3.1`

The direct [PaddleEngine](/d:/Assignment-1/OCR-1/src/ocr.py:56) loads PaddleOCR directly. It does not convert the model to ONNX or execute it through ONNX Runtime. It uses the PaddleOCR 3.x `predict()` API because the installed PaddleOCR major version is `3`.

RapidOCR is generally lighter and faster to use on CPU, while direct PaddleOCR provides the PaddleOCR API and PaddlePaddle inference implementation. Model accuracy and speed must still be measured on the project's documents rather than assumed from the package or runtime name.

## What is PaddleOCR?

PaddleOCR is an OCR framework developed for the PaddlePaddle machine-learning ecosystem. It provides text detection, text recognition, orientation detection, and document-oriented OCR features.

In this project, the direct PaddleOCR engine is implemented in [PaddleEngine](/d:/Assignment-1/OCR-1/src/ocr.py:56):

```python
import paddleocr

self.engine = paddleocr.PaddleOCR(
    device="cpu",
    enable_mkldnn=False,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
```

The installed package versions are:

| Component | Version | Purpose |
|---|---:|---|
| `paddleocr` | 3.8.0 | Provides the OCR API and pipeline |
| `paddlepaddle` | 3.3.1 | Provides the PaddlePaddle model runtime |
| `paddlex` | 3.8.0 | Supports PaddleOCR 3.x pipelines |

PaddleOCR runs directly through PaddlePaddle. It does not convert its models to ONNX or run through ONNX Runtime in [ocr.py](/d:/Assignment-1/OCR-1/src/ocr.py).

## How PaddleOCR works

PaddleOCR normally processes an image using separate models:

```text
Preprocessed image
        |
        v
Text detection model
        |
        v
Text region detection
        |
        v
Text recognition model
        |
        v
Recognized text and confidence
```

The text detection model finds text areas and produces detection b box. The recognition model reads the characters inside each detection b box.

The project disables several optional document features to keep the OCR job focused:

- Document orientation classification is disabled.
- Document unwarping is disabled.
- Text-line orientation detection is disabled.
- MKLDNN acceleration is disabled to avoid oneDNN/PIR crashes on some CPU builds.

The engine still runs on the CPU:

```python
device="cpu"
```

## PaddleOCR 2.x and 3.x API difference

The code supports both older PaddleOCR 2.x and current PaddleOCR 3.x APIs.

It reads the installed major version:

```python
major = int(paddleocr.__version__.split(".")[0])
```

### PaddleOCR 3.x

This project uses PaddleOCR **3.8.0**, so it follows the 3.x path:

```python
self.engine.predict(img_bgr)
```

The result is read from the returned object's `json["res"]` data:

- `rec_texts`: recognized text values.
- `rec_scores`: recognition confidence values.
- `rec_polys`: text detection b box coordinates.
- `dt_polys`: fallback text detection b box.

The code combines these values into the project's common format:

```json
{
  "box": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
  "text": "recognized text",
  "conf": 0.99
}
```

### PaddleOCR 2.x

For PaddleOCR 2.x, the code uses the older API:

```python
self.engine.ocr(img_bgr, cls=True)
```

Each result line contains:

- A four-point text box.
- A recognized text string.
- A recognition confidence score.

The code does not use the 2.x API in the current environment because `paddleocr==3.8.0` is installed.

## PaddleOCR model information

PaddleOCR 3.8.0 loads the default PaddleOCR text detection and recognition models unless custom model names are supplied.

The `PaddleEngine` constructor accepts optional values:

```python
PaddleEngine(det_model="detection_model_name",
             rec_model="recognition_model_name")
```

The project currently does not pass custom model names. Therefore, it uses PaddleOCR's default models:

- A text detection model.
- A text recognition model.
- The English OCR pipeline is enabled through the PaddleOCR 3.x defaults and the project's configuration.

The exact internal model names and model files are managed by PaddleOCR/PaddleX. They are downloaded or loaded through the installed PaddleOCR package and are not exported to ONNX by [ocr.py](/d:/Assignment-1/OCR-1/src/ocr.py).

PaddleOCR package version `3.8.0` is different from:

- The PaddlePaddle runtime version `3.3.1`.
- The PaddleOCR model files selected internally by PaddleOCR.
- The ONNX model files used by RapidOCR.

The package version identifies the installed Python library and API. It does not by itself identify every detection or recognition model file.

## PaddleOCR versus RapidOCR

| Property | PaddleOCR | RapidOCR |
|---|---|---|
| Python package | `paddleocr==3.8.0` | `rapidocr-onnxruntime==1.4.4` |
| Runtime | PaddlePaddle | ONNX Runtime |
| CPU inference | Yes | Yes |
| ONNX conversion in `ocr.py` | No | No |
| API in this project | `predict()` for PaddleOCR 3.x | `RapidOCR(img)` |
| Primary purpose | Full PaddleOCR 3.x pipeline | Lightweight ONNX OCR wrapper |

Direct PaddleOCR executes PaddleOCR/PaddlePaddle model files. RapidOCR executes pre-exported ONNX model files. The two engines may use related PP-OCR technology, but they do not execute models in the same runtime.

## What is EasyOCR?

EasyOCR is an OCR package that uses PyTorch neural-network models to detect and recognize text.

In this project, [EasyOCREngine](/d:/Assignment-1/OCR-1/src/ocr.py:100) is initialized as:

```python
import easyocr

reader = easyocr.Reader(
    ["en"],
    gpu=False,
    verbose=False,
)
```

The `["en"]` value means that English is used as the OCR language.

The project versions are:

| Component | Version | Purpose |
|---|---:|---|
| `easyocr` | 1.7.2 | Provides the EasyOCR API |
| `torch` | 2.14.1 | Executes EasyOCR PyTorch models |
| `torchvision` | 0.29.2 | Provides supporting PyTorch vision operations |
| `opencv-python` | 5.1.0.95 | Reads and prepares images in the project |

## How EasyOCR works

EasyOCR normally processes an image in two stages:

```text
Preprocessed image
        |
        v
Text detection network
        |
        v
Text regions
        |
        v
Text recognition network
        |
        v
Recognized text and confidence
```

The project sends the image to EasyOCR with:

```python
self.engine.readtext(img_bgr)
```

EasyOCR returns results such as:

```python
[
    (box, text, confidence),
    (box, text, confidence),
]
```

For example:

```python
(
    [[100, 50], [200, 50], [200, 70], [100, 70]],
    "Invoice",
    0.97,
)
```

[ocr.py](/d:/Assignment-1/OCR-1/src/ocr.py) converts this result into the project's common format:

```json
{
  "box": [[100, 50], [200, 50], [200, 70], [100, 70]],
  "text": "Invoice",
  "conf": 0.97
}
```

The output contains:

- A four-point text bounding box.
- The recognized text.
- A recognition confidence score.

## EasyOCR model information

EasyOCR generally uses a pretrained text detector and a pretrained recognition model.

When `easyocr.Reader(["en"], gpu=False, verbose=False)` is created, it:

1. Downloads or locates the required English model resources when needed.
2. Loads the detector and recognizer into memory.
3. Configures them to run on the CPU.
4. Keeps the reader ready so images can be processed by `readtext()`.

The project uses the EasyOCR default English detector and recognizer models for EasyOCR package **1.7.2**. Custom model names are not configured in [ocr.py](/d:/Assignment-1/OCR-1/src/ocr.py).

The model files are separate from the EasyOCR Python package version. `easyocr==1.7.2` identifies the installed library, while the downloaded detection and recognition model files determine the internal neural-network weights used by that library.

## CPU-only execution

EasyOCR can run on a GPU or CPU.

This project explicitly disables GPU inference:

```python
gpu=False
```

Therefore, EasyOCR uses the CPU and PyTorch rather than CUDA GPU acceleration.

CPU execution makes the engine portable, but it can be slower than GPU execution. It may also use a large amount of RAM because the detector and recognition model remain loaded for the run.

## EasyOCR versus RapidOCR and PaddleOCR

| Property | EasyOCR | RapidOCR | PaddleOCR |
|---|---|---|---|
| Runtime | PyTorch | ONNX Runtime | PaddlePaddle |
| Python package | `easyocr==1.7.2` | `rapidocr-onnxruntime==1.4.4` | `paddleocr==3.8.0` |
| Project device | CPU | CPU | CPU |
| Project language | English | Package default | English OCR configured by PaddleOCR defaults |
| Model format | PyTorch models | ONNX models | PaddleOCR/PaddlePaddle models |

The three engines recognize text differently:

```text
EasyOCR:
Image -> EasyOCR API -> PyTorch model -> Text

RapidOCR:
Image -> RapidOCR API -> ONNX model -> Text

PaddleOCR:
Image -> PaddleOCR API -> PaddlePaddle model -> Text
```

EasyOCR is primarily useful in this project as an independent OCR comparison. Accuracy, confidence, speed, memory usage, and the number of detected boxes should be measured against the project ground truth rather than judged only from the confidence score.