# Scanned Exam Processor

Production-oriented OpenCV pipeline for scanned exam sheets.

## Features

- Converts every PDF page to a 300 DPI image.
- Processes pages sequentially; every two PDF pages are grouped into one exam folder.
- Detects the outer paper contour and applies perspective correction.
- Detects thick black L-shaped registration markers using shape verification, not only area/aspect ratio.
- Groups markers into marker-framed answer rectangles and recovers missing corners when possible.
- Crops answer regions, QR codes, and Student ID sections.
- Classifies pages as front/back from detected layout evidence.
- Saves debug overlays for page contour, markers, answer rectangles, QR, and final crops.
- Uses logging, typed objects, and configurable parameters.

## Install Runtime Dependencies

The implementation uses only:

- Python standard library
- OpenCV (`cv2`)
- NumPy
- pdf2image
- pyzbar
- pathlib

You also need Poppler available for `pdf2image`.

```bash
pip install opencv-python numpy pdf2image pyzbar
```

On Windows, install Poppler and pass `--poppler-path` if it is not on `PATH`.

## Run

```bash
python -m exam_processor.cli input.pdf --output processed_exams --debug
```

Optional:

```bash
python -m exam_processor.cli input.pdf \
  --output processed_exams \
  --dpi 300 \
  --target-width 3508 \
  --target-height 2480 \
  --debug \
  --poppler-path C:\poppler\Library\bin
```

The default target size is landscape A4-spread-like (`3508 x 2480`) because the attached samples are two-page spreads. If your PDF pages are single portrait A4 pages, use `--target-width 2480 --target-height 3508`.

## Output Structure

```text
processed_exams/
  Exam_001/
    page1_original.png
    page1_warped.png
    page1_answers.png
    page1_student_id.png
    page1_qr.png
    page1_debug.png
    page2_original.png
    page2_warped.png
    page2_answers.png
    page2_debug.png
    qr.txt
```

When a page contains multiple answer regions, the processor also writes:

```text
page1_answer_01.png
page1_answer_02.png
...
```

`pageN_answers.png` is a contact sheet of all answer crops from that page.

## Tuning

Start with `--debug`. Inspect:

- `pageN_debug_page_contour.png`
- `pageN_debug_markers.png`
- `pageN_debug_answer_rectangles.png`
- `pageN_debug_qr.png`
- `pageN_debug.png`

Then tune `ProcessorConfig` in `exam_processor/config.py` if your print scale, marker thickness, or scan quality differs.

