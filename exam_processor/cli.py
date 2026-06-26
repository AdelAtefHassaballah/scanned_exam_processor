from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import ProcessorConfig
from .pipeline import ExamProcessor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process scanned exam-sheet PDFs.")
    parser.add_argument("pdf", type=Path, help="Input PDF containing scanned exam pages.")
    parser.add_argument("--output", type=Path, default=Path("processed_exams"), help="Output directory.")
    parser.add_argument("--dpi", type=int, default=300, help="PDF render DPI.")
    parser.add_argument("--target-width", type=int, default=3508, help="Warped page width in pixels.")
    parser.add_argument("--target-height", type=int, default=2480, help="Warped page height in pixels.")
    parser.add_argument("--debug", action="store_true", help="Write debug overlay images.")
    parser.add_argument("--poppler-path", type=Path, default=None, help="Optional Poppler bin path for pdf2image.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = ProcessorConfig(
        dpi=args.dpi,
        target_width=args.target_width,
        target_height=args.target_height,
        output_root=args.output,
        debug=args.debug,
        poppler_path=args.poppler_path,
    )

    processor = ExamProcessor(config)
    processor.process_pdf(args.pdf)


if __name__ == "__main__":
    main()

