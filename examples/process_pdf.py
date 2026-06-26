from pathlib import Path

from exam_processor import ExamProcessor, ProcessorConfig


config = ProcessorConfig(
    dpi=300,
    target_width=3508,
    target_height=2480,
    output_root=Path("processed_exams"),
    debug=True,
)

ExamProcessor(config).process_pdf(Path("input.pdf"))

