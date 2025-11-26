import cv2
import numpy
import typer

from pathlib import Path
from typing_extensions import Annotated
from ultralytics import YOLO


app = typer.Typer(add_completion=False, no_args_is_help=False, help=__doc__)


def run(video: str, model_name: str) -> None:
    cap = cv2.VideoCapture(video)
    model = YOLO(model_name)

    if not Path(model_name).with_suffix(".mlmodel").exists():
        # Export the model to CoreML format and load it
        model_name = model.export(format="coreml", imgsz=640)
        model = YOLO(model_name)
    else:
        model = YOLO(Path(model_name).with_suffix(".mlmodel"))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # skip every second frame to boost performance drastically
        frame_count += 1
        if frame_count % 2 != 0:  # process every other frame
            continue

        results = model(frame, device="mps", imgsz=640)
        result = results[0]
        bboxes = numpy.array(result.boxes.xyxy.cpu(), dtype="int")
        classes = numpy.array(result.boxes.cls.cpu(), dtype="int")

        for cls, bbox in zip(classes, bboxes):
            (x, y, x2, y2) = bbox
            cv2.rectangle(frame, (x, y), (x2, y2), (0, 0, 225), 2)
            cv2.putText(frame, str(cls), (x, y - 5), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 225), 2)

        display_frame = cv2.resize(frame, (640, 360))
        cv2.imshow("Img", display_frame)
        key = cv2.waitKey(1)
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


@app.command()
def main(
    video: Annotated[
        str,
        typer.Argument(
            envvar="VIDEO",
            help="The video to analyze",
        ),
    ],
    model: Annotated[
        str,
        typer.Argument(
            envvar="MODEL",
            help="The YOLO model name",
        ),
    ] = "yolov8n",
) -> None:
    run(video=video, model_name=model)


if __name__ == "__main__":
    app()
