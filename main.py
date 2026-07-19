import cv2
import numpy as np


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Reduce small noise in a binary color mask."""
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detect_color(
    frame: np.ndarray,
    mask: np.ndarray,
    label: str,
    box_color: tuple[int, int, int],
    minimum_area: int = 700,
) -> None:
    """Draw a rectangle and label around detected colored objects."""
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < minimum_area:
            continue

        x, y, width, height = cv2.boundingRect(contour)

        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            box_color,
            2,
        )

        text_y = y - 10 if y > 25 else y + 25
        cv2.putText(
            frame,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            box_color,
            2,
            cv2.LINE_AA,
        )


def main() -> None:
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: The camera could not be opened.")
        print("Close other camera applications and try again.")
        return

    print("Color Recognition is running.")
    print("Show a red, green, or blue object to the camera.")
    print("Press Q to close the program.")

    while True:
        success, frame = camera.read()

        if not success:
            print("Error: Could not read a frame from the camera.")
            break

        frame = cv2.flip(frame, 1)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red has two ranges in the HSV color space.
        red_mask_1 = cv2.inRange(
            hsv_frame,
            np.array([0, 100, 70]),
            np.array([10, 255, 255]),
        )
        red_mask_2 = cv2.inRange(
            hsv_frame,
            np.array([170, 100, 70]),
            np.array([179, 255, 255]),
        )
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

        green_mask = cv2.inRange(
            hsv_frame,
            np.array([35, 70, 60]),
            np.array([85, 255, 255]),
        )

        blue_mask = cv2.inRange(
            hsv_frame,
            np.array([90, 70, 60]),
            np.array([130, 255, 255]),
        )

        red_mask = clean_mask(red_mask)
        green_mask = clean_mask(green_mask)
        blue_mask = clean_mask(blue_mask)

        detect_color(frame, red_mask, "RED", (0, 0, 255))
        detect_color(frame, green_mask, "GREEN", (0, 255, 0))
        detect_color(frame, blue_mask, "BLUE", (255, 0, 0))

        cv2.putText(
            frame,
            "Press Q to quit",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Color Recognition Using OpenCV", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
