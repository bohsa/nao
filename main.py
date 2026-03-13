import math
import time

import cv2
from flask import Flask, Response

app = Flask(__name__)

# QR content to track (edit this string to change the target)
TARGET_QR_TEXT = "NAO_TARGET"

# Use only one argument for older OpenCV versions
# 2 is usually the USB cam, 0 or 1 are NAO's face/mouth cams
camera = cv2.VideoCapture(2)

# Set resolution manually to save NAO's CPU/Bandwidth
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
camera.set(3, FRAME_WIDTH)  # 3 is CV_CAP_PROP_FRAME_WIDTH
camera.set(4, FRAME_HEIGHT)  # 4 is CV_CAP_PROP_FRAME_HEIGHT

qr_detector = cv2.QRCodeDetector()

# Latest measurements shared with /direction
latest_direction = {
	"timestamp": 0.0,
	"found": False,
	"matched": False,
	"qr_text": "",
	"center_x": None,
	"center_y": None,
	"distance_px": None,
	"angle_deg": None,
}


def clamp(value, min_value, max_value):
	return max(min_value, min(value, max_value))


def compute_direction(qr_points, qr_text):
	# Compute center of the QR bounding polygon
	points = qr_points.reshape(-1, 2)
	center_x = float(points[:, 0].mean())
	center_y = float(points[:, 1].mean())

	dx = center_x - (FRAME_WIDTH / 2.0)
	dy = center_y - (FRAME_HEIGHT / 2.0)

	# Distance from image center in pixels
	distance_px = math.hypot(dx, dy)

	# Map horizontal displacement to angle in [-45, 45]
	angle_deg = (dx / (FRAME_WIDTH / 2.0)) * 45.0
	angle_deg = clamp(angle_deg, -45.0, 45.0)

	latest_direction.update(
		{
			"timestamp": time.time(),
			"found": True,
			"matched": qr_text == TARGET_QR_TEXT,
			"qr_text": qr_text,
			"center_x": round(center_x, 2),
			"center_y": round(center_y, 2),
			"distance_px": round(distance_px, 2),
			"angle_deg": round(angle_deg, 2),
		}
	)


def gen_frames():
	while True:
		success, frame = camera.read()
		if not success:
			break

		qr_text, qr_points, _ = qr_detector.detectAndDecode(frame)
		if qr_points is not None and qr_text:
			compute_direction(qr_points, qr_text)
		else:
			latest_direction.update(
				{
					"timestamp": time.time(),
					"found": False,
					"matched": False,
					"qr_text": "",
					"center_x": None,
					"center_y": None,
					"distance_px": None,
					"angle_deg": None,
				}
			)

		# Encode as JPEG
		ret, buffer = cv2.imencode(".jpg", frame)
		if not ret:
			continue
		frame_bytes = buffer.tobytes()
		yield (
			b"--frame\r\n"
			b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
		)


@app.route("/")
def index():
	return '<html><body><h1>NAO USB Stream</h1><img src="/video_feed"></body></html>'


@app.route("/video_feed")
def video_feed():
	return Response(
		gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
	)


@app.route("/direction")
def direction():
	if not latest_direction["found"]:
		return "QR not found"

	if not latest_direction["matched"]:
		return (
			"QR found but text does not match. "
			f"Found: {latest_direction['qr_text']}"
		)

	return (
		f"qr_text={latest_direction['qr_text']} | "
		f"center=({latest_direction['center_x']},{latest_direction['center_y']}) | "
		f"distance_px={latest_direction['distance_px']} | "
		f"angle_deg={latest_direction['angle_deg']}"
	)


if __name__ == "__main__":
	# use_reloader=False is MANDATORY to avoid the "Busy" error
	app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
