"""
Face Detection + Attention Scoring using OpenCV
================================================
This script opens your webcam, detects faces, and checks whether
the person is looking at the center of the screen.

  ✅ Face in center  → "Attentive"  (green label)
  ❌ Face off-center → "Distracted" (red label)
  📊 Attention Score → live % shown on screen

WHAT YOU NEED TO INSTALL (run this in your terminal/command prompt):
----------------------------------------------------------------------
    pip install opencv-python

That's it! Just one package.
"""

# cv2 is the OpenCV library — it handles cameras, images, and computer vision
import cv2
# collections.deque is a list with a maximum length — old entries drop off automatically
from collections import deque
# csv lets us read/write comma-separated value files (like a simple spreadsheet)
import csv
# os lets us check whether the CSV file already exists (so we know if we need a header row)
import os
# datetime gives us the current date and time for the timestamp column
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Load the Face Detector
# ─────────────────────────────────────────────────────────────────────────────
# OpenCV comes with pre-trained "cascade classifiers" — these are files that
# already know what a human face looks like. We just load one and use it!
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Open the Webcam
# ─────────────────────────────────────────────────────────────────────────────
# 0 means "use the first/default camera" (your built-in laptop webcam).
# If you have an external webcam, try 1 instead.
cap = cv2.VideoCapture(0)

# Make sure the webcam opened successfully
if not cap.isOpened():
    print("❌ Error: Could not open webcam. Make sure it's connected and not in use.")
    exit()

# ─────────────────────────────────────────────────────────────────────────────
# ASK FOR STUDENT NAME
# ─────────────────────────────────────────────────────────────────────────────
# We collect the name BEFORE opening the webcam so the session is tied to a
# specific person from the very first frame.
# input() pauses the program and waits for the user to type something + press Enter.
student_name = input("Enter student name: ").strip()

# If the user just pressed Enter without typing anything, use a fallback name
# so the CSV row is never left blank.
if not student_name:
    student_name = "Unknown"

print(f"\n👤 Session started for: {student_name}")
print("✅ Webcam opened! Press 'Q' to quit.")

# ─────────────────────────────────────────────────────────────────────────────
# COUNTERS & SLIDING WINDOW — initialized once, before the loop starts
# ─────────────────────────────────────────────────────────────────────────────
# total_frames / attentive_frames → all-time counters (used only for the
#   final terminal summary when you press Q)
total_frames    = 0
attentive_frames = 0

# WINDOW_SIZE controls how many recent frames the live score is based on.
# At ~30 fps, 60 frames ≈ 2 seconds of history.
# → Increase for a slower, smoother score.
# → Decrease for a faster, more reactive score.
WINDOW_SIZE = 60

# attention_window is a deque (a capped list) that stores one value per frame:
#   1 → face was in center (attentive)
#   0 → face was not in center, or no face detected (distracted / absent)
#
# When the deque is full and a new value is appended, the oldest value
# automatically falls off the left end — so it always reflects only the
# most recent WINDOW_SIZE frames.
attention_window = deque(maxlen=WINDOW_SIZE)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Read Frames in a Loop (this is what makes it "real-time")
# ─────────────────────────────────────────────────────────────────────────────
while True:
    # cap.read() grabs one frame (a single photo) from the webcam
    # 'success' is True if the frame was captured correctly
    # 'frame'   is the actual image (as a grid of pixel values)
    success, frame = cap.read()

    if not success:
        print("❌ Failed to read frame from webcam. Exiting.")
        break

    # ── Count this frame (all-time total) ────────────────────────────────────
    # Incremented before detection so every frame is counted.
    total_frames += 1

    # ── Assume distracted until proven otherwise ──────────────────────────────
    # We default to 0 (not attentive) at the start of each frame.
    # If a face IS found in the center zone below, we flip it to 1.
    # This single value will be pushed into the sliding window at the end.
    frame_attentive = 0

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: Convert to Grayscale
    # ─────────────────────────────────────────────────────────────────────────
    # Face detection works better on grayscale images (black & white).
    # This also makes processing faster.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5: Get the Frame Dimensions and Define the "Center Zone"
    # ─────────────────────────────────────────────────────────────────────────
    # frame.shape returns (height, width, channels)
    frame_h, frame_w = frame.shape[:2]

    # We define the center zone as the middle 40% of the frame (both axes).
    # If the face's center point falls inside this zone → Attentive.
    # You can tune this percentage to make the zone larger or smaller.
    zone_margin_x = frame_w * 0.30   # 30% margin on left and right
    zone_margin_y = frame_h * 0.30   # 30% margin on top and bottom

    zone_x1 = int(zone_margin_x)          # left edge of center zone
    zone_x2 = int(frame_w - zone_margin_x) # right edge of center zone
    zone_y1 = int(zone_margin_y)          # top edge of center zone
    zone_y2 = int(frame_h - zone_margin_y) # bottom edge of center zone

    # Draw the center zone as a faint blue rectangle so you can see it
    cv2.rectangle(frame, (zone_x1, zone_y1), (zone_x2, zone_y2), (255, 180, 0), 2)
    cv2.putText(frame, "Center Zone", (zone_x1 + 5, zone_y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6: Detect Faces
    # ─────────────────────────────────────────────────────────────────────────
    # detectMultiScale scans the image at different sizes to find faces.
    # It returns a list of rectangles — one for each face found.
    #
    # Parameters explained:
    #   scaleFactor=1.1   → How much to shrink the image each pass (1.1 = 10%)
    #   minNeighbors=5    → How many overlapping detections needed to confirm a face
    #                       (higher = fewer false positives, but might miss some faces)
    #   minSize=(30, 30)  → Ignore anything smaller than 30x30 pixels
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 7: For Each Face — Check Attention & Draw Labels
    # ─────────────────────────────────────────────────────────────────────────
    # 'faces' is a list like: [(x, y, width, height), ...]
    # Each entry tells us where one face is in the frame.
    for (x, y, w, h) in faces:

        # --- Find the center point of this face ---
        # The face bounding box starts at (x, y) with size (w, h).
        # The center is simply the midpoint of that box.
        face_center_x = x + w // 2
        face_center_y = y + h // 2

        # --- Check if the face center is inside the center zone ---
        # All four conditions must be true for the face to be "in center"
        in_center = (
            zone_x1 < face_center_x < zone_x2 and
            zone_y1 < face_center_y < zone_y2
        )

        # --- Choose color and label based on attention status ---
        if in_center:
            color = (0, 220, 0)        # Green  → Attentive
            status = "Attentive"
            # ── Mark this frame as attentive ─────────────────────────────────
            # Set the flag to 1 so we record it in the sliding window below.
            # Also increment the all-time counter for the final summary.
            frame_attentive  = 1
            attentive_frames += 1
        else:
            color = (0, 0, 220)        # Red    → Distracted
            status = "Distracted"

        # Draw a colored rectangle around the face
        # Arguments: image, top-left corner, bottom-right corner, color (BGR), thickness
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Draw a small filled dot at the face center so we can see what's being tracked
        cv2.circle(frame, (face_center_x, face_center_y), 5, color, -1)

        # Show "Attentive" or "Distracted" above the face box
        cv2.putText(frame, status, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 8: Calculate Attention Score and Display on Screen
    # ─────────────────────────────────────────────────────────────────────────
    face_count = len(faces)
    cv2.putText(frame, f"Faces detected: {face_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

    # ── Push this frame's result into the sliding window ─────────────────────
    # frame_attentive is 1 if the face was in center, 0 otherwise.
    # Appending to a deque with maxlen=WINDOW_SIZE automatically drops the
    # oldest entry when the window is full — no manual cleanup needed.
    attention_window.append(frame_attentive)

    # ── Attention Score calculation (sliding window average) ──────────────────
    # Formula:  score = (sum of 1s in window / number of entries) × 100
    #
    # Example with WINDOW_SIZE=60:
    #   Window = [1,1,0,1,0,1,1,1,0,0, … 60 values]
    #   If 42 of those are 1s → score = (42/60) × 100 = 70%
    #
    # Because the window only holds the last 60 frames, the score reflects
    # recent behaviour — a glance away drops it slowly over ~2 seconds,
    # not instantly. The score can NEVER jump by more than (100/WINDOW_SIZE)%
    # in a single frame (≈1.7% per frame at 60 frames).
    if len(attention_window) > 0:
        attention_score = (sum(attention_window) / len(attention_window)) * 100
    else:
        attention_score = 0.0

    # Format the score as a whole number (e.g. "Live Score: 87%")
    # We label it "Live" to make clear this is the recent rolling window,
    # NOT the all-session average (they will differ — that's intentional).
    score_text = f"Live Score (last {WINDOW_SIZE}fr): {int(attention_score)}%"

    # Pick a color for the score text:
    #   Green  if score >= 60  (doing well)
    #   Orange if score >= 30  (borderline)
    #   Red    if score <  30  (mostly distracted)
    if attention_score >= 60:
        score_color = (0, 220, 0)     # green
    elif attention_score >= 30:
        score_color = (0, 165, 255)   # orange
    else:
        score_color = (0, 0, 220)     # red

    # Draw the score on the top-left of the frame, just below the face count
    cv2.putText(frame, score_text, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, score_color, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 9: Show the Frame in a Window
    # ─────────────────────────────────────────────────────────────────────────
    cv2.imshow("Attention Detection - Press Q to Quit", frame)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 10: Check if the User Pressed 'Q' to Quit
    # ─────────────────────────────────────────────────────────────────────────
    # waitKey(1) waits 1 millisecond for a key press.
    # ord('q') gets the ASCII code for the letter 'q'.
    # & 0xFF is a bitmask needed on some systems for correct key detection.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n👋 'Q' pressed. Closing...")

        # ── Compute the all-time final score independently ────────────────────
        # This uses the all-time counters (not the sliding window) so the
        # printed percentage ALWAYS matches the printed fraction exactly.
        #
        #   400 attentive / 593 total  →  (400/593) × 100  =  67%
        #
        # Without this fix, the code reused `attention_score` (the window
        # value, e.g. 96%) but printed all-time counters next to it, making
        # the number and the fraction contradict each other.
        if total_frames > 0:
            final_score = (attentive_frames / total_frames) * 100
        else:
            final_score = 0.0

        print(f"📊 Final Attention Score : {int(final_score)}%")
        print(f"   Attentive frames      : {attentive_frames}")
        print(f"   Total frames          : {total_frames}")
        print(f"   Check: {attentive_frames}/{total_frames} = "
              f"{attentive_frames/total_frames*100:.1f}%" if total_frames > 0
              else "   Check: 0/0 = N/A")
        break

# ─────────────────────────────────────────────────────────────────────────────
# STEP 11: Clean Up
# ─────────────────────────────────────────────────────────────────────────────
# Always release the webcam and close all OpenCV windows when done.
cap.release()
cv2.destroyAllWindows()
print("✅ Done! Webcam released.")

# ─────────────────────────────────────────────────────────────────────────────
# SAVE RESULTS TO CSV
# ─────────────────────────────────────────────────────────────────────────────
# We write the results AFTER releasing the webcam so this step always runs,
# even if the user pressed Q after just a few frames.

# Calculate the final all-time score one more time here (outside the loop)
# so we always have a valid number even if total_frames is 0.
if total_frames > 0:
    final_score = round((attentive_frames / total_frames) * 100, 1)
else:
    final_score = 0.0

# Get the current date and time as a human-readable string
# Example output: "2026-03-29 19:17:45"
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Path to the CSV file — saved in the same folder as this script.
# Change this to an absolute path if you want it saved elsewhere.
CSV_FILE = "data.csv"

# Check if the file already exists BEFORE opening it.
# If it does NOT exist, we need to write a header row first.
# If it DOES exist, we just append a new row to keep old records.
file_exists = os.path.isfile(CSV_FILE)

# Open the file in append mode ('a') so we never overwrite old data.
# newline='' is required on Windows to prevent extra blank lines between rows.
with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)

    # Write header only the first time the file is created
    if not file_exists:
        # These column names will appear as the first row in the CSV
        writer.writerow(["Name", "Attention Score (%)", "Timestamp"])

    # Write the actual data row for this session
    writer.writerow([student_name, final_score, timestamp])

print(f"💾 Results saved to '{CSV_FILE}'")
print(f"   Name     : {student_name}")
print(f"   Score    : {final_score}%")
print(f"   Time     : {timestamp}")
