import os
import sys
import argparse
import glob
import time
import math

import cv2
import numpy as np
from ultralytics import YOLO

# Define and parse user input arguments

parser = argparse.ArgumentParser()
parser.add_argument('--model', help='Path to YOLO model file (example: "runs/detect/train/weights/best.pt")',
                    required=True)
parser.add_argument('--source', help='Image source, can be image file ("test.jpg"), \
                    image folder ("test_dir"), video file ("testvid.mp4"), or index of USB camera ("usb0")', 
                    required=True)
parser.add_argument('--thresh', help='Minimum confidence threshold for displaying detected objects (example: "0.4")',
                    default=0.5)
parser.add_argument('--resolution', help='Resolution in WxH to display inference results at (example: "640x480"), \
                    otherwise, match source resolution',
                    default=None)
parser.add_argument('--record', help='Record results from video or webcam and save it as "demo1.avi". Must specify --resolution argument to record.',
                    action='store_true')

args = parser.parse_args()


# Parse user inputs
model_path = args.model
img_source = args.source
min_thresh = float(args.thresh)
user_res = args.resolution
record = args.record

# ---------------------------------------------------------------------------
# Blackjack card values and basic strategy
# ---------------------------------------------------------------------------
# Class names: first letter = color (B = black, R = red), rest = rank.
# BA, B2 ... B10, BJ, BQ, BK, RA, R2 ... R10, RJ, RQ, RK
RANK_VALUES = {'A': 'A', '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7,
               '8': 8, '9': 9, '10': 10, 'J': 10, 'Q': 10, 'K': 10}

# Maps each class name to its blackjack value ('A' for aces, int for the rest)
CARD_VALUES = {}
for _color in ('B', 'R'):
    for _rank, _val in RANK_VALUES.items():
        CARD_VALUES[_color + _rank] = _val

# Layout assumption: the dealer's upcard is in the TOP part of the frame and
# the player's cards are in the BOTTOM part. Change this fraction if needed.
DEALER_ZONE_FRACTION = 0.5   # cards with center y < frame_height * 0.5 = dealer

# Many card decks print the rank on two corners, so one card can be detected twice.
# Detections with the same label whose centers are closer than
# DUP_DIST_FACTOR * (box size) are treated as the same physical card.
DUP_DIST_FACTOR = 5.0

# Action codes used in the tables below:
#   H = Hit, S = Stand, D = Double (else Hit), Ds = Double (else Stand), P = Split
ACTION_TEXT = {'H': 'HIT', 'S': 'STAND', 'D': 'DOUBLE (hit if not allowed)',
               'Ds': 'DOUBLE (stand if not allowed)', 'P': 'SPLIT'}

# Rules assumed: 4-8 decks, dealer stands on soft 17, double after split allowed,
# no surrender. Dealer upcard columns: 2,3,4,5,6,7,8,9,10,A
DEALER_COLS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

def row(*acts):
    return dict(zip(DEALER_COLS, acts))

HARD = {
    # total: actions vs dealer 2..A
    8:  row('H','H','H','H','H','H','H','H','H','H'),
    9:  row('H','D','D','D','D','H','H','H','H','H'),
    10: row('D','D','D','D','D','D','D','D','H','H'),
    11: row('D','D','D','D','D','D','D','D','D','H'),
    12: row('H','H','S','S','S','H','H','H','H','H'),
    13: row('S','S','S','S','S','H','H','H','H','H'),
    14: row('S','S','S','S','S','H','H','H','H','H'),
    15: row('S','S','S','S','S','H','H','H','H','H'),
    16: row('S','S','S','S','S','H','H','H','H','H'),
}

SOFT = {
    # soft total (ace counted as 11): actions
    13: row('H','H','H','D','D','H','H','H','H','H'),     # A,2
    14: row('H','H','H','D','D','H','H','H','H','H'),     # A,3
    15: row('H','H','D','D','D','H','H','H','H','H'),     # A,4
    16: row('H','H','D','D','D','H','H','H','H','H'),     # A,5
    17: row('H','D','D','D','D','H','H','H','H','H'),     # A,6
    18: row('S','Ds','Ds','Ds','Ds','S','S','H','H','H'), # A,7
    19: row('S','S','S','S','S','S','S','S','S','S'),     # A,8
    20: row('S','S','S','S','S','S','S','S','S','S'),     # A,9
}

PAIRS = {
    # pair value (by card value, 'A' = aces)
    'A': row('P','P','P','P','P','P','P','P','P','P'),
    10:  row('S','S','S','S','S','S','S','S','S','S'),
    9:   row('P','P','P','P','P','S','P','P','S','S'),
    8:   row('P','P','P','P','P','P','P','P','P','P'),
    7:   row('P','P','P','P','P','P','H','H','H','H'),
    6:   row('P','P','P','P','P','H','H','H','H','H'),
    # 5s are never split (played as hard 10)
    4:   row('H','H','H','P','P','H','H','H','H','H'),
    3:   row('P','P','P','P','P','P','H','H','H','H'),
    2:   row('P','P','P','P','P','P','H','H','H','H'),
}


def hand_total(values):
    """Return (total, is_soft). Aces count as 11 when that doesn't bust."""
    total = sum(1 if v == 'A' else v for v in values)
    has_ace = 'A' in values
    if has_ace and total + 10 <= 21:
        return total + 10, True
    return total, False


def basic_strategy(player_values, dealer_value):
    """Return (description of hand, action code) according to basic strategy."""
    total, soft = hand_total(player_values)
    can_double_or_split = len(player_values) == 2

    if total > 21:
        return f'Player total {total} (bust)', None
    if total == 21:
        return 'Player total 21', 'S'

    # Pairs (only on the first two cards)
    if can_double_or_split and player_values[0] == player_values[1] and player_values[0] in PAIRS:
        act = PAIRS[player_values[0]][dealer_value]
        desc = f'Pair of {player_values[0]}s'
    elif soft and total in SOFT:
        act = SOFT[total][dealer_value]
        desc = f'Soft {total}'
    else:
        if soft:  # soft 21 or other edge case already handled above; fall back to hard math
            total, _ = sum(1 if v == 'A' else v for v in player_values), False
        desc = f'Hard {total}'
        if total <= 7:
            act = 'H'
        elif total >= 17:
            act = 'S'
        else:
            act = HARD[total][dealer_value]

    # Doubling / splitting only allowed on the first two cards
    if not can_double_or_split:
        if act == 'D':
            act = 'H'
        elif act == 'Ds':
            act = 'S'
        elif act == 'P':
            act = 'H'
    return desc, act


def dedupe_cards(cards):
    """Remove duplicate detections of the same physical card (e.g. both corners)."""
    kept = []
    for c in cards:
        dup = False
        for k in kept:
            if k['label'] == c['label']:
                dist = math.hypot(k['cx'] - c['cx'], k['cy'] - c['cy'])
                if dist < DUP_DIST_FACTOR * max(k['size'], c['size']):
                    dup = True
                    break
        if not dup:
            kept.append(c)
    return kept


def get_advice(cards, frame_h):
    """Split detected cards into dealer/player and return two lines of text to display."""
    cards = dedupe_cards(cards)
    split_y = frame_h * DEALER_ZONE_FRACTION
    dealer_cards = [c for c in cards if c['cy'] < split_y]
    player_cards = [c for c in cards if c['cy'] >= split_y]

    if len(dealer_cards) != 1:
        return [f'Need exactly 1 dealer card in top of frame (found {len(dealer_cards)})', '']
    if len(player_cards) < 2:
        return [f'Need at least 2 player cards in bottom of frame (found {len(player_cards)})', '']

    dealer_value = CARD_VALUES[dealer_cards[0]['label']]
    dealer_value = 11 if dealer_value == 'A' else dealer_value
    player_values = [CARD_VALUES[c['label']] for c in player_cards]

    desc, act = basic_strategy(player_values, dealer_value)
    dealer_str = 'A' if dealer_value == 11 else str(dealer_value)
    line1 = f'{desc} vs dealer {dealer_str}'
    line2 = 'BUST' if act is None else f'Best play: {ACTION_TEXT[act]}'
    print(f'{line1} -> {line2}')
    return [line1, line2]


def draw_advice(frame, lines):
    """Draw advice text on a dark box at the bottom-left of the frame."""
    h = frame.shape[0]
    y = h - 15 - 30 * (len(lines) - 1)
    for line in lines:
        if line:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (5, y - th - 8), (15 + tw, y + 8), (0, 0, 0), cv2.FILLED)
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y += 30


# ---------------------------------------------------------------------------

# Check if model file exists and is valid
if (not os.path.exists(model_path)):
    print('ERROR: Model path is invalid or model was not found. Make sure the model filename was entered correctly.')
    sys.exit(0)

# Load the model into memory and get labemap
model = YOLO(model_path, task='detect')
labels = model.names

# Parse input to determine if image source is a file, folder, video, or USB camera
img_ext_list = ['.jpg','.JPG','.jpeg','.JPEG','.png','.PNG','.bmp','.BMP']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext in img_ext_list:
        source_type = 'image'
    elif ext in vid_ext_list:
        source_type = 'video'
    else:
        print(f'File extension {ext} is not supported.')
        sys.exit(0)
elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source[3:])
elif 'picamera' in img_source:
    source_type = 'picamera'
    picam_idx = int(img_source[8:])
else:
    print(f'Input {img_source} is invalid. Please try again.')
    sys.exit(0)

# Parse user-specified display resolution
resize = False
if user_res:
    resize = True
    resW, resH = int(user_res.split('x')[0]), int(user_res.split('x')[1])

# Check if recording is valid and set up recording
if record:
    if source_type not in ['video','usb']:
        print('Recording only works for video and camera sources. Please try again.')
        sys.exit(0)
    if not user_res:
        print('Please specify resolution to record video at.')
        sys.exit(0)
    
    # Set up recording
    record_name = 'demo1.avi'
    record_fps = 30
    recorder = cv2.VideoWriter(record_name, cv2.VideoWriter_fourcc(*'MJPG'), record_fps, (resW,resH))

# Load or initialize image source
if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = []
    filelist = glob.glob(img_source + '/*')
    for file in filelist:
        _, file_ext = os.path.splitext(file)
        if file_ext in img_ext_list:
            imgs_list.append(file)
elif source_type == 'video' or source_type == 'usb':

    if source_type == 'video': cap_arg = img_source
    elif source_type == 'usb': cap_arg = usb_idx
    cap = cv2.VideoCapture(cap_arg)

    # Set camera or video resolution if specified by user
    if user_res:
        ret = cap.set(3, resW)
        ret = cap.set(4, resH)

elif source_type == 'picamera':
    from picamera2 import Picamera2
    cap = Picamera2()
    cap.configure(cap.create_video_configuration(main={"format": 'XRGB8888', "size": (resW, resH)}))
    cap.start()

# Set bounding box colors (using the Tableu 10 color scheme)
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
              (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]

# Initialize control and status variables
avg_frame_rate = 0
frame_rate_buffer = []
fps_avg_len = 200
img_count = 0

# Blackjack advice display state (for video/camera sources)
advice_lines = []
advice_expire = 0
ADVICE_SECONDS = 5

# Begin inference loop
while True:

    t_start = time.perf_counter()

    # Load frame from image source
    if source_type == 'image' or source_type == 'folder': # If source is image or image folder, load the image using its filename
        if img_count >= len(imgs_list):
            print('All images have been processed. Exiting program.')
            sys.exit(0)
        img_filename = imgs_list[img_count]
        frame = cv2.imread(img_filename)
        img_count = img_count + 1
    
    elif source_type == 'video': # If source is a video, load next frame from video file
        ret, frame = cap.read()
        if not ret:
            print('Reached end of the video file. Exiting program.')
            break
    
    elif source_type == 'usb': # If source is a USB camera, grab frame from camera
        ret, frame = cap.read()
        if (frame is None) or (not ret):
            print('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    elif source_type == 'picamera': # If source is a Picamera, grab frames using picamera interface
        frame_bgra = cap.capture_array()
        frame = cv2.cvtColor(np.copy(frame_bgra), cv2.COLOR_BGRA2BGR)
        if (frame is None):
            print('Unable to read frames from the Picamera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    # Resize frame to desired display resolution
    if resize == True:
        frame = cv2.resize(frame,(resW,resH))

    # Run inference on frame
    results = model(frame, verbose=False)

    # Extract results
    detections = results[0].boxes

    # Initialize variable for basic object counting example
    object_count = 0

    # List of detected playing cards in this frame (used for blackjack advice)
    detected_cards = []

    # Go through each detection and get bbox coords, confidence, and class
    for i in range(len(detections)):

        # Get bounding box coordinates
        # Ultralytics returns results in Tensor format, which have to be converted to a regular Python array
        xyxy_tensor = detections[i].xyxy.cpu() # Detections in Tensor format in CPU memory
        xyxy = xyxy_tensor.numpy().squeeze() # Convert tensors to Numpy array
        xmin, ymin, xmax, ymax = xyxy.astype(int) # Extract individual coordinates and convert to int

        # Get bounding box class ID and name
        classidx = int(detections[i].cls.item())
        classname = labels[classidx]

        # Get bounding box confidence
        conf = detections[i].conf.item()

        # Draw box if confidence threshold is high enough
        if conf > min_thresh:

            color = bbox_colors[classidx % 10]
            cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), color, 2)

            label = f'{classname}: {int(conf*100)}%'
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1) # Get font size
            label_ymin = max(ymin, labelSize[1] + 10) # Make sure not to draw label too close to top of window
            cv2.rectangle(frame, (xmin, label_ymin-labelSize[1]-10), (xmin+labelSize[0], label_ymin+baseLine-10), color, cv2.FILLED) # Draw white box to put label text in
            cv2.putText(frame, label, (xmin, label_ymin-7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1) # Draw label text

            # Basic example: count the number of objects in the image
            object_count = object_count + 1

            # If this detection is a playing card, record it with its blackjack value
            card_key = classname.strip().upper()
            if card_key in CARD_VALUES:
                detected_cards.append({
                    'label': card_key,
                    'value': CARD_VALUES[card_key],
                    'cx': (xmin + xmax) / 2,
                    'cy': (ymin + ymax) / 2,
                    'size': max(xmax - xmin, ymax - ymin),
                })

    # Calculate and draw framerate (if using video, USB, or Picamera source)
    if source_type == 'video' or source_type == 'usb' or source_type == 'picamera':
        cv2.putText(frame, f'FPS: {avg_frame_rate:0.2f}', (10,20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2) # Draw framerate
    
    # Display detection results
    cv2.putText(frame, f'Number of objects: {object_count}', (10,40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2) # Draw total number of detected objects

    # Keep showing the most recent blackjack advice for a few seconds (video/camera sources)
    if advice_lines and time.time() < advice_expire:
        draw_advice(frame, advice_lines)

    cv2.imshow('YOLO detection results',frame) # Display image
    if record: recorder.write(frame)

    # If inferencing on individual images, wait for user keypress before moving to next image. Otherwise, wait 5ms before moving to next frame.
    if source_type == 'image' or source_type == 'folder':
        key = cv2.waitKey()
    elif source_type == 'video' or source_type == 'usb' or source_type == 'picamera':
        key = cv2.waitKey(5)

    # Press SPACE to get the optimal blackjack play (basic strategy) for the current cards
    if key == ord(' '):
        advice_lines = get_advice(detected_cards, frame.shape[0])
        advice_expire = time.time() + ADVICE_SECONDS
        if source_type == 'image' or source_type == 'folder':
            # Still image: draw the advice on the frame and wait for the next keypress
            while key == ord(' '):
                advice_lines = get_advice(detected_cards, frame.shape[0])
                shown = frame.copy()
                draw_advice(shown, advice_lines)
                cv2.imshow('YOLO detection results', shown)
                key = cv2.waitKey()
            advice_lines = []
    
    if key == ord('q') or key == ord('Q'): # Press 'q' to quit
        break
    elif key == ord('s') or key == ord('S'): # Press 's' to pause inference
        cv2.waitKey()
    elif key == ord('p') or key == ord('P'): # Press 'p' to save a picture of results on this frame
        cv2.imwrite('capture.png',frame)
    
    # Calculate FPS for this frame
    t_stop = time.perf_counter()
    frame_rate_calc = float(1/(t_stop - t_start))

    # Append FPS result to frame_rate_buffer (for finding average FPS over multiple frames)
    if len(frame_rate_buffer) >= fps_avg_len:
        temp = frame_rate_buffer.pop(0)
        frame_rate_buffer.append(frame_rate_calc)
    else:
        frame_rate_buffer.append(frame_rate_calc)

    # Calculate average FPS for past frames
    avg_frame_rate = np.mean(frame_rate_buffer)


# Clean up
print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
if source_type == 'video' or source_type == 'usb':
    cap.release()
elif source_type == 'picamera':
    cap.stop()
if record: recorder.release()
cv2.destroyAllWindows()
