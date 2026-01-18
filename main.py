import cv2
import time
import os
import csv
from collections import deque
from ultralytics import YOLO



VIDEOS = [
    {"path": "highway.mp4", "roi_mode": "C"},
    {"path": "lane1_inc.mp4", "roi_mode": "C"},
    {"path": "lane2.mp4", "roi_mode": "C"}
]


CUSTOM_ROIS = [
    (0.15, 0.15, 0.65, 0.70),
    (0.45, 0.25, 0.95, 0.70),
    (0.30, 0.10, 0.90, 0.70)
]

YOLO_CLASSES_FOR_VEHICLES = [1, 2, 3, 5, 6, 7]

WINDOW_SECONDS = 5.0
MAX_FLOW = 1.0
MIN_PRICE = 20.0
MAX_PRICE = 200.0
EMA_ALPHA = 0.35
PRICE_CHANGE_COOLDOWN = 8.0

CSV_FILE = "toll_incoming_flow.csv"
FRAME_SKIP = 1



if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "lane_index",
            "incoming_count",
            "flow_per_sec",
            "normalized_flow",
            "raw_price",
            "smoothed_price"
        ])



model = YOLO("yolo11s.pt")



lane_state = []
for _ in VIDEOS:
    lane_state.append({
        "seen_ids": deque(),
        "first_seen": {},
        "smoothed_price": MIN_PRICE,
        "last_change_time": 0.0
    })



def get_roi_rect(mode, w, h, lane_index):
    if mode == "A":
        return (0, 0, w - 1, h - 1)

    if mode == "B":
        return (0, 0, w - 1, int(h * 0.45))

    if mode == "C":
        x1, y1, x2, y2 = CUSTOM_ROIS[lane_index]
        return (
            int(x1 * w),
            int(y1 * h),
            int(x2 * w),
            int(y2 * h)
        )

    return (0, 0, w - 1, h - 1)



def flow_to_price(flow_per_sec):
    normalized = min(max(flow_per_sec / MAX_FLOW, 0.0), 1.0)
    raw_price = MIN_PRICE + normalized * (MAX_PRICE - MIN_PRICE)
    return normalized, raw_price


def process_lane(lane_index):
    video_path = VIDEOS[lane_index]["path"]
    roi_mode = VIDEOS[lane_index]["roi_mode"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Lane {lane_index+1}] Cannot open video")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rx1, ry1, rx2, ry2 = get_roi_rect(roi_mode, w, h, lane_index)

    start_time = time.time()
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            continue

        roi = frame[ry1:ry2, rx1:rx2]

        results = model.track(
            roi,
            persist=True,
            classes=YOLO_CLASSES_FOR_VEHICLES,
            verbose=False
        )

        state = lane_state[lane_index]
        current_time = time.time()

        if results and results[0].boxes.id is not None:
            ids = results[0].boxes.id.int().cpu().tolist()

            for tid in ids:
                if tid not in state["first_seen"]:
                    state["first_seen"][tid] = current_time
                    state["seen_ids"].append((tid, current_time))

      
        cutoff = current_time - WINDOW_SECONDS
        while state["seen_ids"] and state["seen_ids"][0][1] < cutoff:
            old_id, _ = state["seen_ids"].popleft()
            state["first_seen"].pop(old_id, None)

        incoming_count = len(state["seen_ids"])
        flow_per_sec = incoming_count / WINDOW_SECONDS

        normalized, raw_price = flow_to_price(flow_per_sec)

       
        new_price = (
            EMA_ALPHA * raw_price +
            (1 - EMA_ALPHA) * state["smoothed_price"]
        )

        if current_time - state["last_change_time"] >= PRICE_CHANGE_COOLDOWN:
            state["smoothed_price"] = new_price
            state["last_change_time"] = current_time

       
        with open(CSV_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                lane_index + 1,
                incoming_count,
                f"{flow_per_sec:.3f}",
                f"{normalized:.3f}",
                f"{raw_price:.2f}",
                f"{state['smoothed_price']:.2f}"
            ])

        
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
        cv2.putText(
            frame,
            f"Lane {lane_index+1} Flow(5s): {incoming_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2
        )
        cv2.putText(
            frame,
            f"Price: {state['smoothed_price']:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 0),
            2
        )

        cv2.imshow(f"Lane {lane_index+1}", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()



def main():
    lane = 0
    while True:
        process_lane(lane)
        lane = (lane + 1) % len(VIDEOS)

if __name__ == "__main__":
    main()
