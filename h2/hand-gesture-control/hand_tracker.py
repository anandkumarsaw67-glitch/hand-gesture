import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandTracker:
    def __init__(self, mode=False, max_hands=1, detection_con=0.7, track_con=0.7):
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con

        import os
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options, 
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.detection_con,
            min_hand_presence_confidence=self.track_con,
            min_tracking_confidence=self.track_con
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.tip_ids = [4, 8, 12, 16, 20]
        self.results = None
        self.HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
        ]

    def find_hands(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        self.results = self.detector.detect(mp_image)

        if self.results and self.results.hand_landmarks:
            for hand_lms in self.results.hand_landmarks:
                if draw:
                    h, w, c = img.shape
                    # Draw connections
                    for connection in self.HAND_CONNECTIONS:
                        start_lm = hand_lms[connection[0]]
                        end_lm = hand_lms[connection[1]]
                        sx, sy = int(start_lm.x * w), int(start_lm.y * h)
                        ex, ey = int(end_lm.x * w), int(end_lm.y * h)
                        cv2.line(img, (sx, sy), (ex, ey), (0, 255, 0), 2)
                        
                    # Draw points
                    for lm in hand_lms:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
        return img

    def get_position(self, img, hand_no=0):
        lm_list = []
        if self.results and self.results.hand_landmarks:
            if len(self.results.hand_landmarks) > hand_no:
                # Add confidence filtering
                if hasattr(self.results, 'handedness') and self.results.handedness and len(self.results.handedness) > hand_no:
                    handedness = self.results.handedness[hand_no]
                    if handedness and len(handedness) > 0:
                        confidence = handedness[0].score
                        # If detection confidence is low -> ignore gesture
                        if confidence < 0.6:
                            return lm_list
                            
                my_hand = self.results.hand_landmarks[hand_no]
                h, w, c = img.shape
                for id, lm in enumerate(my_hand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append([id, cx, cy, lm.z])
        return lm_list

    def fingers_up(self, lm_list):
        fingers = []
        if len(lm_list) == 0:
            return fingers

        from utils import calculate_angle # Import here to avoid circular dependencies if any, or just import at top

        def dist(p1, p2):
            return math.hypot(p1[1]-p2[1], p1[2]-p2[2])

        # Thumb: Instead of distance, let's also use angle or distance. For thumb, checking distance to pinky MCP is somewhat reliable, but angle CMC(1), MCP(2), TIP(4) is better. Let's use distance for thumb and angle for others, it's more stable for thumb. Or we can use both.
        if dist(lm_list[4], lm_list[17]) > dist(lm_list[2], lm_list[17]):
            fingers.append(1)
        else:
            fingers.append(0)

        # 4 Fingers: use angles
        # Hand Joints: PIPs are [6, 10, 14, 18]
        # MCPs are [5, 9, 13, 17]
        # TIPs are [8, 12, 16, 20]
        # We calculate angle(MCP, PIP, TIP). If > 150, finger is extended.
        for id in range(1, 5):
            tip = self.tip_ids[id]
            pip = tip - 2
            mcp = tip - 3
            
            # Point format is [id, x, y, z]. We want to use x, y for angle
            p_mcp = (lm_list[mcp][1], lm_list[mcp][2])
            p_pip = (lm_list[pip][1], lm_list[pip][2])
            p_tip = (lm_list[tip][1], lm_list[tip][2])
            
            angle = calculate_angle(p_mcp, p_pip, p_tip)
            
            if angle > 150:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers

