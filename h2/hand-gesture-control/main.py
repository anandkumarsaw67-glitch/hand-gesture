import cv2
import time
import pyautogui
import numpy as np
import math
from hand_tracker import HandTracker
from gesture_controller import GestureController

def main():
    cap = cv2.VideoCapture(1)  # Try 1, 2, or 0 depending on where your physical webcam is mapped
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    tracker = HandTracker(max_hands=2)
    screen_w, screen_h = pyautogui.size()
    controller = GestureController(screen_w, screen_h)

    pTime = 0
    current_app_mode = "System"  # 'System', 'Draw', 'Square'
    last_status = "Idle"
    
    canvas = None
    prev_draw_pos = {}
    
    # Mode vars
    square_start_pos = None
    dual_line_coords = None

    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = cv2.flip(img, 1)
        
        if canvas is None:
            canvas = np.zeros_like(img)
            
        img = tracker.find_hands(img, draw=True)
        
        num_hands = len(tracker.results.hand_landmarks) if tracker.results and tracker.results.hand_landmarks else 0
        
        actions = []
        for i in range(num_hands):
            lm_list = tracker.get_position(img, hand_no=i)
            if len(lm_list) != 0:
                fingers = tracker.fingers_up(lm_list)
                action = controller.handle_gestures(fingers, lm_list, img.shape, app_mode=current_app_mode)
                action["hand_index"] = i
                actions.append(action)

        if len(actions) > 0:
            last_status = actions[0].get("status", "Unknown")
            
        is_dual_pinching = False

        if current_app_mode == "Draw":
            # Check for Dual Pinch
            if len(actions) >= 2:
                a1, a2 = actions[0], actions[1]
                if a1.get("status") == "Draw" and a2.get("status") == "Draw":
                    is_dual_pinching = True
                    dual_line_coords = ((a1["x"], a1["y"]), (a2["x"], a2["y"]))
                    
                    # Preview the elastic line
                    cv2.line(img, dual_line_coords[0], dual_line_coords[1], (0, 0, 255), 4)

            # If we just stopped dual pinching, bake the line into the canvas
            if not is_dual_pinching and dual_line_coords is not None:
                cv2.line(canvas, dual_line_coords[0], dual_line_coords[1], (0, 0, 255), 10)
                dual_line_coords = None

            # Normal single hand processing (only if not dual pinching)
            if not is_dual_pinching:
                for action in actions:
                    i = action["hand_index"]
                    status = action.get("status", "Unknown")
                    
                    if status in ["Draw", "Erase"]:
                        draw_x, draw_y = action["x"], action["y"]
                        is_erasing = (status == "Erase")
                        
                        if i not in prev_draw_pos or prev_draw_pos[i] is None:
                            prev_draw_pos[i] = (draw_x, draw_y)
                            
                        color = (0, 0, 0) if is_erasing else (255, 255, 0) # Cyan/Yellowish
                        thickness = 80 if is_erasing else 10
                        
                        cv2.line(canvas, prev_draw_pos[i], (draw_x, draw_y), color, thickness)
                        if is_erasing:
                            cv2.circle(img, (draw_x, draw_y), 40, (200, 200, 200), cv2.FILLED)
                        else:
                            cv2.circle(img, (draw_x, draw_y), 5, (255, 255, 0), cv2.FILLED)
                        prev_draw_pos[i] = (draw_x, draw_y)
                    else:
                        prev_draw_pos[i] = None
                        if status == "Pointer":
                            cv2.circle(img, (action["x"], action["y"]), 8, (255, 0, 0), cv2.FILLED)

        elif current_app_mode == "Square":
            # Only use primary hand (actions[0]) for square
            if len(actions) > 0:
                action = actions[0]
                status = action.get("status", "Unknown")
                
                if status == "Square Drag":
                    x, y = action["x"], action["y"]
                    if square_start_pos is None:
                        square_start_pos = (x, y)
                    
                    side_len = max(abs(x - square_start_pos[0]), abs(y - square_start_pos[1]))
                    end_x = square_start_pos[0] + (side_len if x > square_start_pos[0] else -side_len)
                    end_y = square_start_pos[1] + (side_len if y > square_start_pos[1] else -side_len)
                    
                    cv2.rectangle(img, square_start_pos, (end_x, end_y), (0, 255, 0), 2)
                
                elif status == "Square Release":
                    if square_start_pos is not None:
                        x, y = action["x"], action["y"]
                        side_len = max(abs(x - square_start_pos[0]), abs(y - square_start_pos[1]))
                        if side_len > 10:
                            end_x = square_start_pos[0] + (side_len if x > square_start_pos[0] else -side_len)
                            end_y = square_start_pos[1] + (side_len if y > square_start_pos[1] else -side_len)
                            cv2.rectangle(canvas, square_start_pos, (end_x, end_y), (0, 255, 0), 5)
                        square_start_pos = None

        # Blend canvas
        imgGray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, imgInv = cv2.threshold(imgGray, 10, 255, cv2.THRESH_BINARY_INV)
        imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, imgInv)
        img = cv2.bitwise_or(img, canvas)

        # UI Overlay
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime

        cv2.putText(img, f'FPS: {int(fps)}', (20, 40), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        cv2.putText(img, f'Mode: {current_app_mode}', (20, 80), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
        cv2.putText(img, f'Action: {last_status}', (20, 120), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
        
        cv2.putText(img, "Keys: C=System, D=Draw, S=Square, Q=Quit", (20, 460), cv2.FONT_HERSHEY_PLAIN, 1.2, (200, 200, 200), 1)

        cv2.imshow("Hand Gesture Control System", img)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            current_app_mode = "System"
            square_start_pos = None
            dual_line_coords = None
            prev_draw_pos = {}
        elif key == ord('d'):
            current_app_mode = "Draw"
            square_start_pos = None
            dual_line_coords = None
            prev_draw_pos = {}
        elif key == ord('s'):
            current_app_mode = "Square"
            square_start_pos = None
            dual_line_coords = None
            prev_draw_pos = {}

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

