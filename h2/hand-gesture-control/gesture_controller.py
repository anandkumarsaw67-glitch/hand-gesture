import pyautogui
import time
from utils import calculate_distance, Smoother

pyautogui.FAILSAFE = True

class GestureController:
    def __init__(self, screen_w, screen_h):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.smoother = Smoother(smoothing_factor=0.15, dead_zone=2.5)
        
        self.last_click_time = 0
        self.last_index_pos = None
        self.last_scroll_pos = None
        
        # Ensure virtual mouse starts at current real mouse exactly once
        current_pos = pyautogui.position()
        self.virtual_mouse_x = current_pos.x
        self.virtual_mouse_y = current_pos.y
        self.smoother.prev_val = (current_pos.x, current_pos.y)

    def handle_gestures(self, fingers, lm_list, frame_shape, app_mode="System"):
        """
        app_mode can be 'System', 'Draw', or 'Square'
        Returns a dictionary with state and relevant data:
        {"status": "...", "data": ...}
        """
        h, w, _ = frame_shape
        
        if len(lm_list) < 21:
            return {"status": "Unknown"}

        ix, iy = lm_list[8][1], lm_list[8][2]
        mx, my = lm_list[12][1], lm_list[12][2]
        tx, ty = lm_list[4][1], lm_list[4][2]
        
        dist_pinch_index = calculate_distance((ix, iy), (tx, ty))

        # --- SYSTEM MODE ---
        if app_mode == "System":
            # Thumbs Up -> Scroll Up (override)
            if fingers[0] == 1 and fingers.count(1) == 1:
                pyautogui.scroll(100)
                return {"status": "Scrolling UP (Thumb)"}

            # Two Fingers (Index + Middle) -> Scroll based on velocity
            if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
                if self.last_scroll_pos is None:
                    self.last_scroll_pos = iy
                    return {"status": "Scroll Ready"}
                
                dy = iy - self.last_scroll_pos
                self.last_scroll_pos = iy
                
                # If dy > 0, hand moved down -> scroll down (negative in pyautogui usually)
                # If dy < 0, hand moved up -> scroll up
                scroll_amount = int(-dy * 3)
                if abs(scroll_amount) > 10:
                    pyautogui.scroll(scroll_amount)
                return {"status": "Scrolling"}
            else:
                self.last_scroll_pos = None

            # Pinch (Thumb + Index) -> Click
            wrist_x, wrist_y = lm_list[0][1], lm_list[0][2]
            dist_to_wrist_index = calculate_distance((ix, iy), (wrist_x, wrist_y))
            
            if dist_pinch_index < 40 and dist_to_wrist_index > 60:
                if time.time() - self.last_click_time > 0.5:
                    pyautogui.click()
                    self.last_click_time = time.time()
                    return {"status": "Clicking"}
                return {"status": "Pinch Hold"}

            # Open Palm -> Cursor Movement
            if fingers.count(1) == 5:
                if self.last_index_pos is None:
                    # Synchronize the virtual cursor with the physical mouse so it doesn't jump
                    current_pos = pyautogui.position()
                    self.virtual_mouse_x = current_pos.x
                    self.virtual_mouse_y = current_pos.y
                    self.smoother.reset((self.virtual_mouse_x, self.virtual_mouse_y))
                    
                    self.last_index_pos = (ix, iy)
                    return {"status": "Cursor Ready"}
                    
                dx = ix - self.last_index_pos[0]
                dy = iy - self.last_index_pos[1]
                self.last_index_pos = (ix, iy)
                
                sensitivity = 3.5
                self.virtual_mouse_x += dx * sensitivity
                self.virtual_mouse_y += dy * sensitivity
                
                self.virtual_mouse_x = max(0, min(self.screen_w, self.virtual_mouse_x))
                self.virtual_mouse_y = max(0, min(self.screen_h, self.virtual_mouse_y))
                
                smooth_pos = self.smoother.update((self.virtual_mouse_x, self.virtual_mouse_y))
                pyautogui.moveTo(smooth_pos[0], smooth_pos[1])
                    
                return {"status": "Moving Cursor"}
            else:
                self.last_index_pos = None
                
            return {"status": "Idle"}

        # --- DRAW MODE ---
        elif app_mode == "Draw":
            # 3 Fingers (Index, Middle, Ring) -> Erase
            if fingers == [0, 1, 1, 1, 0] or fingers == [1, 1, 1, 1, 0]:
                return {"status": "Erase", "x": ix, "y": iy}
            
            # Pinch -> Draw (Thumb + Index)
            if dist_pinch_index < 40:
                # Use halfway between thumb and index as drawing tip
                draw_x = int((ix + tx) / 2)
                draw_y = int((iy + ty) / 2)
                return {"status": "Draw", "x": draw_x, "y": draw_y}
                
            # 1 Finger (Index only) -> Move pointer without drawing
            if fingers == [0, 1, 0, 0, 0] or fingers[1] == 1 and fingers.count(1) == 1:
                return {"status": "Pointer", "x": ix, "y": iy}
                
            return {"status": "Idle"}

        # --- SQUARE MODE ---
        elif app_mode == "Square":
            # Pinch -> Start/Drag
            if dist_pinch_index < 40:
                draw_x = int((ix + tx) / 2)
                draw_y = int((iy + ty) / 2)
                return {"status": "Square Drag", "x": draw_x, "y": draw_y}
            else:
                # Need coords for release pointer
                return {"status": "Square Release", "x": ix, "y": iy}

        return {"status": "Unknown"}

    