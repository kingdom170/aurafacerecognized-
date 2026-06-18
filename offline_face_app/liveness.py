class LivenessDetector:
    def __init__(self):
        # We maintain a simple history per track ID to see if the bounding box moves
        # slightly, which implies it's a live 3D face and not a static printed photo.
        self.track_history = {}

    def is_live(self, track_id: int, bbox: list) -> bool:
        """
        Basic heuristic placeholder.
        Returns True if the face is considered "live".
        Future: Replace this with an ONNX anti-spoofing model inference.
        """
        if track_id not in self.track_history:
            self.track_history[track_id] = []
            
        history = self.track_history[track_id]
        history.append(bbox)
        
        # Keep last 15 frames
        if len(history) > 15:
            history.pop(0)
            
        if len(history) < 10:
            # Not enough data, assume pending (live for now)
            return True
            
        # Check variance in box position (x1, y1)
        x_coords = [b[0] for b in history]
        y_coords = [b[1] for b in history]
        
        var_x = max(x_coords) - min(x_coords)
        var_y = max(y_coords) - min(y_coords)
        
        # If the box is perfectly static for 10 frames, it might be a photo
        if var_x < 1.0 and var_y < 1.0:
            return False
            
        return True
