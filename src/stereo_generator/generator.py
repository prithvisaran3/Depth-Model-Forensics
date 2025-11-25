import numpy as np
from PIL import Image
import cv2

class StereogramGenerator:
    def __init__(self, dpi=72):
        self.dpi = dpi

    def generate_stereogram(self, depth_map, pattern=None, tile_width=100, invert=False):
        """
        Generate a single-image random dot stereogram (SIRDS).
        
        Args:
            depth_map: 2D numpy array (normalized disparity map).
                       Values should be in pixels (shift amount).
                       Higher value = closer to viewer.
            pattern: Optional 3D numpy array (H, W, 3) or (H, W) for texture.
                     If None, random noise is used.
            tile_width: Width of the repeating pattern in pixels.
            invert: If True, inverts depth map (for cross-eyed viewing vs wall-eyed).
        
        Returns:
            stereogram: 3D numpy array (H, W, 3) uint8.
        """
        height, width = depth_map.shape
        
        # Initialize output image
        if pattern is None:
            # Random noise pattern
            # We only need one strip of pattern, but for simplicity let's generate full noise
            # and then constrain it. Actually, better to generate just the strip
            # and repeat it, but the constraint solving handles it all.
            # Let's start with random noise for the whole image.
            stereogram = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        else:
            # Tile the pattern to cover the image
            pat_h, pat_w, _ = pattern.shape
            # Resize pattern to match tile_width if needed? 
            # For now assume pattern provided is the texture source.
            # We'll just tile it blindly first.
            # (In a real implementation, we pick pixels from the pattern based on constraints)
            # But for a simple noise generator, we can just initialize 'stereogram' with noise.
            stereogram = np.tile(pattern, (height // pat_h + 1, width // pat_w + 1, 1))[:height, :width]

        # We process each scanline independently
        for y in range(height):
            # Constraint array: same[x] = x means x is unconstrained (or linked to itself)
            # same[x] = y means pixel x must have same color as pixel y
            # We want to link x and (x + separation)
            
            same = np.arange(width)
            
            # Calculate separation for each pixel
            # Separation s(x, y) = tile_width - disparity(x, y)
            # Disparity comes from depth_map.
            # depth_map values are already in pixels of shift if we used depth_to_disparity correctly.
            # Let's assume depth_map contains the shift amount (0 to max_disp).
            
            for x in range(width):
                disparity = depth_map[y, x]
                if invert:
                    disparity = -disparity
                
                separation = tile_width - disparity
                
                # We want pixel x (right eye) to look like pixel x - separation (left eye)
                # So left = x - separation/2, right = x + separation/2 ?
                # Standard SIRDS algorithm:
                # For a point at depth Z, projected to screen at x,
                # the left eye sees it at x - d/2, right eye at x + d/2.
                # The separation on screen is s.
                # We need color(x - s/2) == color(x + s/2).
                # Simplified: color(x) == color(x - s).
                
                left = x - int(separation)
                right = x
                
                if left >= 0:
                    # Union-Find style linking
                    # We want same[left] and same[right] to be the same.
                    # Find root of left
                    root_left = left
                    while same[root_left] != root_left:
                        root_left = same[root_left]
                    
                    # Find root of right
                    root_right = right
                    while same[root_right] != root_right:
                        root_right = same[root_right]
                    
                    # Union: always link to the smaller index (left) to propagate pattern from left to right
                    if root_left != root_right:
                        if root_left < root_right:
                            same[root_right] = root_left
                        else:
                            same[root_left] = root_right
            
            # Resolve constraints
            for x in range(width):
                # Find root
                root = x
                while same[root] != root:
                    root = same[root]
                
                # Assign color from root
                stereogram[y, x] = stereogram[y, root]
        
        if self.dpi > 0:
            # Add guide dots
            # Two dots separated by tile_width, centered
            center_x = width // 2
            dot_y = 20
            radius = 5
            color = (0, 0, 0) # Black dots
            
            # Left dot
            cv2.circle(stereogram, (center_x - tile_width // 2, dot_y), radius, color, -1)
            # Right dot
            cv2.circle(stereogram, (center_x + tile_width // 2, dot_y), radius, color, -1)
                
        return stereogram

    def generate_pair(self, depth_map, max_disp=30):
        """
        Generate a stereo pair (left and right images) for cross-eyed viewing.
        """
        # Simple shift
        height, width = depth_map.shape
        left_img = np.zeros((height, width, 3), dtype=np.uint8)
        right_img = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Texture
        texture = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        
        # This is a naive implementation. Correct way is to project texture onto geometry.
        # But for "depth map to stereo pair", we can just warp the texture.
        
        # Left image: shift pixels right by disparity/2
        # Right image: shift pixels left by disparity/2
        
        # Vectorized warping
        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
        
        # Disparity map is positive for closer objects
        shift = depth_map / 2.0
        
        # Left view: we see texture at (x + shift, y)
        map_x_l = (grid_x + shift).astype(np.float32)
        map_y_l = grid_y.astype(np.float32)
        
        # Right view: we see texture at (x - shift, y)
        map_x_r = (grid_x - shift).astype(np.float32)
        map_y_r = grid_y.astype(np.float32)
        
        import cv2
        left_img = cv2.remap(texture, map_x_l, map_y_l, cv2.INTER_LINEAR)
        right_img = cv2.remap(texture, map_x_r, map_y_r, cv2.INTER_LINEAR)
        
        return left_img, right_img
