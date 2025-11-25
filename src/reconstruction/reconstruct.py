import cv2
import numpy as np

class DepthReconstructor:
    def __init__(self, method="SGBM"):
        self.method = method

    def reconstruct(self, stereogram, tile_width=100, max_disp_search=64):
        """
        Reconstruct depth from a single-image stereogram.
        
        Args:
            stereogram: Input stereogram image (H, W, 3) or (H, W).
            tile_width: The base period of the pattern.
            max_disp_search: Range of disparities to search around tile_width.
        
        Returns:
            reconstructed_disparity: Disparity map.
        """
        if len(stereogram.shape) == 3:
            gray = cv2.cvtColor(stereogram, cv2.COLOR_RGB2GRAY)
        else:
            gray = stereogram

        # We match the image against itself.
        # The pattern repeats every 's' pixels, where s = tile_width - disparity.
        # So we are looking for matches where pixel x matches pixel x - s.
        # This is equivalent to stereo matching with 'left' = gray, 'right' = gray.
        # The disparity found 'D' will be 's'.
        # So D = tile_width - disparity_original.
        # Therefore, disparity_original = tile_width - D.
        
        # We expect D to be in range [tile_width - max_disp, tile_width].
        # Let's set minDisparity to tile_width - max_disp_search.
        
        # Ensure divisible by 16 for SGBM
        min_disp = tile_width - max_disp_search
        if min_disp < 0: min_disp = 0
        
        # numDisparities must be divisible by 16
        num_disp = max_disp_search + 16 # Add some buffer
        num_disp = (num_disp // 16) * 16
        
        if self.method == "BM":
            matcher = cv2.StereoBM_create(numDisparities=num_disp, blockSize=15)
            matcher.setMinDisparity(min_disp)
        elif self.method == "SGBM":
            matcher = cv2.StereoSGBM_create(
                minDisparity=min_disp,
                numDisparities=num_disp,
                blockSize=3,
                P1=8*3*3,
                P2=32*3*3,
                disp12MaxDiff=1,
                uniquenessRatio=10,
                speckleWindowSize=100,
                speckleRange=32
            )
        
        # Compute disparity
        # Note: StereoBM/SGBM computes x_left - x_right.
        # Here left=img, right=img.
        # We want to find D such that img(x) ~ img(x - D).
        # This matches standard stereo definition.
        
        raw_disp = matcher.compute(gray, gray).astype(np.float32) / 16.0
        
        # Convert back to original disparity definition
        # D = tile_width - original_disp
        # original_disp = tile_width - D
        
        rec_disp = tile_width - raw_disp
        
        # Mask out invalid disparities (where raw_disp is -1 or similar)
        # SGBM returns (minDisp - 1)*16 for invalid.
        invalid_mask = (raw_disp < min_disp)
        rec_disp[invalid_mask] = 0
        
        return rec_disp
