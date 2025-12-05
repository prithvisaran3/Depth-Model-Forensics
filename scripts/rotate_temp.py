import cv2
import os

def main():
    # Path to the generated image (copied from previous step output)
    src_path = "/Users/prithvisaran/.gemini/antigravity/brain/7b4e935c-3e15-459f-986f-ce586707d3af/street_scene_v2_1764910863318.png"
    dst_path = "data/blog_v2/street_rotated.png"
    
    img = cv2.imread(src_path)
    if img is None:
        print(f"Failed to read {src_path}")
        return
        
    rotated = cv2.rotate(img, cv2.ROTATE_180)
    cv2.imwrite(dst_path, rotated)
    print(f"Saved rotated image to {dst_path}")

if __name__ == "__main__":
    main()
