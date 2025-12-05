import os
import requests

def download_image(url, save_path):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print(f"Downloaded: {save_path}")
        else:
            print(f"Failed to download {url} (Status: {response.status_code})")
    except Exception as e:
        print(f"Error downloading {url}: {e}")

def main():
    base_dir = "data/stress_test"
    os.makedirs(base_dir, exist_ok=True)
    
    # Curated list of "Stress Test" images
    # These are chosen to challenge depth estimators
    images = {
        # A clear round mirror on a wall - definitive test case
        "mirror_reflection.jpg": "https://images.unsplash.com/photo-1618331835717-801e976710b2?w=800&q=80",
        "night_street.jpg": "https://images.unsplash.com/photo-1517260739337-6799d239ce83?w=800&q=80",
        "foggy_forest.jpg": "https://images.unsplash.com/photo-1485236715568-ddc5ee6ca227?w=800&q=80",
        # Reliable URLs for tricky cases
        "transparent_glass.jpg": "https://images.unsplash.com/photo-1548767797-d8c844163c4c?w=800&q=80",
        "sketch_art.jpg": "https://images.unsplash.com/photo-1599420186946-7b6fb4e297f0?w=800&q=80",
        "underwater.jpg": "https://images.unsplash.com/photo-1682687220742-aba13b6e50ba?w=800&q=80",
        "optical_illusion.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/800px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg"
    }
    
    for name, url in images.items():
        save_path = os.path.join(base_dir, name)
        if not os.path.exists(save_path):
            download_image(url, save_path)
        else:
            print(f"Skipping {name}, already exists.")

if __name__ == "__main__":
    main()
