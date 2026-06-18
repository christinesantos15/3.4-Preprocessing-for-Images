import os
import cv2 as cv
import matplotlib.pyplot as plt

# =====================================================================
# IMAGE SET 1: Resizing (Bicycle, Car, Motorcycle, Truck)
# =====================================================================
print("Starting Image Set 1...")
base_folder_1 = "Image Set/Image Set/Image Set 1"
categories_1 = ["bicycle", "car", "motorcycle", "truck"]

for category in categories_1:
    folder = os.path.join(base_folder_1, category)
    if not os.path.isdir(folder):
        continue
        
    images = os.listdir(folder)
    if not images:
        continue
        
    sample_img = os.path.join(folder, images[0])
    img = cv.imread(sample_img)
    if img is None:
        continue

    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    img_224 = cv.resize(img_rgb, (224, 224))
    img_128 = cv.resize(img_rgb, (128, 128))

    plt.figure(figsize=(15,5))

    plt.subplot(1,3,1)
    plt.imshow(img_rgb)
    plt.title(f"{category.upper()} - Original")
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.imshow(img_224)
    plt.title("224x224")
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.imshow(img_128)
    plt.title("128x128")
    plt.axis("off")

    plt.savefig(f"{category}_comparison.png", bbox_inches="tight")
    plt.close()

print("Image Set 1 complete! Resized grid plots created.\n")


# =====================================================================
# IMAGE SET 2: Gaussian Blurring (Ambulance, Van, Fire Truck, Bus)
# =====================================================================
print("Starting Image Set 2...")
base_folder_2 = "Image Set/Image Set/Image Set 2"
categories_2 = ["ambulance", "van", "fire_truck", "bus"]

output_blur5 = "output/Set2_Blur5"
output_blur15 = "output/Set2_Blur15"
output_blur25 = "output/Set2_Blur25"

for output_folder in [output_blur5, output_blur15, output_blur25]:
    os.makedirs(output_folder, exist_ok=True)

for category in categories_2:
    category_folder = os.path.join(base_folder_2, category)
    if not os.path.isdir(category_folder):
        print(f"Warning: Folder for {category} not found. Skipping.")
        continue

    os.makedirs(os.path.join(output_blur5, category), exist_ok=True)
    os.makedirs(os.path.join(output_blur15, category), exist_ok=True)
    os.makedirs(os.path.join(output_blur25, category), exist_ok=True)

    images = os.listdir(category_folder)
    if not images:
        print(f"Warning: No images found in {category}. Skipping.")
        continue

    for img_name in images:
        img_path = os.path.join(category_folder, img_name)
        img = cv.imread(img_path)
        if img is None:
            continue

        blur5 = cv.GaussianBlur(img, (5, 5), 0)
        blur15 = cv.GaussianBlur(img, (15, 15), 0)
        blur25 = cv.GaussianBlur(img, (25, 25), 0)

        cv.imwrite(os.path.join(output_blur5, category, img_name), blur5)
        cv.imwrite(os.path.join(output_blur15, category, img_name), blur15)
        cv.imwrite(os.path.join(output_blur25, category, img_name), blur25)

    sample_img_name = images[0]
    sample_path = os.path.join(category_folder, sample_img_name)
    sample_img = cv.imread(sample_path)

    if sample_img is not None:
        img_rgb = cv.cvtColor(sample_img, cv.COLOR_BGR2RGB)
        blur5_rgb = cv.cvtColor(cv.GaussianBlur(sample_img, (5, 5), 0), cv.COLOR_BGR2RGB)
        blur15_rgb = cv.cvtColor(cv.GaussianBlur(sample_img, (15, 15), 0), cv.COLOR_BGR2RGB)
        blur25_rgb = cv.cvtColor(cv.GaussianBlur(sample_img, (25, 25), 0), cv.COLOR_BGR2RGB)

        plt.figure(figsize=(20, 5))

        plt.subplot(1, 4, 1)
        plt.imshow(img_rgb)
        plt.title(f"{category.upper()} - Original")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.imshow(blur5_rgb)
        plt.title("Gaussian Blur 5x5")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(blur15_rgb)
        plt.title("Gaussian Blur 15x15")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(blur25_rgb)
        plt.title("Gaussian Blur 25x25")
        plt.axis("off")

        plt.savefig(f"{category}_blur_comparison.png", bbox_inches="tight")
        plt.close()

print("Image Set 2 complete! Preprocessed images saved and comparison plots created.\n")


# =====================================================================
# IMAGE SET 3: Rotate + Thresholding (Airplane, Helicopter, Boat, Kayak)
# =====================================================================
print("Starting Image Set 3...")
base_folder_3 = "Image Set/Image Set/Image Set 3"
categories_3 = ["Airplane", "Helicopter", "Boat", "Kayak"]

output_rotated = "output/Set3_Rotated"
output_thresh50 = "output/Set3_Thresh50"
output_thresh150 = "output/Set3_Thresh150"

for output_folder in [output_rotated, output_thresh50, output_thresh150]:
    os.makedirs(output_folder, exist_ok=True)

for category in categories_3:
    category_folder = os.path.join(base_folder_3, category)
    if not os.path.isdir(category_folder):
        print(f"Warning: Folder for {category} not found. Skipping.")
        continue

    os.makedirs(os.path.join(output_rotated, category), exist_ok=True)
    os.makedirs(os.path.join(output_thresh50, category), exist_ok=True)
    os.makedirs(os.path.join(output_thresh150, category), exist_ok=True)

    images = os.listdir(category_folder)
    if not images:
        print(f"Warning: No images found in {category}. Skipping.")
        continue

    for img_name in images:
        img_path = os.path.join(category_folder, img_name)
        img = cv.imread(img_path)
        if img is None:
            continue

        rotated = cv.rotate(img, cv.ROTATE_90_CLOCKWISE)
        gray_rotated = cv.cvtColor(rotated, cv.COLOR_BGR2GRAY)
        _, thresh50 = cv.threshold(gray_rotated, 50, 255, cv.THRESH_BINARY)
        _, thresh150 = cv.threshold(gray_rotated, 150, 255, cv.THRESH_BINARY)

        cv.imwrite(os.path.join(output_rotated, category, img_name), rotated)
        cv.imwrite(os.path.join(output_thresh50, category, img_name), thresh50)
        cv.imwrite(os.path.join(output_thresh150, category, img_name), thresh150)

    sample_img_name = images[0]
    sample_path = os.path.join(category_folder, sample_img_name)
    sample_img = cv.imread(sample_path)

    if sample_img is not None:
        img_rgb = cv.cvtColor(sample_img, cv.COLOR_BGR2RGB)
        rotated_sample = cv.rotate(sample_img, cv.ROTATE_90_CLOCKWISE)
        rotated_rgb = cv.cvtColor(rotated_sample, cv.COLOR_BGR2RGB)
        gray_rotated_sample = cv.cvtColor(rotated_sample, cv.COLOR_BGR2GRAY)
        
        _, t50_sample = cv.threshold(gray_rotated_sample, 50, 255, cv.THRESH_BINARY)
        _, t150_sample = cv.threshold(gray_rotated_sample, 150, 255, cv.THRESH_BINARY)

        plt.figure(figsize=(20, 5))

        plt.subplot(1, 4, 1)
        plt.imshow(img_rgb)
        plt.title(f"{category.upper()} - Original")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.imshow(rotated_rgb)
        plt.title("Rotated 90° CW")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(t50_sample, cmap="gray")
        plt.title("Rotated + Thresh 50")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(t150_sample, cmap="gray")
        plt.title("Rotated + Thresh 150")
        plt.axis("off")

        plt.savefig(f"{category}_processing_comparison.png", bbox_inches="tight")
        plt.close()

print("Image Set 3 complete! Outputs saved and report figures generated.\n")


# =====================================================================
# IMAGE SET 4: Resize + Histogram Equalization + Blur (Jet Ski, Scooter, Tractor, Unicycle)
# =====================================================================
print("Starting Image Set 4...")
base_folder_4 = "Image Set/Image Set/Image Set 4"
categories_4 = ["jet_ski", "scooter", "tractor", "unicycle"]

output_resized = "output/Set4_Resized"
output_equalized = "output/Set4_Equalized"
output_final_blur = "output/Set4_FinalBlur"

for output_folder in [output_resized, output_equalized, output_final_blur]:
    os.makedirs(output_folder, exist_ok=True)

for category in categories_4:
    category_folder = os.path.join(base_folder_4, category)
    if not os.path.isdir(category_folder):
        print(f"Warning: Folder for {category} not found. Skipping.")
        continue

    os.makedirs(os.path.join(output_resized, category), exist_ok=True)
    os.makedirs(os.path.join(output_equalized, category), exist_ok=True)
    os.makedirs(os.path.join(output_final_blur, category), exist_ok=True)

    images = os.listdir(category_folder)
    if not images:
        print(f"Warning: No images found in {category}. Skipping.")
        continue

    for img_name in images:
        if img_name.lower().endswith('.gif'):  # Clean filtering for unsupported types
            continue
        img_path = os.path.join(category_folder, img_name)
        img = cv.imread(img_path)
        if img is None:
            continue

        # Pipeline: Resize -> Grayscale + Equalize -> Blur
        resized = cv.resize(img, (224, 224))
        gray = cv.cvtColor(resized, cv.COLOR_BGR2GRAY)
        equalized = cv.equalizeHist(gray)
        final_blur = cv.GaussianBlur(equalized, (5, 5), 0)

        cv.imwrite(os.path.join(output_resized, category, img_name), resized)
        cv.imwrite(os.path.join(output_equalized, category, img_name), equalized)
        cv.imwrite(os.path.join(output_final_blur, category, img_name), final_blur)

    # Visualization sample logic (excluding dynamic assets like gifs)
    valid_samples = [f for f in images if not f.lower().endswith('.gif')]
    if valid_samples:
        sample_img_name = valid_samples[0]
        sample_path = os.path.join(category_folder, sample_img_name)
        sample_img = cv.imread(sample_path)

        if sample_img is not None:
            img_rgb = cv.cvtColor(sample_img, cv.COLOR_BGR2RGB)
            s_resized = cv.resize(sample_img, (224, 224))
            s_resized_rgb = cv.cvtColor(s_resized, cv.COLOR_BGR2RGB)
            
            s_gray = cv.cvtColor(s_resized, cv.COLOR_BGR2GRAY)
            s_equalized = cv.equalizeHist(s_gray)
            s_final_blur = cv.GaussianBlur(s_equalized, (5, 5), 0)

            plt.figure(figsize=(20, 5))

            plt.subplot(1, 4, 1)
            plt.imshow(img_rgb)
            plt.title(f"{category.upper()} - Original")
            plt.axis("off")

            plt.subplot(1, 4, 2)
            plt.imshow(s_resized_rgb)
            plt.title("Resized (224x224)")
            plt.axis("off")

            plt.subplot(1, 4, 3)
            plt.imshow(s_equalized, cmap="gray")
            plt.title("Histogram Equalized")
            plt.axis("off")

            plt.subplot(1, 4, 4)
            plt.imshow(s_final_blur, cmap="gray")
            plt.title("Final Blur (5x5)")
            plt.axis("off")

            plt.savefig(f"{category}_set4_comparison.png", bbox_inches="tight")
            plt.close()

print("Image Set 4 complete! Preprocessed images saved and final plots built.")
print("All execution blocks run completely!") 