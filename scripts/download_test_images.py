import kagglehub

# Download latest version
path = kagglehub.dataset_download("jessicali9530/celeba-dataset", output_dir="test_images")

print("Path to dataset files:", path)