import os

# 1. SETUP: Path to your images
# We use os.getcwd() so you can just run this inside the folder
data_dir = os.getcwd() 
output_file = 'images.list'

# 2. Get all JPEG files
files = [f for f in os.listdir(data_dir) if f.lower().endswith('.jpeg')]
files.sort() # Sorting ensures the order is consistent

# 3. Extract unique "Class Names" from filenames
# We take the part before the first underscore ('_')
unique_classes = sorted(list(set([f.split('_')[0] for f in files])))

# 4. Map Class Names to IDs (0, 1, 2...)
# e.g. {'n01440764': 0, 'n01484850': 1}
class_map = {name: i for i, name in enumerate(unique_classes)}

print(f"Found {len(unique_classes)} unique classes.")

# 5. Write the list file
with open(output_file, 'w') as f_out:
    for filename in files:
        # Extract class part again to look up the ID
        class_name = filename.split('_')[0]
        class_id = class_map[class_name]
        
        # Get absolute path
        abs_path = os.path.join(data_dir, filename)
        
        # Write format: class_id /path/to/image
        f_out.write(f"{class_id} {abs_path}\n")

print(f"Done! Created {output_file}")
# Optional: Print the mapping so you know which ID is which class
print("\nClass Mapping Created:")
for k, v in class_map.items():
    print(f"ID {v}: {k}")
