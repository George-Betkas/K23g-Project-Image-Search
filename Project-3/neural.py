import argparse
from PIL import Image
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torchvision import transforms


#This is the official DINO repository
DINO_REPO = "facebookresearch/dino:7c446df5b9f45747937fb0d72314eb9f7b66930a"
DINO_DIM = 384


def prepare_image(image_path, preprocess):
    
    # Measures image reading time
    start = perf_counter()
    
    #Reads one image and prepare it as input for DINO
    with Image.open(image_path) as image:
        
        image.load()
        
        #Measures time for loading the image
        read_time = perf_counter() - start
        
        #Converts the image to RGB and transforms it with the preprocess selection
        rgb_image = image.convert("RGB")
        image_tensor = preprocess(rgb_image)
        
    return image_tensor, read_time


def extract_dino(image_paths, output_path, batch_size=32, device="auto"):
    #Saves one normalized DINO vector per image, in the order of image_paths.
    if len(image_paths) == 0:
        raise ValueError("No image paths were given.")

    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    #We prefer to run the model in the GPU if possible for faster results
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda" 
        else:
            device = "cpu"
    
    #If GPU is not available, then run on CPU instead
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but is unavailable.")
        

    #We use the same preprocessing for every image.
    #1. Resizes the image to 256x256
    #2. Transforms the image to tensor (Div every pixel with 255) [0,1] - One table for every channel
    #3. Normalize with ImageNet. For every pixel we use x' = (x-μ)/σ, x = pixel , μ = channel average, σ = channel divergence 
    preprocess = transforms.Compose([transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC,),
                                     transforms.ToTensor(), transforms.Normalize(mean=(0.485, 0.456, 0.406),std=(0.229, 0.224, 0.225),),])

    # Load the pretrained model once, before the loop.
    model = torch.hub.load(DINO_REPO,"dino_vits16",pretrained=True,trust_repo=True,)
    model = model.to(device)
    model.eval() 
    
    # Initiliazes the timers
    total_read_time = 0.0
    total_extraction_time = 0.0
    total_write_time = 0.0
    
    #We make sure the output path exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    

    try:
        #We use the .inference_mode() for optimization purposes, as it disables some utilities during training stage, like gradients
        with open(output_path, "wb") as file, torch.inference_mode():
            
            # We perform 3 warm-up calls before measuring GPU execution time
            if device == "cuda":

                dummy = torch.zeros((1, 3, 256, 256), device=device)

                for k in range(3):
                    model(dummy)

                torch.cuda.synchronize()
            
            for start in range(0, len(image_paths), batch_size):
                
                #We get the image paths for the current batch
                batch_paths = image_paths[start:start + batch_size]
                
                # Initialize read time for this batch
                batch_read_time = 0.0
                
                # We sync the GPU before and after timing
                if device == "cuda":
                    torch.cuda.synchronize()
                    
                #Starts measuring the current batch
                batch_start = perf_counter()

                #Temporary list for saving the images of the current batch
                images = []
                for image_path in batch_paths:
                    image_tensor, read_time = prepare_image(image_path, preprocess)
                    images.append(image_tensor)
                    
                    #Adds to the read time
                    batch_read_time += read_time

                #We stack all the batch tensors to a single batch
                # [batchSize, channels, height, width]
                batch = torch.stack(images).to(device)

                #Returns one CLS vector per image in the batch.
                vectors = model(batch).float()

                #We check the validity of the number of vectors for this dimension
                if vectors.shape != (len(batch_paths), DINO_DIM):
                    raise ValueError(f"Unexpected DINO output shape: {vectors.shape}")

                #Computes the euclidean norm for every vector
                norms = vectors.norm(dim=1, keepdim=True)

                #We check that we have no infinite or NaN norms
                if not torch.isfinite(norms).all() or (norms == 0).any():
                    raise ValueError(f"Invalid DINO vector in batch starting at {start}.")

                #We divide the vectors with the norms
                vectors = vectors / norms

                # Converts the vectors to little-endian float32
                data = vectors.cpu().numpy().astype("<f4", copy=False)

                # We sync the GPU before and after timing
                if device == "cuda":
                    torch.cuda.synchronize()

                #Calculates the total time of the current batch
                batch_time = perf_counter() - batch_start

                #Separates image reading from extraction
                total_read_time += batch_read_time
                total_extraction_time += batch_time - batch_read_time

                #We measure the time needed to write the vectors
                write_start = perf_counter()

                #Saves to binary file
                data.tofile(file)

                #Calculates the total write time
                total_write_time += perf_counter() - write_start

    except Exception:
        #Removes incomplete data from DINO if the extraction fails
        output_path.unlink(missing_ok=True)
        print("Could not extract all DINO data successfully!")
        raise

    print(f"Saved {len(image_paths)} DINO vectors to {output_path}")
    
    print(f"DINO reading time: {total_read_time:.6f} seconds")
    print(f"DINO extraction time: {total_extraction_time:.6f} seconds")
    print(f"DINO writing time: {total_write_time:.6f} seconds")



def choose_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def load_features(image_id):
    w, h, start, m = catalog[image_id]
    a = torch.tensor(rows[start:start + m], dtype=torch.float32)
    return dict(keypoints=a[None, :, :2], scales=a[None, :, 2],
                oris=a[None, :, 3], descriptors=a[None, :, 4:],
                image_size=torch.tensor([[w, h]], dtype=torch.float32))


def match_pair(qid, tid, matcher, device):
    Q, I = load_features(qid), load_features(tid)
    if Q["keypoints"].shape[1] == 0 or I["keypoints"].shape[1] == 0:
        return [], 0.0
    Q = {k: v.to(device) for k, v in Q.items()}
    I = {k: v.to(device) for k, v in I.items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = perf_counter()
    with torch.inference_mode():
        ij = matcher({"image0": Q, "image1": I})["matches"][0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = 1000 * (perf_counter() - t0)
    return ij.cpu().tolist(), ms


def match_file(pairs_path, out_path, device):
    matcher = LightGlue(features="sift").eval().to(device)
    with open(pairs_path, encoding="utf-8") as pairs_file, \
         open(out_path, "w", encoding="utf-8") as out:
        for line in pairs_file:
            qid, tid, _ = line.rstrip("\r\n").split("\t")
            ij, ms = match_pair(qid, tid, matcher, device)
            print(qid, tid, len(ij), ms, *(v for p in ij for v in p),
                  sep="\t", file=out)

  
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Select which neural model to use
    commands = parser.add_subparsers(dest="command", required=True)

    dino = commands.add_parser("dino")
    lg = commands.add_parser("lightglue")

    # Common arguments for both models
    for cmd in (dino, lg):
        cmd.add_argument("--cache", type=Path, required=True)
        cmd.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    # DINO arguments
    dino.add_argument("--batch-size", type=int, default=32)

    # LightGlue arguments
    lg.add_argument("--pairs", required=True)
    lg.add_argument("--out", required=True)

    args = parser.parse_args()

    cache = args.cache

    #The catalog is a dictionary for LightGlue
    catalog = {}
    #An image path list for DINO
    image_paths = []

    # Read the image information from images.tsv
    with (cache / "images.tsv").open(encoding="utf-8") as tsv:

        for line in tsv:
            
            #We get all the data from each line
            image_id, path, w, h, start, m = line.rstrip("\r\n").split("\t")

            if not image_id or image_id in catalog:
                raise ValueError(f"Invalid or duplicate ID: {image_id}")

            # Store the image information for LightGlue
            catalog[image_id] = tuple(map(int, (w, h, start, m)))

            # Keep the image paths in the same order for DINO
            image_paths.append(cache / path)

    # Extracts the DINO vectors
    if args.command == "dino":

        extract_dino(image_paths, cache / "dino.f32", args.batch_size, args.device)

    # Perform matching using LightGlue
    else:
        from lightglue import LightGlue

        rows = np.memmap(cache / "local.f32", "<f4", mode="r").reshape(-1, 132)

        match_file(args.pairs, args.out, choose_device(args.device))