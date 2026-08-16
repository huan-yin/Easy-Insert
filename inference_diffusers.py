import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
from utils import process_source, process_reference, paste_back
# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
model_id = "black-forest-labs/FLUX.2-klein-base-4B"
lora_id = "LiXiY/Easy-Insert"

prompt = "Replace the white mask of image1 with the content in image2. Preserving the background, lighting, and surrounding elements, maintain a seamless and natural result."
image_size = 1024
seed = 1
num_inference_steps = 15
guidance_scale = 4.0

background_image_path = "examples/background_image/1.png"
insert_mask_path = "examples/insert_mask/1.png"
ref_image_path = "examples/ref_image/1.png"
ref_mask_path = "examples/ref_mask/1.png"
output_path = "examples/result/1.png"

# ---------------------------------------------------------------------------
# Build pipeline and load LoRA
# ---------------------------------------------------------------------------
device = "cuda"
dtype = torch.bfloat16

pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=dtype)
pipe.to(device)

pipe.load_lora_weights(lora_id)

# ---------------------------------------------------------------------------
# Preprocess images
# ---------------------------------------------------------------------------
source_image = Image.open(background_image_path).convert("RGB")
inpainting_mask = Image.open(insert_mask_path).convert("L")
background_image, _, crop_box, source_mask_cropped = process_source(
    source_image, inpainting_mask, image_size
)

ref_image = Image.open(ref_image_path).convert("RGB")
ref_mask = Image.open(ref_mask_path).convert("L")
ref_image = process_reference(ref_image, ref_mask, image_size)

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
generator = torch.Generator(device=device).manual_seed(seed)
image = pipe(
    image=[background_image, ref_image],
    prompt=prompt,
    height=image_size,
    width=image_size,
    num_inference_steps=num_inference_steps,
    guidance_scale=guidance_scale,
    generator=generator,
).images[0]

result_image = paste_back(image, source_image, crop_box, source_mask_cropped, feather=0)
result_image.save(output_path)
print(f"Saved result to {output_path}")
