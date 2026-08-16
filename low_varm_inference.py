from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
import torch
from PIL import Image

from utils import process_source, process_reference, paste_back

vram_config = {
    "offload_dtype": "disk",
    "offload_device": "disk",
    "onload_dtype": torch.float8_e4m3fn,
    "onload_device": "cpu",
    "preparing_dtype": torch.float8_e4m3fn,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}


pipe = Flux2ImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="text_encoder/*.safetensors", **vram_config),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="transformer/*.safetensors", **vram_config),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="tokenizer/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
)
pipe.load_lora(pipe.dit, ModelConfig(model_id="HuanJue/Easy-Insert", origin_file_pattern="easy-insert.safetensors"))
prompt = "Replace the white mask of image1 with the content in image2. Preserving the background, lighting, and surrounding elements, maintain a seamless and natural result."
image_size = 1024
background_image_path = "examples/background_image/1.png"
insert_mask_path = "examples/insert_mask/1.png"
ref_image_path = "examples/ref_image/1.png"
ref_mask_path = "examples/ref_mask/1.png"

source_image = Image.open(background_image_path).convert('RGB')
inpainting_mask = Image.open(insert_mask_path).convert('L')
background_image, _, crop_box, source_mask_cropped = process_source(source_image, inpainting_mask, image_size)

ref_image = Image.open(ref_image_path).convert('RGB')
ref_mask = Image.open(ref_mask_path).convert('L')
ref_image = process_reference(ref_image, ref_mask, image_size)
image = pipe(prompt, edit_image=[background_image, ref_image], seed=1, rand_device="cuda", num_inference_steps=15, cfg_scale=4, height=image_size, width=image_size)
result_image = paste_back(image, source_image, crop_box, source_mask_cropped, feather=0)
result_image.save("examples/result/1.png")
