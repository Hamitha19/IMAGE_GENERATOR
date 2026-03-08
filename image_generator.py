import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

print("Loading model... Please wait.")

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32
)

pipe = pipe.to("cpu")

prompt = input("Enter your image prompt: ")

print("Generating image...")

image = pipe(prompt).images[0]

plt.imshow(image)
plt.axis("off")
plt.show()

image.save("generated_image.png")

print("Image saved as generated_image.png")