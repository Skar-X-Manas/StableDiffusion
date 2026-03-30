import tkinter as tk
import customtkinter as ctk
from PIL import ImageTk
from authtoken import auth_token
import torch
from torch import autocast
from diffusers import StableDiffusionPipeline

# Creating the app
app = tk.Tk()
app.geometry("532x632")
app.title("GenIMZ")
ctk.set_appearance_mode("dark")

# Textbox
prompt = ctk.CTkEntry(app, height=40, width=512, text_color="black", fg_color="white")
prompt.configure(font=("Arial", 20))
prompt.place(x=10, y=10)

# Label
lmain = ctk.CTkLabel(app, height=512, width=512)
lmain.configure(text="")
lmain.place(x=10, y=110)

modelid = "CompVis/stable-diffusion-v1-4"
device = "cuda"
pipe = StableDiffusionPipeline.from_pretrained(modelid, revision="fp16", torch_dtype=torch.float16, use_auth_token=auth_token)
pipe.to(device)

def generate():
    with autocast(device):
        image = pipe(prompt.get()).images[0]
        #image = pipe(prompt.get(), guidance_scale=8.5)["sample"][0]

    # Save the image to a file
    image.save('generatedimage.png')
    #img = ctk.CTkImage(image)
    img = ImageTk.PhotoImage(image)
    lmain.configure(image=img)

# Button
button = ctk.CTkButton(app, height=40, width=120, text_color="white", fg_color="green", command=generate)
button.configure(font=("Arial", 20), text="Generate")
button.place(x=206, y=60)

app.mainloop()
