
There are two pretrained VAE's to choose from. You may also train one yourself - you can find instructions on lucidrains repo. 

### taming.VQGanVAE1024

#### Low VRAM/Fairly Accurate

Offered generously by the authors of <a href="https://github.com/CompVis/taming-transformers">Taming Transformers</a>
This VAE is capable of generalizing and is also quite a bit easier to run than OpenAI's pretrained VAE (see below)
A theoretical speedup of 16x is possible - although it seems to be more in the range of 2-4x in my experience. 
VRAM savings are substantial.

```python
from dalle_pytorch import VQGanVAE1024
vae = VQGanVAE1024()
```

### dalle_pytorch.OpenAIDiscreteVAE
#### (Accurate - More VRAM)
```python
from dalle_pytorch import OpenAIDiscreteVAE, DALLE
vae = OpenAIDiscreteVAE()
```

### Instantiate DALLE with your VAE of choice
dalle = DALLE(
    dim = 1024,
    vae = vae,
)

###
```python
text = torch.randint(0, 10000, (4, 256))
images = torch.randn(4, 3, 256, 256)
mask = torch.ones_like(text).bool()

loss = dalle(text, images, mask = mask, return_loss = True)
loss.backward()
```