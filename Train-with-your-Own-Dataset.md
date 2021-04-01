
There are two pretrained VAE's to choose from. You may also train one yourself - you can find instructions on lucidrains repo. 

1.) `VQGanVAE1024` - VRAM savings are substantial. Runs faster as well. Somewhat less accurate, however.

```python
from dalle_pytorch import VQGanVAE1024
vae = VQGanVAE1024()
```

2.) OpenAIDiscreteVAE (Accurate - More VRAM)
```python
from dalle_pytorch import OpenAIDiscreteVAE, DALLE
vae = OpenAIDiscreteVAE()
```

### Instantiate DALLE with your VAE of choice
```python
dalle = DALLE(
    dim = 1024,
    vae = vae,
)
```

### Calculate loss between an image and a caption:
```python
text = torch.randint(0, 10000, (4, 256))
images = torch.randn(4, 3, 256, 256)
mask = torch.ones_like(text).bool()

loss = dalle(text, images, mask = mask, return_loss = True)
loss.backward()
```