# Dibuja el logo de Loqtor (una Q que es un globo de diálogo, con ondas de sonido) y los íconos de la web.
# Correr desde la raíz del repo con un Python que tenga Pillow: python logo/generar.py

from PIL import Image, ImageDraw
import sys
S=2048; k=S/1024
def L(v): return v*k
img=Image.new("RGBA",(S,S),(0,0,0,0))
# degradado diagonal
g=Image.new("RGBA",(S,S))
px=g.load()
a=(123,108,255); b=(72,52,214)
for y in range(S):
    for x in range(0,S):
        t=(x+y)/(2*S)
        px[x,y]=tuple(int(a[i]+(b[i]-a[i])*t) for i in range(3))+(255,)
mask=Image.new("L",(S,S),0); ImageDraw.Draw(mask).rounded_rectangle([0,0,S-1,S-1],radius=L(230),fill=255)
img.paste(g,(0,0),mask)
d=ImageDraw.Draw(img)
W=(255,255,255,255)
cx,cy,r,sw=L(476),L(476),L(272),L(68)
d.ellipse([cx-r,cy-r,cx+r,cy+r],outline=W,width=int(sw))
# cola de la Q
def linea(x1,y1,x2,y2,w):
    d.line([x1,y1,x2,y2],fill=W,width=int(w))
    for x,y in((x1,y1),(x2,y2)): d.ellipse([x-w/2,y-w/2,x+w/2,y+w/2],fill=W)
import math
ro=r+sw/2
pts=[(cx+ro*math.cos(math.radians(a)),cy+ro*math.sin(math.radians(a))) for a in (18,72)]
d.polygon([pts[0],(L(790),L(790)),pts[1],(cx,cy)],fill=W)
ri=r-sw/2
m2=Image.new("L",(S,S),0); ImageDraw.Draw(m2).ellipse([cx-ri,cy-ri,cx+ri,cy+ri],fill=255)
img.paste(g,(0,0),m2); d=ImageDraw.Draw(img)
# barras de sonido adentro
for i,h in enumerate([110,210,290,210,110]):
    x=cx+L((i-2)*76); w=L(46); hh=L(h)
    d.rounded_rectangle([x-w/2,cy-hh/2,x+w/2,cy+hh/2],radius=w/2,fill=W)
for n in (512,192,180,32):
    img.resize((n,n),Image.LANCZOS).save(f"app/iconos/icono-{n}.png")
img.resize((1024,1024),Image.LANCZOS).save("logo/loqtor.png")
