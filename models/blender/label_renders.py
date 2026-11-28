"""Add labelled callouts to the station renders (run with the normal Python: needs Pillow).

    python models/blender/label_renders.py

Anchor points are the screen positions of each part, taken from the Blender cameras
(bpy_extras.object_utils.world_to_camera_view, origin top-left, 0..1).
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RENDERS = Path(__file__).resolve().parents[1] / "renders"

# (label, anchor x, anchor y, label x, label y)   all as fractions of the image
HERO = [
    ("Plasma beam director: 250 kW pulsed laser ablation telescope on an azimuth / elevation gimbal", 0.557, 0.398, 0.53, 0.07),
    ("Plasma beam: pulses push the fragment backwards until it falls and burns up", 0.80, 0.563, 0.66, 0.70),
    ("Thermal radiators: dump the beam's waste heat", 0.486, 0.268, 0.06, 0.13),
    ("Optical crosslinks: share LiDAR detections across the network", 0.477, 0.424, 0.06, 0.22),
    ("Hall-effect thrusters (xenon): orbit keeping and phasing", 0.399, 0.470, 0.06, 0.31),
    ("High-efficiency solar wings: multi-junction cells, about 40% efficient", 0.256, 0.663, 0.04, 0.80),
    ("LiDAR + camera head: finds untracked fragments, sizes them, classifies the material", 0.555, 0.567, 0.62, 0.86),
    ("Plasma contactor (hollow cathode): closes the tether's current loop", 0.559, 0.585, 0.62, 0.92),
    ("Electrodynamic tether: 5 km aluminium tape (top shown), propellant-free reboost and de-orbit", 0.525, 0.900, 0.08, 0.95),
    ("Tether deployer reel", 0.528, 0.589, 0.24, 0.88),
    ("Whipple bumper: shields the ram face from small debris", 0.569, 0.530, 0.70, 0.45),
    ("RCS thruster quads", 0.529, 0.578, 0.70, 0.52),
]
TETHER = [
    ("Plasma-beam station", 0.507, 0.205, 0.10, 0.12),
    ("Plasma beam", 0.70, 0.29, 0.72, 0.20),
    ("Insulated tether segment (first 20 m)", 0.507, 0.273, 0.58, 0.36),
    ("Bare aluminium segment collects electrons from the ionosphere", 0.499, 0.553, 0.56, 0.55),
    ("Lorentz force on the current bends the tether: thrust without propellant", 0.502, 0.45, 0.06, 0.45),
    ("End mass with hollow cathode (emits the electrons back)", 0.501, 0.787, 0.56, 0.80),
]


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), ("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        for base in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")):
            f = base / name
            if f.exists():
                return ImageFont.truetype(str(f), size)
    return ImageFont.load_default()


def label(src, dst, items, title, subtitle):
    im = Image.open(RENDERS / src).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im, "RGBA")
    f, ft, fs = font(round(H * 0.0175)), font(round(H * 0.03), bold=True), font(round(H * 0.018))
    for text, ax, ay, lx, ly in items:
        a = (ax * W, ay * H)
        tw = d.textlength(text, font=f)
        pad = H * 0.006
        x0 = min(lx * W, W - tw - 2 * pad - W * 0.01)          # keep the label inside the image
        y0 = min(ly * H, H - f.size - 3 * pad)
        box = (x0 - pad, y0 - pad, x0 + tw + pad, y0 + f.size + pad * 1.4)
        # leader from the anchor to the nearest edge of the label box
        ex = min(max(a[0], box[0]), box[2])
        ey = box[3] if a[1] > box[3] else (box[1] if a[1] < box[1] else (box[1] + box[3]) / 2)
        d.line([a, (ex, ey)], fill=(255, 255, 255, 200), width=max(1, round(H * 0.0016)))
        r = H * 0.0045
        d.ellipse((a[0] - r, a[1] - r, a[0] + r, a[1] + r), fill=(255, 255, 255, 235))
        d.rectangle(box, fill=(8, 12, 22, 190), outline=(255, 255, 255, 70))
        d.text((x0, y0), text, font=f, fill=(235, 240, 248, 255))
    d.text((W * 0.04, H * 0.025), title, font=ft, fill=(255, 255, 255, 255))
    d.text((W * 0.04, H * 0.025 + ft.size * 1.25), subtitle, font=fs, fill=(170, 182, 200, 255))
    im.save(RENDERS / dst)
    print("wrote", RENDERS / dst)


if __name__ == "__main__":
    label("station_hero.png", "station_hero_labelled.png", HERO, "Hybrid plasma-beam station",
          "Laser-ablation debris remover with electric propulsion and an electrodynamic tether")
    label("station_tether.png", "station_tether_labelled.png", TETHER, "Electrodynamic tether",
          "120 m of the 5 km tether shown; gravity gradient keeps it pointing at Earth")
