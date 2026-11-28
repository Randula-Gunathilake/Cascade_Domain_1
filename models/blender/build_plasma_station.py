"""
Plasma-beam station: hybrid debris-removal device (Blender 5.x build script).

Run inside Blender (Scripting tab, or `blender --python build_plasma_station.py`).
Builds everything in its own collections, so running it again replaces the model.

Frame: +X = flight direction (velocity), +Y = orbit normal (solar wings), +Z = zenith, -Z = nadir (Earth).
Units: metres.

Subsystems
  Bus .................. hexagonal bus wrapped in gold MLI, aluminium end frames, Whipple bumper on the ram face
  Plasma beam director . 250 kW pulsed laser ablation telescope on an azimuth / elevation gimbal, laser head,
                          output window, secondary mirror on spider vanes, beam (effect)
  Sensors and comms .... LiDAR + camera head, two optical crosslink terminals (network links)
  Solar wings .......... two high-efficiency wings (multi-junction cells, ~40 %), 4 panels each, drive motors
  Thermal .............. dorsal radiator panels for the beam waste heat
  Propulsion ........... 2 Hall-effect thrusters (xenon) with cathodes and plumes, 8 RCS quads, xenon tanks
  Electrodynamic tether  deployer reel, plasma contactor (hollow cathode), 5 km aluminium tape tether
                          (insulated first part, bare collecting part), end mass with its own cathode
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT = "Plasma Beam Station"
TETHER_LEN = 120.0          # modelled length [m] (the real tether is ~5 km; the rest is off-frame)

# ----------------------------------------------------------------------------- collections
def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def wipe(coll):
    for ch in list(coll.children):
        wipe(ch)
    for ob in list(coll.objects):
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if data is not None and getattr(data, "users", 1) == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)


# ----------------------------------------------------------------------------- materials
def _new_mat(name):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    return m, nt, out


def principled(name, color, metallic=0.0, rough=0.5, coat=0.0, emit=None, strength=0.0, bump=0.0, bump_scale=6.0):
    m, nt, out = _new_mat(name)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1.0)
        b.inputs["Emission Strength"].default_value = strength
    if bump > 0:          # crinkled foil / panel texture
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = bump_scale
        nz.inputs["Detail"].default_value = 8.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    m.diffuse_color = (*color, 1.0)
    m.metallic, m.roughness = metallic, rough
    return m


def solar_cells(name):
    """Multi-junction cells under cover glass: dark blue-violet cells, silver interconnect grid."""
    m, nt, out = _new_mat(name)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (20.0, 12.0, 1.0)
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.offset = 0.0
    br.squash = 1.0
    br.inputs["Color1"].default_value = (0.012, 0.022, 0.085, 1)
    br.inputs["Color2"].default_value = (0.02, 0.03, 0.11, 1)
    br.inputs["Mortar"].default_value = (0.62, 0.64, 0.68, 1)
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Mortar Size"].default_value = 0.035
    br.inputs["Brick Width"].default_value = 1.0
    br.inputs["Row Height"].default_value = 1.0
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.9
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], br.inputs["Vector"])
    nt.links.new(br.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(br.outputs["Fac"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], b.inputs["Metallic"])
    b.inputs["Roughness"].default_value = 0.12
    b.inputs["Coat Weight"].default_value = 0.8
    b.inputs["Coat Roughness"].default_value = 0.03
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    m.diffuse_color = (0.02, 0.03, 0.1, 1.0)
    return m


def glow(name, color, strength, axis=0, fade=(1.0, 0.0), power=1.6):
    """Additive glow that fades along one axis of the object's bounding box (plumes, beams, window)."""
    m, nt, out = _new_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    # fac = lerp(fade[0] at coordinate 0 ... fade[1] at coordinate 1) ** power
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = fade[0]
    mr.inputs["To Max"].default_value = fade[1]
    nt.links.new(sep.outputs[axis], mr.inputs["Value"])
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = power
    nt.links.new(mr.outputs["Result"], pw.inputs[0])
    st = nt.nodes.new("ShaderNodeMath")
    st.operation = "MULTIPLY"
    st.inputs[1].default_value = strength
    nt.links.new(pw.outputs["Value"], st.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(st.outputs["Value"], em.inputs["Strength"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    try:
        m.surface_render_method = "BLENDED"
    except Exception:
        m.blend_method = "BLEND"
    m.diffuse_color = (*color, 0.4)
    return m


def unlit(name, color, strength=1.0):
    m, nt, out = _new_mat(name)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    m.diffuse_color = (*color, 1.0)
    return m


# ----------------------------------------------------------------------------- geometry helpers
def _cube(sx, sy, sz):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    return bm


def _cyl(r1, r2, depth, segs=48, axis="Z"):
    """Cylinder / cone centred on the origin along `axis`; r1 at the negative end, r2 at the positive end."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    if axis == "X":
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(90), 3, "Y"))
    elif axis == "Y":
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(-90), 3, "X"))
    return bm


def _sphere(r, half=False, segs=40):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=segs // 2, radius=r)
    if half:
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -1e-6], context="VERTS")
    return bm


def _ring(r_in, r_out, segs=64, axis="X"):
    """Flat annulus in the plane normal to `axis`."""
    bm = bmesh.new()
    inner, outer = [], []
    for k in range(segs):
        a = 2 * math.pi * k / segs
        c, s = math.cos(a), math.sin(a)
        if axis == "X":
            inner.append(bm.verts.new((0, r_in * c, r_in * s)))
            outer.append(bm.verts.new((0, r_out * c, r_out * s)))
        else:
            inner.append(bm.verts.new((r_in * c, r_in * s, 0)))
            outer.append(bm.verts.new((r_out * c, r_out * s, 0)))
    for k in range(segs):
        j = (k + 1) % segs
        bm.faces.new((inner[k], inner[j], outer[j], outer[k]))
    return bm


def _translate(bm, d):
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector(d))
    return bm


def make(name, bm, coll, mat=None, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, smooth=False, bevel=0.0,
         shadow=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    else:                       # smooth curved sides, keep sharp edges on caps and boxes
        try:
            me.shade_smooth()
            me.set_sharp_from_angle(angle=math.radians(35))
        except Exception:
            pass
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    ob.location = loc
    ob.rotation_euler = rot
    if mat is not None:
        me.materials.append(mat)
    if bevel > 0:
        md = ob.modifiers.new("Bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
        md.limit_method = "ANGLE"
    if not shadow:
        try:
            ob.visible_shadow = False
        except Exception:
            pass
    return ob


def empty(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, size=0.5):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_size = size
    coll.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    ob.location, ob.rotation_euler = loc, rot
    return ob


def curve(name, pts, coll, mat, width=0.0, bevel=0.0, parent=None, shadow=True):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.twist_mode = "MINIMUM"
    sp = cu.splines.new("NURBS" if len(pts) > 2 else "POLY")
    sp.points.add(len(pts) - 1)
    for p, xyz in zip(sp.points, pts):
        p.co = (*xyz, 1.0)
    if sp.type == "NURBS":
        sp.use_endpoint_u = True
        sp.order_u = min(4, len(pts))
    cu.resolution_u = 24
    cu.extrude = width
    cu.bevel_depth = bevel
    cu.bevel_resolution = 3
    ob = bpy.data.objects.new(name, cu)
    coll.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    cu.materials.append(mat)
    if not shadow:
        try:
            ob.visible_shadow = False
        except Exception:
            pass
    return ob


# ----------------------------------------------------------------------------- build
def build():
    scene = bpy.context.scene
    root = collection(ROOT)
    wipe(root)
    C = {k: collection(f"{k}", root) for k in (
        "Bus and structure", "Plasma beam director", "Sensors and comms", "Solar wings (high efficiency)",
        "Thermal radiators", "Propulsion: Hall thrusters", "Propulsion: RCS and tanks", "Electrodynamic tether",
        "Effects (beam and plumes)")}
    env = collection("Environment: Earth, lights, cameras")
    wipe(env)

    # materials
    M = dict(
        mli=principled("MLI gold foil", (0.86, 0.6, 0.24), metallic=1.0, rough=0.32, bump=0.35, bump_scale=9.0),
        mli_silver=principled("MLI silver foil", (0.78, 0.8, 0.83), metallic=1.0, rough=0.28, bump=0.3, bump_scale=9.0),
        alu=principled("Aluminium", (0.72, 0.74, 0.77), metallic=1.0, rough=0.28),
        dark=principled("Dark anodised", (0.035, 0.037, 0.042), metallic=0.6, rough=0.4),
        cfrp=principled("CFRP", (0.03, 0.03, 0.035), rough=0.45, coat=0.4),
        white=principled("White thermal paint", (0.82, 0.83, 0.85), rough=0.42),
        radiator=principled("Radiator OSR", (0.9, 0.92, 0.95), metallic=0.2, rough=0.12, coat=0.6, bump=0.04, bump_scale=40.0),
        mirror=principled("Mirror", (0.95, 0.96, 0.98), metallic=1.0, rough=0.02),
        glass=principled("Lens glass", (0.02, 0.025, 0.035), metallic=0.3, rough=0.03, coat=1.0),
        cells=solar_cells("High-efficiency multi-junction cells"),
        copper=principled("Copper", (0.85, 0.45, 0.25), metallic=1.0, rough=0.3),
        kapton=principled("Kapton insulated tether", (0.55, 0.28, 0.05), metallic=0.2, rough=0.35, emit=(1.0, 0.55, 0.15), strength=0.4),
        bare=principled("Bare aluminium tether", (0.85, 0.87, 0.9), metallic=1.0, rough=0.25, emit=(0.75, 0.85, 1.0), strength=0.9),
        window=unlit("Beam output window", (0.75, 0.45, 1.0), 25.0),
        lidar=unlit("LiDAR emitter", (0.25, 1.0, 0.55), 18.0),
        laserlink=unlit("Optical crosslink", (0.3, 0.9, 1.0), 14.0),
        hall_ring=unlit("Hall discharge channel", (0.45, 0.6, 1.0), 30.0),
        cathode=unlit("Hollow cathode tip", (1.0, 0.55, 0.2), 20.0),
        led=unlit("Status light", (1.0, 0.2, 0.15), 8.0),
    )
    FX = dict(
        beam=glow("Plasma beam (effect)", (0.68, 0.42, 1.0), 7.0, axis=0, fade=(1.0, 0.0), power=1.2),
        plume=glow("Hall plume (effect)", (0.35, 0.55, 1.0), 2.2, axis=0, fade=(0.0, 1.0), power=3.0),
        cathode_plume=glow("Cathode plume (effect)", (1.0, 0.55, 0.2), 2.0, axis=2, fade=(0.0, 1.0), power=2.6),
    )

    # ---------------------------------------------------------------- bus
    B = C["Bus and structure"]
    R_BUS, L_BUS = 1.5, 4.0
    bm = _cyl(R_BUS, R_BUS, L_BUS, segs=6, axis="X")
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(30), 3, "X"))
    bus = make("Bus (gold MLI)", bm, B, M["mli"], bevel=0.04)
    z_top = R_BUS * math.cos(math.radians(30))           # flat top / bottom faces
    for x, nm in ((L_BUS / 2, "Forward frame"), (-L_BUS / 2, "Aft frame")):
        bm = _cyl(R_BUS * 1.04, R_BUS * 1.04, 0.14, segs=6, axis="X")
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(30), 3, "X"))
        make(nm, bm, B, M["alu"], loc=(x, 0, 0), parent=bus, bevel=0.02)
    # silver MLI band and access panels
    bm = _cyl(R_BUS * 1.005, R_BUS * 1.005, 0.9, segs=6, axis="X")
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(30), 3, "X"))
    make("Silver MLI band", bm, B, M["mli_silver"], loc=(-0.3, 0, 0), parent=bus)
    for sx in (-1, 1):
        make(f"Access panel {'+Y' if sx > 0 else '-Y'}", _cube(1.1, 0.04, 0.8), B, M["white"],
             loc=(1.1, sx * (R_BUS * 0.87 + 0.02), 0.0), rot=(sx * math.radians(30) * 0, 0, 0), parent=bus, bevel=0.01)
    # Whipple bumper on the ram face (meteoroid and small debris shield)
    make("Whipple bumper (ram face)", _cyl(R_BUS * 0.95, R_BUS * 0.95, 0.04, segs=6, axis="X"), B, M["white"],
         loc=(L_BUS / 2 + 0.35, 0, 0), rot=(math.radians(30), 0, 0), parent=bus)
    for k in range(6):
        a = math.radians(60 * k)
        make(f"Bumper standoff {k + 1}", _cyl(0.03, 0.03, 0.35, segs=12, axis="X"), B, M["alu"],
             loc=(L_BUS / 2 + 0.17, 1.15 * math.cos(a), 1.15 * math.sin(a)), parent=bus)

    # ---------------------------------------------------------------- plasma beam director (laser ablation)
    P = C["Plasma beam director"]
    base = make("Gimbal azimuth ring", _cyl(0.95, 0.95, 0.28), P, M["alu"], loc=(1.0, 0, z_top + 0.14), parent=bus, bevel=0.02)
    turret = empty("Beam director azimuth", P, loc=(1.0, 0, z_top + 0.28), rot=(0, 0, math.radians(14)), parent=bus)
    make("Turret plate", _cyl(0.85, 0.85, 0.12), P, M["white"], loc=(0, 0, 0.06), parent=turret)
    for sy in (-1, 1):
        make(f"Yoke arm {'+Y' if sy > 0 else '-Y'}", _cube(0.32, 0.16, 1.25), P, M["white"],
             loc=(0, sy * 0.78, 0.68), parent=turret, bevel=0.02)
        make(f"Elevation motor {'+Y' if sy > 0 else '-Y'}", _cyl(0.2, 0.2, 0.18, axis="Y"), P, M["dark"],
             loc=(0, sy * 0.95, 1.15), parent=turret)
    pivot = empty("Beam director elevation", P, loc=(0, 0, 1.15), rot=(0, math.radians(13), 0), parent=turret)
    make("Telescope barrel", _cyl(0.56, 0.56, 3.0, axis="X"), P, M["white"], loc=(0.7, 0, 0), parent=pivot, bevel=0.015)
    make("Sun shade", _cyl(0.6, 0.66, 0.7, axis="X"), P, M["mli_silver"], loc=(2.45, 0, 0), parent=pivot)
    make("Aperture baffle", _ring(0.5, 0.66, axis="X"), P, M["dark"], loc=(2.8, 0, 0), parent=pivot)
    make("Primary mirror (inside)", _cyl(0.5, 0.5, 0.05, axis="X"), P, M["mirror"], loc=(1.0, 0, 0), parent=pivot)
    make("Beam output window", _cyl(0.22, 0.22, 0.03, axis="X"), P, M["window"], loc=(2.79, 0, 0), parent=pivot, shadow=False)
    make("Secondary mirror", _cyl(0.17, 0.17, 0.08, axis="X"), P, M["mirror"], loc=(2.6, 0, 0), parent=pivot)
    for k in range(4):
        a = math.radians(45 + 90 * k)
        make(f"Spider vane {k + 1}", _cube(0.03, 0.02, 0.42), P, M["dark"],
             loc=(2.6, 0.32 * math.cos(a), 0.32 * math.sin(a)), rot=(a - math.pi / 2, 0, 0), parent=pivot)
    make("Pulsed laser head", _cube(1.0, 0.9, 0.75), P, M["white"], loc=(-1.25, 0, 0), parent=pivot, bevel=0.03)
    make("Laser head radiator fins", _cube(0.9, 0.02, 0.6), P, M["radiator"], loc=(-1.25, 0.47, 0), parent=pivot)
    make("Capacitor bank (pulse power)", _cube(1.6, 0.7, 0.45), P, M["dark"], loc=(-0.3, 0, z_top + 0.23 - 0.0), parent=bus, bevel=0.02)
    # the beam itself (pulse train toward a fragment ahead and below)
    beam = make("Plasma beam (effect)", _translate(_cyl(0.07, 0.07, 90.0, segs=16, axis="X"), (45.0, 0, 0)),
                C["Effects (beam and plumes)"], FX["beam"], loc=(2.8, 0, 0), parent=pivot, shadow=False)

    # ---------------------------------------------------------------- sensors and comms
    S = C["Sensors and comms"]
    head = empty("LiDAR + camera head", S, loc=(L_BUS / 2 + 0.25, -0.75, -0.55), rot=(0, math.radians(8), math.radians(-12)), parent=bus)
    make("Sensor bracket", _cube(0.5, 0.12, 0.12), S, M["alu"], loc=(-0.25, 0, 0), parent=head)
    make("Sensor housing", _cube(0.45, 0.5, 0.36), S, M["white"], loc=(0.1, 0, 0), parent=head, bevel=0.02)
    make("LiDAR emitter", _cyl(0.07, 0.07, 0.06, axis="X"), S, M["lidar"], loc=(0.34, -0.12, 0.05), parent=head)
    make("LiDAR receiver", _cyl(0.11, 0.11, 0.06, axis="X"), S, M["glass"], loc=(0.34, 0.1, 0.05), parent=head)
    make("Camera lens", _cyl(0.07, 0.07, 0.1, axis="X"), S, M["glass"], loc=(0.36, 0.0, -0.1), parent=head)
    for k, sy in enumerate((-1, 1)):
        ped = make(f"Crosslink pedestal {k + 1}", _cyl(0.12, 0.12, 0.3), S, M["alu"], loc=(-1.3, sy * 0.7, z_top + 0.15), parent=bus)
        make(f"Optical crosslink terminal {k + 1}", _sphere(0.24, half=True), S, M["glass"], loc=(0, 0, 0.15), parent=ped, smooth=True)
        make(f"Crosslink laser {k + 1}", _sphere(0.05), S, M["laserlink"], loc=(0.12, 0, 0.3), parent=ped, smooth=True)
    make("Status light", _sphere(0.05), S, M["led"], loc=(1.8, 0, z_top + 0.02), parent=bus, smooth=True)

    # ---------------------------------------------------------------- high-efficiency solar wings
    W = C["Solar wings (high efficiency)"]
    PANEL_X, PANEL_Y, GAP, N_PANELS = 4.6, 3.0, 0.12, 4
    for sy in (-1, 1):
        tag = "+Y" if sy > 0 else "-Y"
        sada = make(f"Array drive motor {tag}", _cyl(0.28, 0.28, 0.45, axis="Y"), W, M["dark"],
                    loc=(-0.6, sy * (R_BUS * 0.87 + 0.22), 0), parent=bus)
        # the array drive turns each wing about its own long axis (Y) to face the sun
        wing = empty(f"Solar wing {tag}", W, loc=(0, sy * 0.2, 0), rot=(0, math.radians(30), 0), parent=sada)
        make(f"Wing yoke {tag}", _cube(0.14, 1.6, 0.14), W, M["cfrp"], loc=(0, sy * 0.8, 0), parent=wing)
        make(f"Yoke strut A {tag}", _cube(0.08, 1.9, 0.08), W, M["cfrp"], loc=(0.9, sy * 0.95, 0), rot=(0, 0, sy * math.radians(-28)), parent=wing)
        make(f"Yoke strut B {tag}", _cube(0.08, 1.9, 0.08), W, M["cfrp"], loc=(-0.9, sy * 0.95, 0), rot=(0, 0, sy * math.radians(28)), parent=wing)
        y0 = 1.6
        for k in range(N_PANELS):
            yc = sy * (y0 + PANEL_Y / 2 + k * (PANEL_Y + GAP))
            make(f"Panel {k + 1} cells {tag}", _cube(PANEL_X, PANEL_Y, 0.04), W, M["cells"], loc=(0, yc, 0), parent=wing)
            make(f"Panel {k + 1} frame {tag}", _cube(PANEL_X + 0.1, PANEL_Y + 0.06, 0.03), W, M["cfrp"], loc=(0, yc, -0.025), parent=wing)
            if k < N_PANELS - 1:
                for hx in (-1.5, 1.5):
                    make(f"Hinge {k + 1}{'a' if hx < 0 else 'b'} {tag}", _cyl(0.04, 0.04, 0.2, segs=12, axis="Y"), W, M["alu"],
                         loc=(hx, sy * (y0 + (k + 1) * (PANEL_Y + GAP) - GAP / 2), -0.02), parent=wing)
        make(f"Wing tip sensor {tag}", _cube(0.2, 0.1, 0.06), W, M["alu"],
             loc=(0, sy * (y0 + N_PANELS * (PANEL_Y + GAP) + 0.05), 0), parent=wing)

    # ---------------------------------------------------------------- thermal radiators (beam waste heat)
    T = C["Thermal radiators"]
    make("Radiator mast", _cube(0.18, 0.18, 0.9), T, M["alu"], loc=(-1.45, 0, z_top + 0.45), parent=bus)
    for k, z0 in enumerate((1.0, 2.75)):
        make(f"Radiator panel {k + 1}", _cube(3.0, 0.06, 1.6), T, M["radiator"], loc=(-1.45, 0, z_top + z0 + 0.8), parent=bus, bevel=0.01)
        for j in range(6):
            for side in (-1, 1):
                make(f"Radiator heat pipe {k + 1}.{j + 1}{'a' if side < 0 else 'b'}", _cyl(0.022, 0.022, 1.55, segs=10), T, M["copper"],
                     loc=(-2.7 + j * 0.5, side * 0.045, z_top + z0 + 0.8), parent=bus)
    make("Radiator hinge", _cyl(0.06, 0.06, 3.0, segs=16, axis="X"), T, M["alu"], loc=(-1.45, 0, z_top + 2.68), parent=bus)

    # ---------------------------------------------------------------- propulsion: Hall thrusters (xenon)
    H = C["Propulsion: Hall thrusters"]
    plate = make("Thruster gimbal plate", _cube(0.18, 2.3, 1.1), H, M["dark"], loc=(-L_BUS / 2 - 0.12, 0, 0), parent=bus, bevel=0.02)
    for k, sy in enumerate((-1, 1)):
        th = empty(f"Hall thruster {k + 1}", H, loc=(-0.12, sy * 0.62, 0), rot=(0, 0, sy * math.radians(-4)), parent=plate)
        make(f"Hall thruster body {k + 1}", _cyl(0.42, 0.42, 0.36, axis="X"), H, M["alu"], loc=(-0.18, 0, 0), parent=th, bevel=0.01)
        make(f"Magnetic pole {k + 1}", _cyl(0.22, 0.22, 0.04, axis="X"), H, M["dark"], loc=(-0.37, 0, 0), parent=th)
        make(f"Discharge channel {k + 1}", _ring(0.24, 0.34, axis="X"), H, M["hall_ring"], loc=(-0.365, 0, 0), parent=th, shadow=False)
        make(f"Outer pole {k + 1}", _ring(0.34, 0.43, axis="X"), H, M["dark"], loc=(-0.364, 0, 0), parent=th)
        cath = make(f"Hall cathode {k + 1}", _cyl(0.05, 0.05, 0.3, segs=16, axis="X"), H, M["alu"], loc=(-0.3, 0, 0.5), parent=th)
        make(f"Hall cathode tip {k + 1}", _sphere(0.035), H, M["cathode"], loc=(-0.16, 0, 0), parent=cath, smooth=True)
        bm = _cyl(1.15, 0.34, 5.5, segs=32, axis="X")         # wide far end at -X
        _translate(bm, (-2.75, 0, 0))
        make(f"Hall plume {k + 1}", bm, C["Effects (beam and plumes)"], FX["plume"], loc=(-0.37, 0, 0), parent=th, smooth=True, shadow=False)

    # ---------------------------------------------------------------- RCS quads and xenon tanks
    Q = C["Propulsion: RCS and tanks"]
    corners = [(x, sy, sz) for x in (L_BUS / 2 - 0.35, -L_BUS / 2 + 0.35) for sy in (-1, 1) for sz in (-1, 1)]
    for k, (x, sy, sz) in enumerate(corners):
        a = math.atan2(sz * 0.72, sy * 1.25)
        quad = empty(f"RCS quad {k + 1}", Q, loc=(x, 1.25 * sy * 1.02, 0.72 * sz * 1.02), rot=(a, 0, 0), parent=bus)
        make(f"RCS block {k + 1}", _cube(0.2, 0.2, 0.2), Q, M["dark"], loc=(0, 0.1, 0), parent=quad, bevel=0.01)
        for j, (rx, ry, rz) in enumerate(((0, 0, 0), (math.pi / 2, 0, 0), (-math.pi / 2, 0, 0), (0, 0, math.pi / 2))):
            nz = _translate(_cyl(0.045, 0.02, 0.14, segs=16, axis="Y"), (0, 0.07, 0))
            make(f"RCS nozzle {k + 1}.{j + 1}", nz, Q, M["alu"], loc=(0, 0.1, 0), rot=(rx, ry, rz), parent=quad)
    for k, sy in enumerate((-1, 1)):
        make(f"Xenon tank {k + 1}", _sphere(0.42), Q, M["alu"], loc=(-1.15, sy * 0.55, -z_top - 0.25), parent=bus, smooth=True)
        make(f"Tank strap {k + 1}", _cyl(0.43, 0.43, 0.06), Q, M["dark"], loc=(-1.15, sy * 0.55, -z_top - 0.25), parent=bus)

    # ---------------------------------------------------------------- electrodynamic tether (hybrid propulsion)
    E = C["Electrodynamic tether"]
    dep = make("Tether deployer (reel housing)", _cyl(0.5, 0.5, 0.75), E, M["white"], loc=(0.55, 0, -z_top - 0.38), parent=bus, bevel=0.02)
    make("Tether reel (visible spool)", _cyl(0.38, 0.38, 0.5), E, M["copper"], loc=(0, 0, 0.02), parent=dep)
    make("Deployer window band", _cyl(0.505, 0.505, 0.22), E, M["dark"], loc=(0, 0, 0.0), parent=dep)
    make("Tether exit guide", _cyl(0.06, 0.22, 0.25), E, M["alu"], loc=(0, 0, -0.5), parent=dep)
    make("Tether brake / cutter", _cube(0.3, 0.2, 0.15), E, M["dark"], loc=(0.35, 0, -0.32), parent=dep, bevel=0.01)
    pc = make("Plasma contactor (hollow cathode)", _cyl(0.09, 0.07, 0.4, segs=24), E, M["alu"],
              loc=(1.55, 0.55, -z_top - 0.22), parent=bus)
    make("Plasma contactor keeper", _sphere(0.06), E, M["cathode"], loc=(0, 0, -0.22), parent=pc, smooth=True)
    make("Contactor plume", _translate(_cyl(0.9, 0.06, 1.8, segs=24), (0, 0, -0.9)), C["Effects (beam and plumes)"],
         FX["cathode_plume"], loc=(1.55, 0.55, -z_top - 0.45), parent=bus, smooth=True, shadow=False)
    make("EDT power processing unit", _cube(0.9, 0.7, 0.35), E, M["white"], loc=(1.6, -0.55, -z_top - 0.18), parent=bus, bevel=0.02)
    # tether path (world space): hangs to nadir (gravity gradient), bowed sideways by the Lorentz force and drag
    top = Vector((0.55, 0.0, -z_top - 1.05))
    path = [top + Vector(p) for p in ((0, 0, 0), (-0.4, 0.2, -6), (-1.8, 0.6, -20))]
    curve("Tether: insulated segment (first 20 m)", path, E, M["kapton"], width=0.06)
    bare = [path[-1]] + [top + Vector(p) for p in ((-3.2, 1.0, -40), (-5.0, 1.5, -70), (-5.2, 1.6, -95), (-4.2, 1.4, -TETHER_LEN))]
    curve("Tether: bare collecting segment (to 5 km)", bare, E, M["bare"], width=0.06)
    end = top + Vector((-4.2, 1.4, -TETHER_LEN - 0.4))
    em = make("Tether end mass", _cube(0.8, 0.8, 0.6), E, M["mli"], loc=end, bevel=0.03)
    make("End mass solar panel", _cube(0.75, 0.75, 0.03), E, M["cells"], loc=(0, 0, 0.32), parent=em)
    make("End mass hollow cathode", _cyl(0.05, 0.05, 0.25, segs=16), E, M["alu"], loc=(0, 0, -0.42), parent=em)
    make("End mass cathode tip", _sphere(0.045), E, M["cathode"], loc=(0, 0, -0.56), parent=em, smooth=True)
    make("End mass cathode plume", _translate(_cyl(0.6, 0.05, 1.3, segs=24), (0, 0, -0.65)), C["Effects (beam and plumes)"],
         FX["cathode_plume"], loc=(0, 0, -0.56), parent=em, smooth=True, shadow=False)

    # ---------------------------------------------------------------- environment: Earth, light, cameras
    earth_mat = earth_material()
    atmo_mat = atmosphere_material()
    make("Earth", _sphere(4000.0, segs=128), env, earth_mat, loc=(0, 0, -4900.0), smooth=True)
    make("Atmosphere", _sphere(4045.0, segs=128), env, atmo_mat, loc=(0, 0, -4900.0), smooth=True, shadow=False)
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 4.5
    sun.angle = math.radians(0.53)
    sun_ob = bpy.data.objects.new("Sun", sun)
    env.objects.link(sun_ob)
    sun_ob.rotation_euler = (math.radians(52), math.radians(8), math.radians(38))
    fill = bpy.data.lights.new("Earthshine", "SUN")
    fill.energy = 0.6
    fill.color = (0.55, 0.7, 1.0)
    fill_ob = bpy.data.objects.new("Earthshine", fill)
    env.objects.link(fill_ob)
    fill_ob.rotation_euler = (math.radians(170), 0, 0)
    world_stars(scene)

    cams = {}
    for name, loc, target, lens in (
            ("Cam Hero", (19.5, -24.5, 10.0), (-0.8, 0, 0.0), 32),
            ("Cam Tether", (150.0, -205.0, 5.0), (-3.0, 0, -58.0), 26),
            ("Cam Thrusters", (-12.5, -9.5, 3.8), (-2.2, 0, 0.0), 40),
            ("Cam Beam director", (6.5, -6.0, 4.4), (1.4, 0, 2.2), 40)):
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.clip_start, cd.clip_end = 0.1, 20000.0
        co = bpy.data.objects.new(name, cd)
        env.objects.link(co)
        co.location = loc
        tgt = empty(f"{name} target", env, loc=target, size=0.3)
        con = co.constraints.new("TRACK_TO")
        con.target = tgt
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"
        cams[name] = co
    scene.camera = cams["Cam Hero"]
    render_settings(scene)
    return cams


def earth_material():
    m, nt, out = _new_mat("Earth surface")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    land = nt.nodes.new("ShaderNodeTexNoise")
    land.inputs["Scale"].default_value = 5.0
    land.inputs["Detail"].default_value = 10.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.52
    ramp.color_ramp.elements[0].color = (0.01, 0.05, 0.16, 1)
    ramp.color_ramp.elements[1].position = 0.56
    ramp.color_ramp.elements[1].color = (0.12, 0.14, 0.06, 1)
    cloud = nt.nodes.new("ShaderNodeTexNoise")
    cloud.inputs["Scale"].default_value = 14.0
    cloud.inputs["Detail"].default_value = 6.0
    cramp = nt.nodes.new("ShaderNodeValToRGB")
    cramp.color_ramp.elements[0].position = 0.5
    cramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    cramp.color_ramp.elements[1].position = 0.68
    cramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (0.55, 0.58, 0.62, 1)
    nt.links.new(tc.outputs["Generated"], land.inputs["Vector"])
    nt.links.new(tc.outputs["Generated"], cloud.inputs["Vector"])
    nt.links.new(land.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(cloud.outputs["Fac"], cramp.inputs["Fac"])
    nt.links.new(cramp.outputs["Color"], mix.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    m.diffuse_color = (0.05, 0.12, 0.3, 1)
    return m


def atmosphere_material():
    m, nt, out = _new_mat("Atmosphere glow")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 4.0
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 1.1
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.25, 0.55, 1.0, 1)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(lw.outputs["Facing"], pw.inputs[0])
    nt.links.new(pw.outputs["Value"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], em.inputs["Strength"])
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    try:
        m.surface_render_method = "BLENDED"
    except Exception:
        m.blend_method = "BLEND"
    return m


def world_stars(scene):
    w = bpy.data.worlds.get("Space") or bpy.data.worlds.new("Space")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 420.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (1, 1, 1, 1)
    ramp.color_ramp.elements[1].position = 0.045
    ramp.color_ramp.elements[1].color = (0.0005, 0.0006, 0.0012, 1)
    nt.links.new(tc.outputs["Generated"], vor.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs[0], out.inputs["Surface"])


def render_settings(scene):
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
    try:
        scene.eevee.taa_render_samples = 64
    except Exception:
        pass
    for attr, val in (("use_raytracing", True), ("use_shadows", True)):
        try:
            setattr(scene.eevee, attr, val)
        except Exception:
            pass
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    # glow on the emissive parts (compositor glare)
    try:
        ng = bpy.data.node_groups.get("Station glow") or bpy.data.node_groups.new("Station glow", "CompositorNodeTree")
        ng.nodes.clear()
        if not any(s.name == "Image" and s.in_out == "OUTPUT" for s in ng.interface.items_tree):
            ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = ng.nodes.new("CompositorNodeRLayers")
        gl = ng.nodes.new("CompositorNodeGlare")
        for key, vals in (("Type", ("Bloom", "BLOOM")), ("Quality", ("High", "HIGH"))):
            for val in vals:
                try:
                    if key in gl.inputs:
                        gl.inputs[key].default_value = val
                    else:
                        setattr(gl, key.lower() if key != "Type" else "glare_type", val)
                    break
                except Exception:
                    continue
        for nm, val in (("Threshold", 1.5), ("Strength", 0.45), ("Size", 0.55)):
            if nm in gl.inputs:
                try:
                    gl.inputs[nm].default_value = val
                except Exception:
                    pass
        go = ng.nodes.new("NodeGroupOutput")
        ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
        ng.links.new(gl.outputs["Image"], go.inputs[0])
        scene.compositing_node_group = ng
    except Exception as e:  # compositor API differs between versions: the render works without glow
        print("glow setup skipped:", e)


if __name__ == "__main__":
    build()
