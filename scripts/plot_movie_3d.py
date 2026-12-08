"""3D movie of the two beams in (x, v, t), from the density volume that scripts/volume_frames.cpp records.

    python scripts/plot_movie_3d.py <volume file> <output.mp4> [--still N]

Time grows toward the camera: the front face is the current phase space frame and the history stays behind it.
--still N writes one PNG of video frame N next to the output instead of the movie, for tuning the look.
"""
import os
import sys
import tempfile

import numpy as np
import pyvista as pv
import vtk

BEAM_RIGHT = np.array([0x25, 0x7d, 0xe0]) / 255   # particles started with +vb (even index)
BEAM_LEFT = np.array([0xf4, 0x72, 0x30]) / 255    # particles started with -vb (odd index)
BACKGROUND = "#0b0d12"
INK = "#d8dce4"
FPS = 30
SIZE = (2560, 1440)
TEXT = SIZE[1] / 1080   # text sizes below are set for 1080p
BOX = np.array([4.0, 1.6, 4.0])   # scene size of the x, v and t axes
ORBIT_S, HOLD_S = 9.0, 1.0


def helvetica():
    """regular and bold Helvetica as single font files, since VTK cannot read the macOS .ttc collection"""
    path = "/System/Library/Fonts/Helvetica.ttc"
    if not os.path.exists(path):
        return None
    from fontTools.ttLib import TTCollection
    folder = tempfile.mkdtemp(prefix="helvetica")
    files = {}
    for face, style in ((0, "regular"), (1, "bold")):
        files[style] = os.path.join(folder, f"{style}.ttf")
        TTCollection(path).fonts[face].save(files[style])
    return files


def read_volume(path):
    head = np.fromfile(path, count=1, dtype=[("magic", "S8"), ("particles", "<i4"), ("cells", "<i4"),
                                             ("frames", "<i4"), ("every", "<i4"), ("xbins", "<i4"),
                                             ("vbins", "<i4"), ("L", "<f8"), ("dt", "<f8"), ("A", "<f8"),
                                             ("vmax", "<f8")])[0]
    if head["magic"] != b"TSVOLUM":
        sys.exit(f"{path} is not a file from volume_frames")
    nx, nv, cells = int(head["xbins"]), int(head["vbins"]), int(head["cells"])
    frames = np.memmap(path, mode="r", offset=64, shape=(int(head["frames"]),),
                       dtype=[("t", "<f8"), ("kinetic", "<f8"), ("field", "<f8"), ("E", "<f4", (cells,)),
                              ("f", "<u2", (2, nv, nx))])
    return head, frames


def colour(counts, ref):
    """rgba uint8 from the two beam counts [..., 2, nv, nx], beam mix sets the hue and density the brightness"""
    right = counts[..., 0, :, :].astype(np.float32)
    left = counts[..., 1, :, :].astype(np.float32)
    total = right + left
    mix = np.divide(right, total, out=np.full_like(total, 0.5), where=total > 0)[..., None]
    level = np.clip(total / ref, 0, 1) ** 0.6
    rgb = mix * BEAM_RIGHT + (1 - mix) * BEAM_LEFT
    rgb = rgb * (0.35 + 0.65 * level[..., None]) + 0.45 * level[..., None] ** 3
    out = np.empty(total.shape + (4,), np.uint8)
    out[..., :3] = np.clip(rgb * 255, 0, 255)
    out[..., 3] = level * 255
    return out


def volume_actor(rgba, spacing):
    nt, nv, nx = rgba.shape[:3]
    image = vtk.vtkImageData()
    image.SetDimensions(nx, nv, nt)
    image.SetSpacing(*spacing)
    image.SetOrigin(0, -BOX[1] / 2, 0)
    image.GetPointData().SetScalars(pv.convert_array(rgba.reshape(-1, 4), name="rgba"))

    mapper = vtk.vtkGPUVolumeRayCastMapper()
    mapper.SetInputData(image)
    mapper.SetBlendModeToComposite()
    opacity = vtk.vtkPiecewiseFunction()
    opacity.AddPoint(0, 0.0)
    opacity.AddPoint(10, 0.0)
    opacity.AddPoint(90, 0.35)
    opacity.AddPoint(255, 0.9)
    prop = vtk.vtkVolumeProperty()
    prop.IndependentComponentsOff()
    prop.SetScalarOpacity(opacity)
    prop.SetScalarOpacityUnitDistance(spacing[2] * 3)
    prop.SetInterpolationTypeToLinear()
    prop.ShadeOff()
    actor = vtk.vtkVolume()
    actor.SetMapper(mapper)
    actor.SetProperty(prop)
    plane = vtk.vtkPlane()
    plane.SetNormal(0, 0, -1)
    mapper.AddClippingPlane(plane)
    return actor, plane


def flat_text(s, height, anchor, right, up, align=(0.5, 0.5)):
    """text as flat geometry in the plane of right and up, align is the fraction of its box placed at anchor"""
    src = vtk.vtkVectorText()
    src.SetText(s)
    src.Update()
    mesh = pv.wrap(src.GetOutput())
    pts = mesh.points * (height / 1.0)
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    lx = pts[:, 0] - (x0 + align[0] * (x1 - x0))
    ly = pts[:, 1] - align[1] * height
    mesh.points = np.asarray(anchor) + np.outer(lx, right) + np.outer(ly, up)
    return mesh


def axis_meshes(start, end, ticks, tick_dir, label_up, label_right, titles, size):
    """axis line, its tick marks and labels as one line mesh and one text mesh; ticks are (position 0..1, text)"""
    start, end, tick_dir = np.asarray(start, float), np.asarray(end, float), np.asarray(tick_dir, float)
    lines = [pv.Line(start, end)]
    text = []
    for f, label in ticks:
        p = start + f * (end - start)
        lines.append(pv.Line(p, p + 0.4 * size * tick_dir))
        text.append(flat_text(label, size, p + 1.0 * size * tick_dir, label_right, label_up,
                              align=titles["tick_align"]))
    mid = (start + end) / 2 + titles["offset"] * size * tick_dir
    text.append(flat_text(titles["text"], 1.15 * size, mid, titles["right"], titles["up"], align=(0.5, 0.5)))
    return pv.merge(lines), pv.merge(text)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        sys.exit(__doc__)
    still = int(sys.argv[sys.argv.index("--still") + 1]) if "--still" in sys.argv else None
    if still is not None:
        args = args[:2]
    path, out = args
    head, frames = read_volume(path)
    nt, (_, nv, nx) = len(frames), frames["f"].shape[1:]
    L, vmax = float(head["L"]), float(head["vmax"])
    t = np.asarray(frames["t"])
    spacing = BOX / np.array([nx - 1, nv - 1, nt - 1])

    counts = np.asarray(frames["f"])
    total = counts.sum(axis=1, dtype=np.uint32)
    # the reference comes from after saturation, so the vortices are bright and the cold early beams saturate
    late = total[np.asarray(frames["t"]) > 15]
    ref = float(np.percentile(late[late > 0], 99.5))
    print(f"{nx} x {nv} x {nt} voxels, density reference {ref:.0f} particles per bin")
    rgba = colour(counts, ref)
    del total

    pv.global_theme.font.color = INK
    plotter = pv.Plotter(off_screen=True, window_size=SIZE)
    plotter.set_background(BACKGROUND)
    volume, clip = volume_actor(rgba, spacing)
    plotter.add_actor(volume)

    # the current frame as an opaque-where-dense sheet on the front face
    sheet = pv.ImageData(dimensions=(nx, nv, 1), spacing=(spacing[0], spacing[1], 1), origin=(0, -BOX[1] / 2, 0))
    sheet.point_data["rgba"] = rgba[0].reshape(-1, 4)
    plotter.add_mesh(sheet, scalars="rgba", rgba=True, lighting=False, name="sheet")

    fonts = helvetica()

    def overlay(text, position, size, colour, name, bold=False):
        actor = plotter.add_text(text, position=position, font_size=int(size * TEXT), color=colour, name=name)
        prop = actor.GetTextProperty()
        if fonts:
            prop.SetFontFamily(vtk.VTK_FONT_FILE)
            prop.SetFontFile(fonts["bold" if bold else "regular"])
        else:
            prop.SetFontFamilyToArial()
            prop.SetBold(bold)
        return actor

    left, top = int(40 * TEXT), SIZE[1] - int(70 * TEXT)
    overlay("Two-stream instability (with respect to position, velocity and time)", (left, top), 20, INK, "title")
    overlay("beam started at +v_b", (SIZE[0] - int(330 * TEXT), SIZE[1] - int(60 * TEXT)), 11, tuple(BEAM_RIGHT),
            "legend_right")
    overlay("beam started at -v_b", (SIZE[0] - int(330 * TEXT), SIZE[1] - int(95 * TEXT)), 11, tuple(BEAM_LEFT),
            "legend_left")
    # axes are flat geometry fixed in the scene: x and v on the front face (they move with it along t), time on
    # the x = L, v = -vmax edge with its text on the right side wall
    size, gap = 0.07, 0.06
    bottom, side = -BOX[1] / 2 - gap, -gap
    ex, ey, ez = np.eye(3)
    x_ticks = [(x / L, f"{x:g}") for x in (0, 25, 50, 75)]
    v_ticks = [((v + vmax) / (2 * vmax), f"{v:g}") for v in np.arange(-vmax, vmax + 1e-9, 2)]
    x_lines, x_text = axis_meshes((0, bottom, 0), (BOX[0], bottom, 0), x_ticks, -ey, ey, ex,
                                  dict(text="position x", offset=3.2, right=ex, up=ey, tick_align=(0.5, 1.0)), size)
    v_lines, v_text = axis_meshes((side, -BOX[1] / 2, 0), (side, BOX[1] / 2, 0), v_ticks, -ex, ey, ex,
                                  dict(text="velocity v", offset=3.6, right=ey, up=-ex, tick_align=(1.0, 0.5)), size)
    front = [plotter.add_mesh(m, color=INK, lighting=False, line_width=2 * TEXT)
             for m in (x_lines, x_text, v_lines, v_text)]
    t_axis = plotter.add_mesh(pv.Line((BOX[0] + gap, bottom, 0), (BOX[0] + gap, bottom, 1)), color=INK,
                              lighting=False, line_width=2 * TEXT)
    t_ticks = []
    for tick in (0, 10, 20, 30, 40, 50):
        p = np.array([BOX[0] + gap, bottom, tick / t[-1] * BOX[2]])
        mark = pv.Line(p, p - 0.4 * size * ey)
        label = flat_text(f"{tick:g}", size, p - 1.0 * size * ey, -ez, ey, align=(0.5, 1.0))
        t_ticks.append((tick, [plotter.add_mesh(m, color=INK, lighting=False, line_width=2 * TEXT)
                               for m in (mark, label)]))
    t_title = plotter.add_mesh(flat_text("time t", 1.15 * size, (BOX[0] + gap, bottom - 3.2 * size, BOX[2] / 2),
                                         -ez, ey), color=INK, lighting=False)

    grow = nt
    hold = int(HOLD_S * FPS)
    orbit = int(ORBIT_S * FPS)
    centre = np.array([BOX[0] / 2, 0, BOX[2] / 2])
    end_view = dict(az=38.0, el=24.0, r=10.0)

    def set_frame(j):
        k = min(j, nt - 1)
        z = k * spacing[2]
        clip.SetOrigin(0, 0, z + 1e-6)
        sheet.origin = (0, -BOX[1] / 2, z)
        sheet.point_data["rgba"] = rgba[k].reshape(-1, 4)
        overlay(f"t = {t[k]:.2f}", (left, SIZE[1] - int(118 * TEXT)), 16, INK, "time", bold=True)

        # face-on at first (the 2D movie), then swing out to the oblique view while the history builds up
        u = ease((j / grow - 0.12) / 0.6) if j < grow else 1.0
        for actor in front:
            actor.SetPosition(0, 0, z)
        t_axis.SetScale(1, 1, max(z, 1e-6))
        for tick, actors in t_ticks:
            for actor in actors:
                actor.SetVisibility(bool(tick <= t[k] + 1e-9))
        t_title.SetVisibility(bool(t[k] >= 25))
        if j < grow:
            az, el, r = u * end_view["az"], u * end_view["el"], 6.4 + u * (end_view["r"] - 6.4)
            focus = np.array([BOX[0] / 2, 0, (1 - u) * z + u * z / 2])
        else:
            o = ease((j - grow - hold) / orbit)
            az, el, r, focus = end_view["az"] + 360 * o, end_view["el"], end_view["r"], centre
        a, e = np.radians(az), np.radians(el)
        offset = r * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        plotter.camera.focal_point = tuple(focus)
        plotter.camera.position = tuple(focus + offset)
        plotter.camera.up = (0, 1, 0)
        plotter.camera.view_angle = 30
        plotter.camera.clipping_range = (0.1, 100)

    if still is not None:
        set_frame(still)
        png = out.rsplit(".", 1)[0] + f"_still{still}.png"
        plotter.screenshot(png)
        print(png)
        return

    plotter.open_movie(out, framerate=FPS, quality=9)
    total_frames = grow + hold + orbit
    for j in range(total_frames):
        set_frame(j)
        plotter.write_frame()
        if j % 60 == 0:
            print(f"frame {j} of {total_frames}", flush=True)
    plotter.close()
    print(out)


if __name__ == "__main__":
    main()
