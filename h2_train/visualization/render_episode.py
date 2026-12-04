"""Render synchronized camera/kinematic/tactile replay without connecting to hardware.

Run with ../.venv-viz/bin/python. The default channel layout is explicitly provisional;
--mapping accepts a validated JSON with left/right dictionaries of finger -> channel.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / 'assets'
HAND_ROOT = ROOT / 'Humanoid_VR_Teleop/xr_teleoperate/assets/sharpa_hand'
FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']
BG = (9, 16, 27)
PANEL = (15, 25, 39)
TEXT = (231, 239, 247)
MUTED = (140, 164, 186)
CYAN = (105, 217, 229)
ORANGE = (255, 161, 86)
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'


def font(n, bold=False):
    return ImageFont.truetype(BOLD_PATH if bold else FONT_PATH, n, index=2)


def origin(el):
    out = np.eye(4)
    if el is not None:
        out[:3, 3] = np.fromstring(el.get('xyz', '0 0 0'), sep=' ')
        out[:3, :3] = Rotation.from_euler('xyz', np.fromstring(el.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return out


def thermal(v):
    """Pale cold surface -> amber -> orange -> deep red, fixed across the episode."""
    stops = np.array([0, .08, .23, .50, .78, 1.0])
    colors = np.array([[102, 180, 201], [255, 226, 161], [255, 187, 74],
                       [255, 103, 37], [230, 41, 44], [160, 8, 42]])
    v = np.clip(v, 0, 1)
    return np.stack([np.interp(v, stops, colors[:, i]) for i in range(3)], axis=-1).astype(np.uint8)


def load_data(episode, output):
    frames = json.loads((episode / 'data.json').read_text())['data']
    meta = json.loads((episode / 'meta.json').read_text())
    cache = output / 'tactile_cache.npz'
    if cache.exists():
        with np.load(cache) as z:
            forces, maps, valid = z['forces'], z['maps'], z['valid']
    else:
        forces = np.full((len(frames), 10), np.nan, np.float32)
        maps = np.zeros((len(frames), 10, 30, 30), np.float16)
        valid = np.zeros((len(frames), 10), bool)
        for i, frame in enumerate(frames):
            f = frame.get('tactile_file')
            if f and (episode / f).exists():
                with np.load(episode / f) as z:
                    for j in range(10):
                        side, ch = ('left', j + 5) if j < 5 else ('right', j - 5)
                        key = f'{side}_ch{ch}'
                        if key + '_f6' in z:
                            forces[i, j] = np.linalg.norm(z[key + '_f6'].reshape(-1)[:3])
                        if key + '_dist_force' in z:
                            arr = np.linalg.norm(z[key + '_dist_force'].astype(np.float32), axis=-1)
                            maps[i, j] = cv2.resize(arr, (30, 30), interpolation=cv2.INTER_AREA)
                            valid[i, j] = True
            if i % 250 == 0:
                print(f'tactile {i}/{len(frames)}', flush=True)
        np.savez_compressed(cache, forces=forces, maps=maps, valid=valid)
    # Small spatial/temporal smoothing (sigma = one raw frame, about 33 ms).
    maps = gaussian_filter(maps.astype(np.float32), sigma=(.8, 0, .65, .65))
    q = {s: np.array([f['states'][s + '_ee']['qpos'] for f in frames]) for s in ['left', 'right']}
    times = np.array([f['t'] for f in frames]); times -= times[0]
    return frames, meta, q, times, forces, maps, valid


class Hand:
    def __init__(self, plotter, side):
        self.side = side
        self.p = plotter
        self.actors = []
        self.heat = []
        self.joints = []
        self.names = yaml.safe_load((HAND_ROOT / 'sharpa_hand.yml').read_text())[side]['target_joint_names']
        tree = ET.parse(HAND_ROOT / f'{side}_sharpa_wave/{side}_sharpa_wave.urdf').getroot()
        for j in tree.findall('joint'):
            name = j.get('name')
            axis = j.find('axis')
            self.joints.append((name, j.find('parent').get('link'), j.find('child').get('link'),
                                origin(j.find('origin')), np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.zeros(3)))
        for link in tree.findall('link'):
            name = link.get('name')
            for vis in link.findall('visual'):
                mesh = vis.find('geometry/mesh')
                if mesh is None:
                    continue
                fn = mesh.get('filename').replace('package://', '')
                m = pv.read(HAND_ROOT / fn)
                if m.n_cells > 9000:
                    m = m.decimate(.48)
                m = m.compute_normals(point_normals=True, cell_normals=False)
                m.points *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                actor = plotter.add_mesh(m, color='#a5d3e4', opacity=.20 if 'elastomer' not in name else .08,
                                        smooth_shading=True, ambient=.28, diffuse=.6, specular=.75,
                                        specular_power=48, show_scalar_bar=False)
                self.actors.append((name, origin(vis.find('origin')), actor))

        for finger in FINGERS:
            typ = 'TH' if finger == 'thumb' else '4F'
            pts = np.load(ASSETS / f'tactileSensor_map_{typ}_point.npy')
            # Sensor assets are in millimetres; sample bin centres of the recorded force grid.
            pts = pts[4::8, 4::8].astype(float) / 1000
            ok = np.linalg.norm(pts, axis=-1) > .00001
            faces = []
            for y in range(29):
                for x in range(29):
                    ids = [y * 30 + x, y * 30 + x + 1, (y + 1) * 30 + x + 1, (y + 1) * 30 + x]
                    if ok[y:y+2, x:x+2].all() and np.max(np.linalg.norm(pts[y:y+2,x:x+2] - pts[y,x],axis=-1)) < .008:
                        faces.extend([4, *ids])
            mesh = pv.PolyData(pts.reshape(-1, 3), faces=np.array(faces))
            mesh['heat'] = np.tile(np.array([102, 180, 201, 15], np.uint8), (900, 1))
            actor = plotter.add_mesh(mesh, scalars='heat', rgb=True, smooth_shading=False,
                                    ambient=1, diffuse=0, show_scalar_bar=False)
            self.heat.append((f'{side}_{finger}_elastomer', mesh, actor))

    def update(self, q, maps, valid, scale):
        angles = dict(zip(self.names, q))
        transforms = {f'{self.side}_hand_C_MC': np.eye(4)}
        for name, parent, child, org, axis in self.joints:
            rot = np.eye(4)
            if name in angles:
                rot[:3, :3] = Rotation.from_rotvec(axis * angles[name]).as_matrix()
            transforms[child] = transforms[parent] @ org @ rot
        for link, org, actor in self.actors:
            actor.user_matrix = transforms[link] @ org
        for i, (link, mesh, actor) in enumerate(self.heat):
            v = np.clip(maps[i].reshape(-1) / scale, 0, 1)
            rgba = np.column_stack([thermal(v), (12 + 243 * np.clip(v / .18, 0, 1)).astype(np.uint8)])
            if not valid[i]:
                rgba[:, 3] = 0
            mesh['heat'][:] = rgba
            mesh.GetPointData().GetArray('heat').Modified()
            actor.user_matrix = transforms[link]


class HandScene:
    def __init__(self):
        self.p = pv.Plotter(off_screen=True, window_size=(980, 600), shape=(1, 2), border=False)
        self.p.set_background(PANEL)
        self.p.ren_win.SetMultiSamples(0)
        self.hands = []
        for i, side in enumerate(['left', 'right']):
            self.p.subplot(0, i)
            self.p.set_background(np.array(PANEL) / 255)
            self.p.enable_depth_peeling(number_of_peels=8, occlusion_ratio=.0)
            self.hands.append(Hand(self.p, side))
            offset = -.026 if side == 'left' else .026
            self.p.camera_position = [(0.43, offset + (.23 if side == 'left' else -.23), .25), (0, offset, .107), (0, 0, 1)]
            self.p.camera.parallel_projection = True
            self.p.camera.parallel_scale = .138
        self.p.render()

    def frame(self, qs, maps, valid, scale):
        for i, hand in enumerate(self.hands):
            hand.update(qs[hand.side], maps[i*5:i*5+5], valid[i*5:i*5+5], scale)
        self.p.render()
        return self.p.screenshot(return_img=True)


def paste_fit(canvas, image, box):
    x, y, w, h = box
    im = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    scale = min(w / im.width, h / im.height)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
    canvas.paste(im, (x+(w-im.width)//2, y+(h-im.height)//2))


def stamp(t):
    return f'{int(t)//60:02d}:{t%60:05.2f}'


class Layout:
    def __init__(self, duration, meta, mapping, verified):
        self.duration, self.mapping, self.verified = duration, mapping, verified
        self.base = Image.new('RGB', (1920, 1080), BG)
        d = ImageDraw.Draw(self.base)
        d.text((32, 22), 'H2 × SHARPA   /   VISUO-TACTILE REPLAY', font=font(19,True), fill=CYAN)
        d.text((30, 55), 'Motion & Touch', font=font(43,True), fill=TEXT)
        d.text((410, 77), 'Episode 04  /  Three camera views + measured hand motion', font=font(22), fill=MUTED)
        d.rounded_rectangle((32, 134, 862, 981), radius=18, fill=PANEL)
        d.rounded_rectangle((886, 134, 1888, 981), radius=18, fill=PANEL)
        d.text((52, 149), '01  HEAD CAMERA', font=font(22,True), fill=TEXT)
        d.text((655, 154), 'Left eye / Full frame', font=font(16), fill=MUTED)
        d.text((52, 669), '02  LEFT WRIST CAMERA', font=font(21,True), fill=TEXT)
        d.text((466, 669), '03  RIGHT WRIST CAMERA', font=font(21,True), fill=TEXT)
        d.text((908, 149), 'TRANSLUCENT HANDS / TACTILE HEATMAP', font=font(23,True), fill=TEXT)
        d.text((1660, 154), 'Measured joint angles', font=font(17), fill=MUTED)
        d.text((1100, 194), 'LEFT HAND', font=font(23,True), fill=CYAN)
        d.text((1595, 194), 'RIGHT HAND', font=font(23,True), fill=CYAN)
        d.line((908, 824, 1866, 824), fill=(40, 57, 73), width=1)
        d.text((908, 841), 'FINGERTIP FORCE', font=font(18,True), fill=TEXT)
        d.text((1090, 844), '|F| / N  ·  Raw, not tared', font=font(16), fill=MUTED)
        d.text((1404, 841), 'FINGERTIP FORCE', font=font(18,True), fill=TEXT)
        d.text((1586, 844), '|F| / N  ·  Raw, not tared', font=font(16), fill=MUTED)
        gradient = np.tile(thermal(np.linspace(0, 1, 220)), (12, 1, 1))
        self.base.paste(Image.fromarray(gradient), (1634, 1008))
        d.text((1135, 997), 'Tactile intensity / Fixed relative scale', font=font(18), fill=MUTED)
        d.text((1590, 999), 'Low', font=font(17), fill=MUTED)
        d.text((1861, 999), 'High', font=font(17), fill=MUTED)
        d.text((32, 1043), '2026.11.27   /   EPISODE 0004   /   30 FPS   /   1× REAL-TIME PLAYBACK', font=font(16), fill=MUTED)
        d.text((1280, 1043), 'Heatmap shows recorded fingertip tactile data only', font=font(16), fill=MUTED)

    def frame(self, scene, cams, t, force):
        im = self.base.copy()
        paste_fit(im, cams[0], (48, 190, 798, 449))
        paste_fit(im, cams[1], (48, 707, 386, 257))
        paste_fit(im, cams[2], (460, 707, 386, 257))
        im.paste(Image.fromarray(scene), (897, 222))
        d = ImageDraw.Draw(im)
        d.text((1502, 62), stamp(t), font=font(35,True), fill=TEXT)
        d.text((1695, 77), '/ ' + stamp(self.duration), font=font(23), fill=MUTED)
        for side_i, side in enumerate(['left','right']):
            for j, finger in enumerate(FINGERS):
                x = 910 + side_i * 496 + j * 96
                ch = self.mapping[side][finger]
                f = force[side_i*5+j]
                col = tuple(thermal(min(float(f)/12,1))) if np.isfinite(f) else MUTED
                d.text((x, 877), f'CH {ch}', font=font(16), fill=MUTED)
                d.text((x, 900), f'{f:.1f}' if np.isfinite(f) else 'N/A', font=font(25,True), fill=col)
                d.rounded_rectangle((x, 941, x+77, 948), radius=3, fill=(40,56,73))
                if np.isfinite(f) and f>0:
                    d.rounded_rectangle((x,941,x+max(2,77*min(f/12,1)),948),radius=3,fill=col)
        d.rectangle((32, 1031, 1888, 1034), fill=(34, 50, 66))
        d.rectangle((32, 1031, 32+1856*min(t/self.duration,1), 1034), fill=CYAN)
        return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episode', type=Path, default=Path('/media/quanlong/thinkplus/h2_data/bottle_bowl_r0/episode_0004'))
    ap.add_argument('--output', type=Path, default=ROOT/'outputs/episode_0004')
    ap.add_argument('--mapping', type=Path)
    ap.add_argument('--preview', type=float, nargs='*')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    frames, meta, qs, times, forces, maps, valid = load_data(args.episode, args.output)
    mapping = {s:dict(zip(FINGERS,range(5,10) if s=='left' else range(5))) for s in ['left','right']}
    verified=False
    if args.mapping:
        m=json.loads(args.mapping.read_text());mapping=m['mapping'];verified=m.get('verified',False)
    indices = [mapping[s][f] - (5 if s=='left' else 0) + (0 if s=='left' else 5) for s in ['left','right'] for f in FINGERS]
    forces, maps, valid = forces[:,indices], maps[:,indices], valid[:,indices]
    scale = max(20.,float(np.percentile(maps[maps>3],97.5)))
    print('heat scale',scale,'force maxima',np.nanmax(forces,axis=0),flush=True)
    duration = meta['duration_s']
    scene=HandScene(); layout=Layout(duration,meta,mapping,verified)
    def frame_at(t):
        i=int(np.clip(np.searchsorted(times,t),0,len(times)-1))
        if i>0 and t-times[i-1]<times[i]-t:i-=1
        hand=scene.frame({s:qs[s][i] for s in qs},maps[i],valid[i],scale)
        cams=[cv2.imread(str(args.episode/frames[i]['colors'][f'color_{c}'])) for c in [0,2,3]]
        if any(c is None for c in cams):raise RuntimeError(f'Missing camera frame {i}')
        return layout.frame(hand,cams,t,forces[i])
    if args.preview is not None:
        for t in args.preview:
            Image.fromarray(frame_at(t)).save(args.output/f'preview_{t:05.1f}.png')
            print('preview',t,flush=True)
    else:
        fps=30; count=math.ceil(duration*fps)
        if args.limit:count=min(count,args.limit)
        target=args.output/('episode_0004_visuotactile_en.mp4' if not args.limit else 'preview_motion.mp4')
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
        cmd=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
             '-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
        start=time.time()
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for n in range(count):
                proc.stdin.write(frame_at(n/fps).tobytes())
                if n%60==0:print(f'render {n}/{count} elapsed {time.time()-start:.1f}s',flush=True)
            proc.stdin.close();proc.wait()
            if proc.returncode:raise RuntimeError('ffmpeg failed')
        print(target,flush=True)
    manifest={'episode':str(args.episode),'num_source_frames':len(frames),'source_duration_s':duration,
              'mapping':mapping,'mapping_verified':verified,'mapping_source':'Sharpa official ROS example (candidate, not hardware verified)',
              'kinematics':'Recorded states.left_ee/right_ee.qpos; actual 22 DoF Sharpa URDF; fixed palm viewpoint',
              'heat':'Norm of recorded DIST_FORCE vector at each taxel, rendered on official sensor point coordinates',
              'heat_scale':scale,'heat_scale_units':'relative SDK units, not calibrated pressure',
              'force_bars':'sqrt(Fx^2+Fy^2+Fz^2) in N from raw F6; no tare; not a net hand force',
              'smoothing':'0.8 source frames in time, 0.65 grid cells in space',
              'timing':'Nearest control-loop t to uniform 30 FPS; camera capture timestamps unavailable',
              'sources':['https://github.com/sharpa-robotics/sharpa-tactile-sensor-assets',
                         'https://github.com/sharpa-robotics/sharpa-urdf-usd-xml',
                         'https://github.com/sharpa-robotics/sharpa-manus-sdk/blob/main/retargeting_alg_release_V4.0/include/SharpaWaveSDK_4.6.6/sample/ROS/wave_ros_server.py']}
    (args.output/'render_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    scene.p.close()


if __name__=='__main__':main()
