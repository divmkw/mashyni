#!/usr/bin/env python3
"""Assemble verified native Meshyni checkpoints. No scaling, looping, interpolation, network, or automatic music."""
import argparse
import fractions
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
import zlib


def ensure(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path, limit):
    ensure(path.is_file() and not path.is_symlink() and path.stat().st_size <= limit, f"invalid metadata: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate(root):
    config = load(root / "sequence.json", 16 << 20)
    n, w, h, fps = (config[k] for k in ("frame_count", "native_width", "native_height", "fps"))
    ensure(all(type(x) is int for x in (n, w, h, fps)) and 1 <= n <= 14400 and 1 <= fps <= 120 and 1 <= w <= 2048 and 1 <= h <= 2048 and w*h <= 2097152, "unbounded timeline")
    ensure(config['schema'] == 'meshyni-sequence-1' and config['upscaled'] is False and len(config['frames']) == n, "not a native sequence")
    header = f"P6\n{w} {h}\n255\n".encode()
    previous = None
    for i, spec in enumerate(config['frames']):
        stem = f"f{i:06d}"
        side = load(root / (stem + ".json"), 1 << 20)
        m = side['spec']; path = root / (stem + ".ppm")
        ensure(m == {'frame':i,'pts':i,'time_base_num':1,'time_base_den':fps,'native_width':w,'native_height':h,'file':path.name,'upscaled':False,'backend':config['backend'],'spp':config['spp'],'denoiser':config['denoiser'],'input':spec}, f"frame {i} metadata mismatch")
        ensure(path.is_file() and not path.is_symlink() and path.stat().st_size == len(header)+w*h*3, f"frame {i} missing or wrong length")
        frame = path.read_bytes(); ensure(frame.startswith(header), f"frame {i} changed dimensions")
        crc = f"{zlib.crc32(frame):08x}"; equal = previous == crc
        ensure(side['output_crc32'] == crc and type(spec['hold']) is bool and equal == spec['hold'] and bool(side['identical_previous']) == equal, f"frame {i} damaged or undeclared hold")
        previous = crc
    ensure(not (root / f'f{n:06d}.ppm').exists(), 'extra contiguous frame beyond declared timeline')
    return n, w, h, fps, header


def probe(binary, p):
    return json.loads(sp.check_output([binary,'-v','error','-protocol_whitelist','file,pipe','-show_streams','-show_format','-of','json',str(p)]))


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('sequence',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--voice',type=Path,help='optional trusted local VO; duration must agree within one frame')
    a.add_argument('--delivery',choices=('lossless','mp4'),default='lossless',help='lossless FFV1/Matroska (default); MP4 is explicitly lossy H.264 4:2:0 CRF 15')
    args=a.parse_args(); r=args.sequence.resolve(strict=True); dst=args.out.absolute()
    ensure(dst.suffix.lower()==('.mkv' if args.delivery=='lossless' else '.mp4'), 'wrong extension for requested preset'); ensure(not os.path.lexists(dst) and dst.parent.is_dir(), 'output exists or unknown parent')
    ff=shutil.which('ffmpeg');fp=shutil.which('ffprobe');ensure(ff and fp,'optional ffmpeg and ffprobe required')
    fd=os.open(r,os.O_DIRECTORY);fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
    try:
        n,w,h,fps,header=validate(r); duration=n/fps
        codecs=['-c:v','ffv1','-level','3','-pix_fmt','bgr0'] if args.delivery=='lossless' else ['-c:v','libx264','-crf','15','-preset','medium','-pix_fmt','yuv420p']
        ensure(args.delivery=='lossless' or (w%2==0 and h%2==0),'4:2:0 requires even native dimensions; refusing to resize')
        inputs=['-threads','1','-protocol_whitelist','file,pipe','-f','image2','-framerate',str(fps),'-start_number','0','-i',str(r/'f%06d.ppm')]; maps=['-map','0:v:0'];audio=['-an']
        if args.voice:
            v=args.voice.resolve(strict=True); ensure(v.is_file(),'invalid local voice file')
            report=probe(fp,v); tracks=[s for s in report['streams'] if s['codec_type']=='audio'];ensure(len(tracks)==1,'voice file requires exactly one audio stream'); measured=float(tracks[0].get('duration',report['format'].get('duration','nan')));ensure(abs(measured-duration)<=1/fps+0.001,'VO duration differs by over one frame; edit timing explicitly first')
            inputs+=['-threads','1','-protocol_whitelist','file,pipe','-i',str(v)];maps+=['-map','1:a:0'];audio=['-c:a','flac' if args.delivery=='lossless' else 'aac'];
        with tempfile.TemporaryDirectory(prefix='.meshyni-encode-', dir=dst.parent) as tmp:
            path=Path(tmp)/('out'+dst.suffix);sp.run([ff,'-nostdin','-hide_banner','-v','error','-xerror','-filter_threads','1',*inputs,*maps,'-fps_mode','passthrough',*codecs,'-threads','2',*audio,str(path)],check=True)
            info=probe(fp,path);stream=next(s for s in info['streams'] if s['codec_type']=='video');ensure((stream['width'],stream['height'])==(w,h) and fractions.Fraction(stream['avg_frame_rate'])==fps,'encoder changed native geometry/rate')
            if args.voice: ensure(any(s['codec_type']=='audio' for s in info['streams']) and abs(float(info['format']['duration'])-duration)<=1/fps+0.05,'muxed voice timing mismatch')
            decode = [ff,'-nostdin','-v','error','-xerror','-threads','1','-filter_threads','1','-i',str(path),'-map','0:v:0','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1']
            proc=sp.Popen(decode, stdout=sp.PIPE); size=w*h*3
            try:
                for i in range(n):
                    pixels=proc.stdout.read(size);ensure(len(pixels)==size,'decoded sequence ended early')
                    if args.delivery=='lossless': ensure(pixels==(r/f'f{i:06d}.ppm').read_bytes()[len(header):],f'lossless RGB mismatch at frame {i}')
                ensure(not proc.stdout.read(1),'undeclared additional frames');ensure(proc.wait()==0,'decoder reported errors')
            finally:
                proc.stdout.close()
                if proc.poll() is None: proc.kill(); proc.wait()
            # Atomic create without overwriting an existing movie, even on a competing export.
            os.link(path,dst)
        print(json.dumps({'native':[w,h],'timeline_frames_checked':n,'fps':fps,'duration_s':duration,'decoded_frames':n,'native_rgb_exact':args.delivery=='lossless','voice_muxed':bool(args.voice),'output':str(dst)}))
    finally: os.close(fd)

if __name__=='__main__':
    try: main()
    except (ValueError,KeyError,TypeError,OSError,sp.SubprocessError) as exc: sys.exit(f'sequence encode: {exc}')
