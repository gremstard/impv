#!/usr/bin/env python3
"""impv - preview an image or video in the terminal as a grid of colored 1px-tall blocks."""

import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image

BLOCK = "█"
HALF_BLOCK = "▀"

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif", ".flv", ".wmv",
}


def get_terminal_size():
    size = shutil.get_terminal_size(fallback=(80, 24))
    return size.columns, size.lines


def supports_truecolor():
    # Apple's Terminal.app does not reliably support 24-bit "38;2;r;g;bm"
    # sequences (it can misparse them as separate legacy SGR codes, which
    # shows up as garish, uncorrelated ANSI colors). COLORTERM is how
    # capable terminals (iTerm2, kitty, VS Code, tmux w/ passthrough, etc.)
    # advertise real support; Terminal.app never sets it to truecolor/24bit.
    return os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit")


def rgb_to_ansi256(r, g, b):
    # Grayscale ramp (232-255) when r/g/b are close together.
    if abs(r - g) < 10 and abs(g - b) < 10 and abs(r - b) < 10:
        gray = round((r + g + b) / 3)
        if gray < 8:
            return 16
        if gray > 248:
            return 231
        return 232 + round((gray - 8) / 247 * 24)
    # Otherwise the 6x6x6 color cube (16-231).
    r6 = round(r / 255 * 5)
    g6 = round(g / 255 * 5)
    b6 = round(b / 255 * 5)
    return 16 + 36 * r6 + 6 * g6 + b6


def supports_font_resize():
    """Whether this terminal can have its font size changed programmatically
    from the outside. Only Terminal.app is known-scriptable this way (via
    AppleScript); everything else (iTerm2's own scripting model differs
    enough to risk leaving a profile modified, tmux/screen multiplex a
    shared terminal we shouldn't resize out from under other panes, SSH
    sessions control a remote terminal we have no font access to at all,
    etc.) is treated as locked — if we don't know it's safe, leave it
    alone rather than guess."""
    return os.environ.get("TERM_PROGRAM") == "Apple_Terminal"


def shrink_terminal_font(size):
    """Shrink Terminal.app's font size via AppleScript so more blocks fit
    on screen. Setting font size alone keeps the column/row count fixed
    and just shrinks the window instead — so we also restore the window's
    original pixel bounds afterward, which forces Terminal to recompute a
    bigger column/row count for that same window size. Returns
    (cols, rows, original_size) or None."""
    if not supports_font_resize():
        return None
    script = f'''
    tell application "Terminal"
        set win to front window
        set origBounds to bounds of win
        set origSize to font size of win
        set font size of win to {size}
        set bounds of win to origBounds
        delay 0.3
        set nc to number of columns of win
        set nr to number of rows of win
    end tell
    return (nc as string) & "," & (nr as string) & "," & (origSize as string)
    '''
    try:
        result = subprocess.run(
            ["osascript", "-e", script], check=True, capture_output=True, text=True
        )
        cols_str, rows_str, orig_str = result.stdout.strip().split(",")
        return int(cols_str), int(rows_str), float(orig_str)
    except Exception:
        return None


def restore_terminal_font(size):
    """Counterpart to shrink_terminal_font — auto-shrinking should not
    permanently leave the user's terminal font tiny after playback ends,
    unlike the manual --tiny flag (which says so explicitly and expects
    Cmd+0 by hand)."""
    if not supports_font_resize():
        return
    script = f'''
    tell application "Terminal"
        set win to front window
        set origBounds to bounds of win
        set font size of win to {size}
        set bounds of win to origBounds
    end tell
    '''
    try:
        subprocess.run(["osascript", "-e", script], check=True, capture_output=True, text=True)
    except Exception:
        pass


def fit_dims(src_w, src_h, cols, rows):
    """Shared aspect-ratio math for both the still-image and video paths.
    Terminal character cells are roughly twice as tall as wide, so we
    sample two source rows per output line to keep the aspect ratio
    honest (scale is computed against rows * 2)."""
    scale = min(cols / src_w, (rows * 2) / src_h)
    out_w = max(1, int(src_w * scale))
    out_h = max(1, int(src_h * scale / 2))
    return out_w, out_h


def frame_to_lines(pixels, out_w, out_h, use_truecolor):
    """pixels: a (out_h, out_w, 3) uint8 numpy array, or anything indexable
    the same way (PIL's .load() pixel accessor works too). Only emits a new
    escape code when the color actually changes along a row — for video
    this is the difference between a smooth frame rate and a stutter, since
    a busy frame can otherwise mean tens of thousands of escape codes."""
    lines = []
    for y in range(out_h):
        row = pixels[y]
        changed = np.ones(out_w, dtype=bool)
        if out_w > 1:
            changed[1:] = np.any(row[1:] != row[:-1], axis=1)

        parts = []
        for x in range(out_w):
            if changed[x]:
                r, g, b = (int(v) for v in row[x])
                if use_truecolor:
                    parts.append(f"\x1b[38;2;{r};{g};{b}m")
                else:
                    parts.append(f"\x1b[38;5;{rgb_to_ansi256(r, g, b)}m")
            parts.append(BLOCK)
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return lines


def frame_to_lines_half(pixels, out_w, out_h_chars, use_truecolor):
    """Like frame_to_lines, but pixels is (out_h_chars*2, out_w, 3) — every
    sampled source row contributes its own color instead of every other row
    getting discarded. Each character cell renders two real source pixels
    stacked vertically: fg = top pixel's color, bg = bottom pixel's color,
    glyph = ▀ (upper-half block), so the bottom half of the cell shows as
    the background color. This needs no more terminal cells than the
    single-block mode — it just stops throwing away half the samples."""
    lines = []
    pixel_rows = pixels.shape[0]
    for cy in range(out_h_chars):
        top = pixels[cy * 2]
        bot_idx = cy * 2 + 1
        bottom = pixels[bot_idx] if bot_idx < pixel_rows else top

        changed = np.ones(out_w, dtype=bool)
        if out_w > 1:
            top_changed = np.any(top[1:] != top[:-1], axis=1)
            bot_changed = np.any(bottom[1:] != bottom[:-1], axis=1)
            changed[1:] = top_changed | bot_changed

        parts = []
        for x in range(out_w):
            if changed[x]:
                tr, tg, tb = (int(v) for v in top[x])
                br, bg, bb = (int(v) for v in bottom[x])
                if use_truecolor:
                    parts.append(f"\x1b[38;2;{tr};{tg};{tb}m\x1b[48;2;{br};{bg};{bb}m")
                else:
                    parts.append(
                        f"\x1b[38;5;{rgb_to_ansi256(tr, tg, tb)}m"
                        f"\x1b[48;5;{rgb_to_ansi256(br, bg, bb)}m"
                    )
            parts.append(HALF_BLOCK)
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return lines


def render(path, max_cols=None, max_rows=None, native=False, truecolor=None):
    img = Image.open(path)
    img = img.convert("RGB")
    src_w, src_h = img.size

    # Auto-upgrade: on a terminal we know we can safely shrink the font on
    # (see supports_font_resize), pack more cells on screen and stop
    # discarding every other sampled row via the half-block technique.
    # Skipped entirely if the caller already pinned specific dimensions —
    # that's an explicit choice we shouldn't override.
    half_block = False
    orig_font_size = None
    if not native and max_cols is None and max_rows is None and supports_font_resize():
        shrunk = shrink_terminal_font(1)
        if shrunk:
            max_cols, max_rows, orig_font_size = shrunk
            half_block = True

    try:
        if native:
            # No scaling at all: every block is exactly one image pixel,
            # 1:1, even if that runs off the edge of the terminal.
            out_w, out_h = src_w, src_h // 2
        else:
            term_cols, term_lines = get_terminal_size()
            cols = max_cols or term_cols
            # Leave a line of headroom so the prompt doesn't force a scroll.
            rows = max_rows or max(term_lines - 1, 1)
            out_w, out_h = fit_dims(src_w, src_h, cols, rows)

        pixel_h = out_h * 2 if half_block else out_h
        # NEAREST (not LANCZOS/BOX) so every block is exactly one sampled
        # source pixel, never a blend of neighbors — blending is what
        # caused the rainbow-ish ringing artifacts.
        resized = img.resize((out_w, pixel_h), Image.NEAREST)
        pixels = np.asarray(resized)
        use_truecolor = supports_truecolor() if truecolor is None else truecolor
        if half_block:
            lines = frame_to_lines_half(pixels, out_w, out_h, use_truecolor)
        else:
            lines = frame_to_lines(pixels, out_w, out_h, use_truecolor)
        sys.stdout.write("\n".join(lines) + "\n")
    finally:
        if orig_font_size is not None:
            restore_terminal_font(orig_font_size)


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------

def is_video_file(path):
    return os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS


def is_url(path):
    return path.startswith("http://") or path.startswith("https://")


def header_args(headers):
    """ffmpeg/ffprobe input option: -headers wants one string, CRLF-joined,
    with a trailing CRLF. Must appear before the -i it applies to."""
    if not headers:
        return []
    blob = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    return ["-headers", blob]


def require_ffmpeg():
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"{' and '.join(missing)} not found — video mode needs both. "
            "Install with: brew install ffmpeg"
        )


def probe_video(path, headers=None):
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet", *header_args(headers), "-print_format", "json",
            "-show_streams", "-select_streams", "v:0", path,
        ],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    # Prefer avg_frame_rate ("30000/1001" style); fall back to r_frame_rate.
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "24/1"
    num, _, den = rate.partition("/")
    src_fps = float(num) / float(den or 1) if float(den or 1) else 24.0
    return width, height, src_fps


def has_audio_stream(path, headers=None):
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet", *header_args(headers), "-print_format", "json",
            "-show_streams", "-select_streams", "a", path,
        ],
        capture_output=True, text=True,
    )
    try:
        return bool(json.loads(result.stdout).get("streams"))
    except Exception:
        return False


CONTROLS_HELP = "[1] play/pause  [2] -5s  [3] +5s  [4] vol-  [5] vol+  [0] quit"

# How far ahead of playback the fetcher is allowed to buffer. ffmpeg runs
# unthrottled (no -re) and a reader thread drains it as fast as data
# arrives into a bounded queue; the render loop is what paces frames to
# real time, so network hiccups (each HLS segment is its own HTTP fetch)
# get absorbed by this buffer instead of stuttering playback directly.
BUFFER_SECONDS = 60


class PlaybackSession:
    """Owns the live ffmpeg (video) + ffplay (audio) pair for one video
    source, plus the frame queue a background thread fills by draining
    ffmpeg's video pipe as fast as it produces data. Can restart the pair in
    place at a new seek offset and/or volume — there's no "adjust in place"
    equivalent for either, so both tear down the current pair and relaunch
    with -ss set to the target position. Pause is cheaper — SIGSTOP/SIGCONT
    on both processes freezes them (and fetching) exactly where they are,
    no restart needed.

    All process (re)creation happens under `lock`, called either from the
    render loop's own thread (for the initial launch) or from the key-reader
    thread (for control keys) — never both at once.
    """

    def __init__(self, path, headers, out_w, out_h, target_fps, frame_bytes, has_audio, volume=100):
        self.path = path
        self.headers = headers
        self.out_w = out_w
        self.out_h = out_h
        self.target_fps = target_fps
        self.frame_bytes = frame_bytes
        self.has_audio = has_audio
        self.volume = volume

        self.lock = threading.Lock()
        self.generation = 0
        self.quit = False
        self.paused = False

        self.video_proc = None
        self.audio_proc = None
        self.tmp_dir = None
        self.frame_queue = None
        self._segment_start = None
        self._pause_started = None

        self._launch(0.0)

    def _launch(self, offset):
        self._teardown_procs()

        cmd = ["ffmpeg", "-y", "-loglevel", "quiet", *header_args(self.headers)]
        if offset > 0:
            cmd += ["-ss", f"{offset:.2f}"]
        cmd += [
            "-i", self.path,
            "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-vf", f"fps={self.target_fps},scale={self.out_w}:{self.out_h}:flags=neighbor",
            "pipe:1",
        ]

        if self.has_audio:
            self.tmp_dir = tempfile.mkdtemp(prefix="impv-")
            fifo_path = os.path.join(self.tmp_dir, "audio.fifo")
            os.mkfifo(fifo_path)
            cmd += ["-map", "0:a", "-f", "wav", "-ar", "44100", "-ac", "2", fifo_path]

            # Opening a FIFO for reading blocks until a writer connects, so
            # start ffplay before ffmpeg.
            self.audio_proc = subprocess.Popen(
                [
                    "ffplay", "-nodisp", "-autoexit", "-volume", str(self.volume),
                    "-loglevel", "quiet", fifo_path,
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        self.video_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self.frame_queue = queue.Queue(maxsize=max(1, int(BUFFER_SECONDS * self.target_fps)))
        threading.Thread(
            target=_pump_frames,
            args=(self.video_proc.stdout, self.frame_bytes, self.frame_queue),
            daemon=True,
        ).start()

        self.offset = offset
        self._segment_start = time.time()
        self._pause_started = None
        self.paused = False
        self.generation += 1

    def _teardown_procs(self):
        for p in (self.video_proc, self.audio_proc):
            if p is None:
                continue
            # SIGTERM is ignored by a stopped (SIGSTOPped) process until it's
            # continued, so make sure it's running before asking it to exit.
            try:
                p.send_signal(signal.SIGCONT)
            except Exception:
                pass
            p.terminate()
        self.video_proc = None
        self.audio_proc = None
        if self.tmp_dir:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            self.tmp_dir = None

    def current_position(self):
        end = self._pause_started if self._pause_started is not None else time.time()
        return self.offset + (end - self._segment_start)

    def toggle_pause(self):
        with self.lock:
            if self.quit:
                return
            if self.paused:
                for p in (self.video_proc, self.audio_proc):
                    if p:
                        p.send_signal(signal.SIGCONT)
                self._segment_start += time.time() - self._pause_started
                self._pause_started = None
                self.paused = False
            else:
                for p in (self.video_proc, self.audio_proc):
                    if p:
                        p.send_signal(signal.SIGSTOP)
                self._pause_started = time.time()
                self.paused = True

    def seek(self, delta_seconds):
        with self.lock:
            if self.quit:
                return
            new_offset = max(0.0, self.current_position() + delta_seconds)
            self._launch(new_offset)

    def adjust_volume(self, delta):
        with self.lock:
            if self.quit or not self.has_audio:
                return
            self.volume = max(0, min(100, self.volume + delta))
            self._launch(max(0.0, self.current_position()))

    def request_quit(self):
        with self.lock:
            self.quit = True
            self._teardown_procs()


def _pump_frames(stdout, frame_bytes, frame_queue):
    """Background thread, one per generation: drains ffmpeg's video pipe as
    fast as data arrives (no fps pacing here — that's the render loop's
    job) and queues up complete frames. Puts a None sentinel on real EOF so
    the consumer can tell "source genuinely ended" apart from "buffer is
    just temporarily empty, network is lagging" — the latter should show a
    buffering indicator and keep waiting, not stop.

    Once frame_queue fills up to its cap, .put() blocks, which backs up
    into blocking the read() below, which leaves ffmpeg blocked writing to
    a full pipe — natural backpressure, no throttling code needed here."""
    buf = b""
    while True:
        try:
            chunk = stdout.read(frame_bytes - len(buf))
        except Exception:
            frame_queue.put(None)
            return
        if not chunk:
            frame_queue.put(None)
            return
        buf += chunk
        if len(buf) < frame_bytes:
            continue
        frame_queue.put(buf)
        buf = b""


def read_keys(session):
    """Background thread: one raw keypress at a time, no Enter required.
    Calls straight into the session (which owns its own locking) rather
    than queuing commands for the render loop to pick up later — a queued
    command could lag behind several frames before being noticed."""
    while True:
        try:
            ch = sys.stdin.read(1)
        except Exception:
            return
        if not ch:
            return
        with session.lock:
            if session.quit:
                return
        if ch == "1":
            session.toggle_pause()
        elif ch == "2":
            session.seek(-5)
        elif ch == "3":
            session.seek(5)
        elif ch == "4":
            session.adjust_volume(-5)
        elif ch == "5":
            session.adjust_volume(5)
        elif ch == "0":
            session.request_quit()
            # Wake up the render loop's blocking read, which is sitting on
            # whatever video_proc existed before request_quit tore it down.
            os.kill(os.getpid(), signal.SIGINT)
            return


def render_video(path, max_cols=None, max_rows=None, truecolor=None, fps=12, headers=None):
    require_ffmpeg()

    src_w, src_h, src_fps = probe_video(path, headers)

    # Auto-upgrade (see render()'s matching comment): only when the caller
    # didn't already pin specific dimensions, and only on a terminal we
    # know is safe to shrink the font on.
    half_block = False
    orig_font_size = None
    if max_cols is None and max_rows is None and supports_font_resize():
        shrunk = shrink_terminal_font(1)
        if shrunk:
            max_cols, max_rows, orig_font_size = shrunk
            half_block = True

    term_cols, term_lines = get_terminal_size()
    cols = max_cols or term_cols
    rows = max_rows or max(term_lines - 1, 1)
    out_w, out_h_chars = fit_dims(src_w, src_h, cols, rows)
    pixel_h = out_h_chars * 2 if half_block else out_h_chars
    target_fps = min(fps, src_fps) if src_fps > 0 else fps
    use_truecolor = supports_truecolor() if truecolor is None else truecolor
    frame_bytes = out_w * pixel_h * 3
    has_audio = has_audio_stream(path, headers)

    interactive = sys.stdin.isatty()
    old_termios = None
    session = None
    hid_cursor = False
    key_thread = None

    try:
        if interactive:
            import termios
            import tty
            old_termios = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            print(CONTROLS_HELP, file=sys.stderr)

        session = PlaybackSession(path, headers, out_w, pixel_h, target_fps, frame_bytes, has_audio)

        if interactive:
            key_thread = threading.Thread(target=read_keys, args=(session,), daemon=True)
            key_thread.start()

        sys.stdout.write("\x1b[?25l\x1b[2J")
        hid_cursor = True
        status_row = out_h_chars + 1
        buffering_shown = False

        def set_buffering(on):
            nonlocal buffering_shown
            if on == buffering_shown:
                return
            buffering_shown = on
            msg = "Buffering..." if on else ""
            sys.stdout.write(f"\x1b[{status_row};1H\x1b[2K{msg}")
            sys.stdout.flush()

        gen = None
        q = None
        launch_offset = 0.0
        frame_index = 0

        while True:
            with session.lock:
                if session.quit:
                    break
                if session.generation != gen:
                    gen = session.generation
                    q = session.frame_queue
                    launch_offset = session.offset
                    frame_index = 0

            # Frame N of this segment is due at launch_offset + N/fps of
            # source time — current_position() freezes while paused, so
            # this wait naturally stalls (not busy-loops) during a pause
            # without any separate pause-check needed.
            target_position = launch_offset + frame_index / target_fps
            while True:
                with session.lock:
                    if session.quit or session.generation != gen:
                        break
                if session.current_position() >= target_position:
                    break
                time.sleep(0.02)

            with session.lock:
                if session.quit:
                    break
                if session.generation != gen:
                    continue

            # `None` is the pump thread's real-EOF sentinel, so it can't
            # also mean "haven't got a chunk yet" — track that separately,
            # or a stall right at end-of-video reads as "still buffering"
            # forever instead of "done" (queue.get on an exhausted queue
            # with no producer left just blocks/times out indefinitely).
            chunk = None
            got = False
            try:
                chunk = q.get(timeout=0.15)
                got = True
            except queue.Empty:
                pass

            if not got:
                set_buffering(True)
                while not got:
                    with session.lock:
                        if session.quit or session.generation != gen:
                            break
                    try:
                        chunk = q.get(timeout=0.2)
                        got = True
                    except queue.Empty:
                        continue
                set_buffering(False)

            with session.lock:
                if session.quit:
                    break
                if session.generation != gen:
                    continue

            if not got:
                # Retry loop above bailed on quit/generation-change without
                # ever obtaining a chunk; the check just above already
                # handled quit (break) — anything else means resync.
                continue

            if chunk is None:
                # Real EOF for this generation — a seek relaunch would have
                # already changed session.generation and looped above
                # instead of ever reaching this point with a stale gen.
                break

            frame = np.frombuffer(chunk, dtype=np.uint8).reshape((pixel_h, out_w, 3))
            if half_block:
                lines = frame_to_lines_half(frame, out_w, out_h_chars, use_truecolor)
            else:
                lines = frame_to_lines(frame, out_w, out_h_chars, use_truecolor)
            sys.stdout.write("\x1b[H" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            frame_index += 1
    except KeyboardInterrupt:
        pass
    finally:
        if session:
            session.request_quit()
        if hid_cursor:
            sys.stdout.write("\x1b[0m\x1b[?25h\n")
        if orig_font_size is not None:
            restore_terminal_font(orig_font_size)
        if old_termios is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_termios)


def main():
    parser = argparse.ArgumentParser(
        prog="impv",
        description="Preview an image or video in the terminal as colored block art.",
    )
    parser.add_argument("path", help="path to an image/video file, or a video URL to stream directly")
    parser.add_argument("-c", "--cols", type=int, help="output width in characters")
    parser.add_argument("-r", "--rows", type=int, help="output height in lines")
    parser.add_argument(
        "-n", "--native", action="store_true",
        help="render at true 1:1 pixel scale, ignoring terminal size (images only)",
    )
    parser.add_argument(
        "--fps", type=int, default=12,
        help="target frames per second for video (default 12; capped at the source's own fps)",
    )
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument(
        "--truecolor", action="store_true",
        help="force 24-bit color (for terminals that support it but don't set COLORTERM)",
    )
    color_group.add_argument(
        "--256", dest="ansi256", action="store_true",
        help="force 256-color mode (use this if colors look wrong/random, e.g. in Terminal.app)",
    )
    parser.add_argument(
        "-t", "--tiny", nargs="?", const=5, type=int, default=None, metavar="PT",
        help="shrink Terminal.app's font to PT points (default 5) for denser output; "
             "press Cmd+0 afterward to restore your normal size. Terminal.app only.",
    )
    parser.add_argument(
        "-H", "--header", action="append", metavar="KEY: VALUE", default=[],
        help="extra HTTP header to send when path is a URL (repeatable) — "
             "e.g. -H 'User-Agent: ...' -H 'Cookie: ...'",
    )
    args = parser.parse_args()

    streaming = is_url(args.path)
    path = args.path if streaming else os.path.expanduser(args.path)
    if not streaming and not os.path.isfile(path):
        print(f"impv: no such file: {args.path}", file=sys.stderr)
        sys.exit(1)

    headers = {}
    for h in args.header:
        key, sep, value = h.partition(":")
        if sep:
            headers[key.strip()] = value.strip()
    truecolor = True if args.truecolor else (False if args.ansi256 else None)
    cols, rows = args.cols, args.rows
    shrunk = False
    if args.tiny is not None:
        dims = shrink_terminal_font(args.tiny)
        if dims is None:
            print(
                "impv: --tiny only works in Terminal.app; zoom out with Cmd+- instead",
                file=sys.stderr,
            )
        else:
            shrunk = True
            cols = cols or dims[0]
            rows = rows or dims[1]
    try:
        if streaming or is_video_file(path):
            if args.native:
                print("impv: --native is ignored for video", file=sys.stderr)
            render_video(path, cols, rows, truecolor, args.fps, headers)
        else:
            render(path, cols, rows, args.native, truecolor)
    except Exception as e:
        print(f"impv: {e}", file=sys.stderr)
        sys.exit(1)
    if shrunk:
        print("(press Cmd+0 to restore your normal Terminal font size)", file=sys.stderr)


if __name__ == "__main__":
    main()
