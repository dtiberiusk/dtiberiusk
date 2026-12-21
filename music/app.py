"""
Music upload service for dtiberiusk.com

The upload page (music/upload/index.html) uses three endpoints:

  POST /music/api/upload            one song per request
    file    (required)  an .mp3, up to 100 MB (Cloudflare's own limit per request is 100 MB)
    artist  (required)  folder name under /mnt/media/Music
    album   (optional)  folder inside the artist folder; blank = loose song in the artist folder
    title   (optional)  song name to save it as; blank = the file's own name
    ->  {"ok": true, "path": "Artist/Album/song.mp3"}   or   {"ok": false, "error": "..."}

  POST /music/api/youtube           start saving a YouTube video's audio as an mp3
    url     (required)  a youtube.com / youtu.be / music.youtube.com link to ONE video
    artist, album, title  same as above (blank title = the video's title)
    dest    (optional)  "library" (default): save into the music folder
                        "device": don't touch the library; keep the mp3 for an hour so the browser can
                                  download it from the address below (artist and album are optional)
    ->  {"ok": true, "job": "<id>"}
    The download runs in the background on the server (yt-dlp + ffmpeg), so the page polls:

  GET  /music/api/youtube/<id>
    ->  {"ok": true, "state": "queued" | "downloading" | "converting" | "done" | "error",
         "percent": 0-100, "title": "...", "path": "Artist/Album/Title.mp3", "error": "...",
         "file": "/music/api/youtube/<id>/file"  (device downloads only, once done)}

  GET  /music/api/youtube/<id>/file  ->  the mp3, as a download (device downloads only)

  If an artist or album folder already exists with different capitals ("the beatles" vs "The Beatles"),
  the existing folder is used, so the player doesn't show the same artist twice.
  A song that is already there is never overwritten.

Needs on the server for YouTube: yt-dlp (official binary in /usr/local/bin), deno, ffmpeg.
It only listens on 127.0.0.1:5001. Caddy puts the /music password in front of it.
"""
import glob
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import uuid
from urllib.parse import urlparse

from flask import Flask, jsonify, request, send_file

MUSIC_ROOT = os.environ.get("MUSIC_ROOT", "/mnt/media/Music")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024          # 100 MB

BAD_CHARS = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*]')           # not allowed in Windows/SMB names
RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.I)


def fail(message, code=400):
    return jsonify(ok=False, error=message), code


@app.errorhandler(413)
def too_big(_):
    return fail("That file is larger than 100 MB.", 413)


def clean_name(value, limit=120):
    """Make a typed name safe to use as one folder or file name. Returns "" if nothing usable is left."""
    value = unicodedata.normalize("NFC", value or "")
    value = BAD_CHARS.sub("_", value)
    value = re.sub(r"\s+", " ", value).strip()
    value = value.strip(". ")                                    # no "..", no hidden or trailing-dot names
    value = value[:limit].rstrip(". ")
    if RESERVED.match(value):
        value = "_" + value
    return value


def existing_or_new(parent, name):
    """Use a folder that already exists with the same name in different capitals, if there is one."""
    try:
        for entry in os.scandir(parent):
            if entry.is_dir() and entry.name.casefold() == name.casefold():
                return entry.name
    except FileNotFoundError:
        pass
    return name


def looks_like_mp3(head):
    if head[:3] == b"ID3":
        return True
    return len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0   # MPEG frame sync


class SaveError(Exception):
    def __init__(self, message, code=400):
        super().__init__(message)
        self.code = code


def open_new_song(artist, album, song):
    """Create Artist[/Album]/song.mp3 for writing, never overwriting. Returns (file, path, shown name)."""
    root = os.path.realpath(MUSIC_ROOT)
    if not os.path.isdir(root):
        raise SaveError("The music drive isn't available right now.", 503)

    artist = existing_or_new(root, artist)
    folder = os.path.join(root, artist)
    rel = [artist]
    if album:
        album = existing_or_new(folder, album)
        folder = os.path.join(folder, album)
        rel.append(album)

    target = os.path.realpath(os.path.join(folder, song + ".mp3"))
    if os.path.commonpath([root, target]) != root:               # belt and braces: stay inside the music folder
        raise SaveError("Bad name.")
    rel.append(song + ".mp3")
    shown = "/".join(rel)

    try:
        os.makedirs(folder, exist_ok=True)
        return open(target, "xb"), target, shown                 # "x": fails if the song is already there
    except FileExistsError:
        raise SaveError(f"{shown} is already in the library.", 409)
    except OSError as e:
        raise SaveError(f"Couldn't save to the music drive ({e.strerror}).", 500)


def remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


# ---------------------------------------------------------------- uploads

@app.post("/music/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return fail("No file was sent.")

    artist = clean_name(request.form.get("artist", ""))
    if not artist:
        return fail("Type an artist name.")
    album = clean_name(request.form.get("album", ""))

    base, ext = os.path.splitext(os.path.basename(f.filename.replace("\\", "/")))
    if ext.lower() != ".mp3":
        return fail("Only .mp3 files can be uploaded.")
    song = clean_name(request.form.get("title", ""), 150) or clean_name(base, 150)
    if not song:
        return fail("That file name has no usable characters.")

    head = f.stream.read(4)
    if not looks_like_mp3(head):
        return fail(f"{f.filename} doesn't look like an mp3.")

    try:
        out, target, shown = open_new_song(artist, album, song)
    except SaveError as e:
        return fail(str(e), e.code)

    try:
        with out:
            out.write(head)
            while chunk := f.stream.read(1024 * 1024):
                out.write(chunk)
    except Exception:
        remove_quietly(target)                                   # don't leave half a song behind
        return fail("The upload was cut off. Try again.", 500)

    return jsonify(ok=True, path=shown)


# ---------------------------------------------------------------- YouTube

YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
YT_ID = re.compile(r"^[\w-]{11}$")
MAX_MINUTES = 120                                                # skip anything longer (mixes, livestream VODs)
PROGRESS = re.compile(r"^PROGRESS (\d+)/(\d+|NA)")

jobs = {}                                                        # id -> dict, kept in memory for an hour
DOWNLOADS = os.path.join(tempfile.gettempdir(), "musicapp-downloads")   # mp3s waiting to go to a device
JOB_HOURS = 1
shutil.rmtree(DOWNLOADS, ignore_errors=True)                     # leftovers from before a restart
os.makedirs(DOWNLOADS, mode=0o700, exist_ok=True)
jobs_lock = threading.Lock()
slots = threading.Semaphore(2)                                   # at most 2 downloads at once


def video_url(raw):
    """Turn a pasted link into a plain single-video URL, or None if it isn't a YouTube video link."""
    raw = (raw or "").strip()
    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw
    try:
        u = urlparse(raw)
    except ValueError:
        return None
    host = (u.hostname or "").lower()
    if host not in YT_HOSTS:
        return None
    vid = None
    if host == "youtu.be":
        vid = u.path.strip("/").split("/")[0]
    elif u.path == "/watch":
        m = re.search(r"(?:^|&)v=([\w-]{11})", u.query)
        vid = m.group(1) if m else None
    else:
        m = re.match(r"^/(?:shorts|live|embed|v)/([\w-]{11})", u.path)
        vid = m.group(1) if m else None
    if not vid or not YT_ID.match(vid):
        return None
    return "https://www.youtube.com/watch?v=" + vid               # drops playlist/radio parameters


def set_job(job_id, **changes):
    with jobs_lock:
        jobs[job_id].update(changes)


def last_error(lines):
    for line in reversed(lines):
        if line.startswith("ERROR:"):
            msg = line[6:].strip()
            msg = re.sub(r"^\[[^\]]+\]\s*[\w-]+:\s*", "", msg)     # "[youtube] abc123: Video unavailable"
            return msg[:200]
    return "The download failed."


def run_youtube(job_id, url, artist, album, title="", dest="library"):
    with slots:
        set_job(job_id, state="downloading")
        ytdlp = shutil.which("yt-dlp")
        if not ytdlp or not shutil.which("ffmpeg"):
            set_job(job_id, state="error", error="yt-dlp or ffmpeg isn't installed on the server.")
            return

        with tempfile.TemporaryDirectory(prefix="yt-") as tmp:
            cmd = [
                ytdlp,
                "--no-playlist", "--no-warnings", "--newline", "--no-cache-dir",
                "--match-filter", f"!is_live & duration < {MAX_MINUTES * 60}",
                "--max-filesize", "500M",
                "-x", "--audio-format", "mp3", "--audio-quality", "0",
                "--embed-metadata",
                "--progress-template",
                "download:PROGRESS %(progress.downloaded_bytes)s/%(progress.total_bytes,progress.total_bytes_estimate)s",
                "-o", os.path.join(tmp, "%(title).150B.%(ext)s"),
                "--", url,
            ]
            lines = []
            try:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, errors="replace", cwd=tmp)
                started = time.time()
                for line in p.stdout:
                    line = line.strip()
                    lines.append(line)
                    lines[:] = lines[-40:]
                    m = PROGRESS.match(line)
                    if m and m.group(2) != "NA" and int(m.group(2)) > 0:
                        set_job(job_id, percent=min(100, int(int(m.group(1)) * 100 / int(m.group(2)))))
                    elif line.startswith("[ExtractAudio]"):
                        set_job(job_id, state="converting", percent=100)
                    if time.time() - started > 20 * 60:
                        p.kill()
                        lines.append("ERROR: It took longer than 20 minutes.")
                        break
                p.wait(timeout=60)
            except Exception as e:
                set_job(job_id, state="error", error=f"Couldn't run yt-dlp ({e}).")
                return

            found = glob.glob(os.path.join(tmp, "*.mp3"))
            if p.returncode != 0 or not found:
                if not found and any("does not pass filter" in l for l in lines):
                    msg = f"Skipped: live streams and videos over {MAX_MINUTES} minutes aren't allowed."
                elif not found and any("File is larger than max-filesize" in l for l in lines):
                    msg = "Skipped: that video is too large."
                else:
                    msg = last_error(lines)
                set_job(job_id, state="error", error=msg)
                return

            src = found[0]
            video_title = os.path.splitext(os.path.basename(src))[0]
            song = title or clean_name(video_title, 150) or "YouTube audio"
            set_job(job_id, title=video_title)

            if dest == "device":
                keep = os.path.join(DOWNLOADS, job_id + ".mp3")
                try:
                    shutil.move(src, keep)
                except OSError:
                    set_job(job_id, state="error", error="Couldn't keep the file on the server.")
                    return
                name = (f"{artist} - {song}" if artist else song)[:180] + ".mp3"
                set_job(job_id, state="done", percent=100, keep=keep, filename=name)
                return

            try:
                out, target, shown = open_new_song(artist, album, song)
            except SaveError as e:
                set_job(job_id, state="error", error=str(e))
                return
            try:
                with out, open(src, "rb") as f:
                    shutil.copyfileobj(f, out, 1024 * 1024)
            except Exception:
                remove_quietly(target)
                set_job(job_id, state="error", error="Couldn't save to the music drive.")
                return
            set_job(job_id, state="done", percent=100, path=shown)


@app.post("/music/api/youtube")
def youtube_start():
    url = video_url(request.form.get("url", ""))
    if not url:
        return fail("Paste a link to one YouTube video (youtube.com, youtu.be or music.youtube.com).")
    dest = "device" if request.form.get("dest") == "device" else "library"
    artist = clean_name(request.form.get("artist", ""))
    if not artist and dest == "library":
        return fail("Type an artist name.")
    album = clean_name(request.form.get("album", ""))
    title = clean_name(request.form.get("title", ""), 150)

    now = time.time()
    job_id = uuid.uuid4().hex
    with jobs_lock:
        for old in [k for k, j in jobs.items() if now - j["created"] > JOB_HOURS * 3600]:
            if jobs[old].get("keep"):
                remove_quietly(jobs[old]["keep"])
            del jobs[old]
        if sum(j["state"] in ("queued", "downloading", "converting") for j in jobs.values()) >= 10:
            return fail("Too many downloads are waiting. Try again in a few minutes.", 429)
        jobs[job_id] = dict(created=now, state="queued", percent=0, title=None, path=None, error=None, url=url,
                            keep=None, filename=None)

    threading.Thread(target=run_youtube, args=(job_id, url, artist, album, title, dest), daemon=True).start()
    return jsonify(ok=True, job=job_id)


@app.get("/music/api/youtube/<job_id>")
def youtube_status(job_id):
    with jobs_lock:
        j = jobs.get(job_id)
        if not j:
            return fail("That download isn't known (the server may have restarted).", 404)
        reply = {k: j[k] for k in ("state", "percent", "title", "path", "error")}
        if j.get("keep") and j["state"] == "done":
            reply["file"] = f"/music/api/youtube/{job_id}/file"
            reply["filename"] = j["filename"]
        return jsonify(ok=True, **reply)


@app.get("/music/api/youtube/<job_id>/file")
def youtube_file(job_id):
    with jobs_lock:
        j = jobs.get(job_id)
        keep = j and j.get("keep")
        name = j and j.get("filename")
    if not keep or not os.path.isfile(keep):
        return fail("That file is gone (files are kept for an hour). Start the download again.", 404)
    return send_file(keep, mimetype="audio/mpeg", as_attachment=True, download_name=name, max_age=0)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, threaded=True)
