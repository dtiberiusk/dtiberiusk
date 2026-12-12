"""
Music upload service for dtiberiusk.com

The upload page (music/upload/index.html) sends one song per request to   POST /music/api/upload

  Form fields:
    file    (required)  an .mp3, up to 100 MB (Cloudflare's own limit per request is 100 MB)
    artist  (required)  folder name under /mnt/media/Music
    album   (optional)  folder inside the artist folder; blank = loose song in the artist folder

  If an artist or album folder already exists with different capitals ("the beatles" vs "The Beatles"),
  the existing folder is used, so the player doesn't show the same artist twice.
  A song that is already there is never overwritten.

  Answers with JSON:  {"ok": true, "path": "Artist/Album/song.mp3"}   or   {"ok": false, "error": "..."}

It only listens on 127.0.0.1:5001. Caddy puts the /music password in front of it.
"""
import os
import re
import unicodedata

from flask import Flask, jsonify, request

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
    song = clean_name(base, 150)
    if not song:
        return fail("That file name has no usable characters.")

    head = f.stream.read(4)
    if not looks_like_mp3(head):
        return fail(f"{f.filename} doesn't look like an mp3.")

    root = os.path.realpath(MUSIC_ROOT)
    if not os.path.isdir(root):
        return fail("The music drive isn't available right now.", 503)

    artist = existing_or_new(root, artist)
    folder = os.path.join(root, artist)
    rel = [artist]
    if album:
        album = existing_or_new(folder, album)
        folder = os.path.join(folder, album)
        rel.append(album)

    target = os.path.realpath(os.path.join(folder, song + ".mp3"))
    if os.path.commonpath([root, target]) != root:               # belt and braces: stay inside the music folder
        return fail("Bad name.")
    rel.append(song + ".mp3")
    shown = "/".join(rel)

    try:
        os.makedirs(folder, exist_ok=True)
        out = open(target, "xb")                                 # "x": fails if the song is already there
    except FileExistsError:
        return fail(f"{shown} is already in the library.", 409)
    except OSError as e:
        return fail(f"Couldn't save to the music drive ({e.strerror}).", 500)

    try:
        with out:
            out.write(head)
            while chunk := f.stream.read(1024 * 1024):
                out.write(chunk)
    except Exception:
        try:
            os.remove(target)                                    # don't leave half a song behind
        except OSError:
            pass
        return fail("The upload was cut off. Try again.", 500)

    return jsonify(ok=True, path=shown)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)
