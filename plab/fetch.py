"""Paste-a-link: download a photo or video from a web address so it can be checked.

Safety first, because a server that fetches addresses for you can be tricked into reaching places it should not:
  * only http and https, no user:password@ in the address
  * the host name is resolved and EVERY address must be a public internet address. Your own machine, your home
    network, link-local/cloud-metadata addresses and Tailscale (100.64.x.x) addresses are refused
  * the connection goes to the address that was checked (not looked up again), and every redirect is checked the same way
  * size and time limits, and the downloaded bytes must really be an image or a video
Social sites (Instagram, TikTok, X, Facebook, YouTube...) re-compress everything and strip the evidence, so a copy
from there is marked "limited evidence". If yt-dlp is installed it is used for those sites (only for the listed hosts).
Turn the whole feature off with PLAB_LINKS=off.
"""
from __future__ import annotations

import http.client
import ipaddress
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import time
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

from . import media

SOCIAL = ("instagram.com", "cdninstagram.com", "tiktok.com", "tiktokcdn.com", "facebook.com", "fbcdn.net", "fb.watch", "x.com", "twitter.com",
          "twimg.com", "youtube.com", "youtu.be", "reddit.com", "redd.it", "vimeo.com", "threads.net", "pinterest.com", "snapchat.com",
          "whatsapp.net", "line-scdn.net", "discordapp.com", "discordapp.net")
YTDLP_HOSTS = ("instagram.com", "tiktok.com", "facebook.com", "fb.watch", "x.com", "twitter.com", "youtube.com", "youtu.be", "reddit.com",
               "vimeo.com", "threads.net")
LIMITED_MSG = ("This copy came from a social site. Those sites re-compress every photo and video and strip the hidden data, "
               "so there is much less evidence to check. Expect more \"can't tell\". The original file from whoever made it is better.")


class FetchError(Exception):
    """Carries a plain-words message that is safe to show."""


def links_enabled() -> bool:
    return os.environ.get("PLAB_LINKS", "").strip().lower() not in ("off", "0", "false", "no")


def host_matches(host: str, domains) -> bool:
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in domains)


def _is_public(ip: str) -> bool:
    a = ipaddress.ip_address(ip)
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped:
        a = a.ipv4_mapped
    return a.is_global and not a.is_multicast


def _resolve(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise FetchError("Could not find that website. Check the link.")
    return sorted({i[4][0] for i in infos})


def _public_addresses(host: str, port: int) -> list[str]:
    ips = _resolve(host, port)
    if not ips or not all(_is_public(ip) for ip in ips):
        raise FetchError("That address points inside a private network or this machine, so it is blocked.")
    return ips


def _connect(host: str, port: int, https: bool, timeout: float):
    ips = _public_addresses(host, port)
    last = None
    for ip in ips:
        try:
            sock = socket.create_connection((ip, port), timeout=timeout)
        except OSError as e:
            last = e
            continue
        if https:
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
            conn = http.client.HTTPSConnection(host, port, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.sock = sock                                   # talk to the address we just checked
        return conn
    raise FetchError(f"Could not connect to that website ({last.__class__.__name__}).")


def clean_url(url: str) -> str:
    """The address without the part after ? or # (those can carry private tokens). For notes and logs."""
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.hostname or "", p.path, "", ""))


def parse(url: str):
    url = (url or "").strip()
    if len(url) > 2000:
        raise FetchError("That link is too long.")
    p = urlsplit(url)
    if p.scheme not in ("http", "https"):
        raise FetchError("Only web links that start with http:// or https:// work.")
    if not p.hostname:
        raise FetchError("That does not look like a web link.")
    if p.username or p.password:
        raise FetchError("Links with a user name or password in them are not allowed.")
    try:
        port = p.port or (443 if p.scheme == "https" else 80)
    except ValueError:
        raise FetchError("That link has a bad port number.")
    return p, port


def _name_from(resp, p) -> str:
    cd = resp.getheader("Content-Disposition") or ""
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', cd)
    raw = unquote(m.group(1)) if m else unquote(os.path.basename(p.path)) or p.hostname
    name = re.sub(r"[^\w.\- ]", "_", raw)[:100].strip(" .") or "download"
    return name


def _ext_for(kind_head: bytes) -> str:
    from . import library
    return library._ext_for(kind_head)


def fetch(url: str, dest_dir: str, max_bytes: int, timeout: float = 30, deadline_s: float = 180, max_redirects: int = 5) -> dict:
    """Download one file. Returns {'path','name','host','limited','url'}. Raises FetchError with a plain message."""
    start = time.time()
    current = url
    for _ in range(max_redirects + 1):
        p, port = parse(current)
        conn = _connect(p.hostname, port, p.scheme == "https", timeout)
        try:
            target = (p.path or "/") + ("?" + p.query if p.query else "")
            conn.request("GET", target, headers={"Host": p.netloc, "User-Agent": "Mozilla/5.0 (compatible; ProvenanceLab)",
                                                 "Accept": "image/*,video/*;q=0.9,*/*;q=0.5", "Accept-Encoding": "identity"})
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if not loc:
                    raise FetchError("The site sent a broken redirect.")
                current = urljoin(current, loc)
                continue
            if resp.status != 200:
                hint = " Many sites block downloads like this. Save the file and drop it in instead." if resp.status in (401, 403, 429) else ""
                raise FetchError(f"The site answered with an error ({resp.status}).{hint}")
            ctype = (resp.getheader("Content-Type") or "").lower()
            try:
                clen = int(resp.getheader("Content-Length") or 0)
            except ValueError:
                clen = 0
            if clen > max_bytes:
                raise FetchError(f"That file is too big (over {max_bytes >> 20} MB).")
            if "text/html" in ctype:
                raise FetchError("That link is a web page, not a photo or video file. Social and news pages usually can't be fetched. "
                                 "Open the page, save the photo or video, then drop the file in.")
            fd, path = tempfile.mkstemp(prefix="plab_url_", suffix=".bin", dir=dest_dir)
            size = 0
            head = b""
            try:
                with os.fdopen(fd, "wb") as out:
                    while True:
                        if time.time() - start > deadline_s:
                            raise FetchError("The download took too long.")
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        if not head:
                            head = chunk[:64]
                        size += len(chunk)
                        if size > max_bytes:
                            raise FetchError(f"That file is too big (over {max_bytes >> 20} MB).")
                        out.write(chunk)
            except (OSError, http.client.HTTPException) as e:
                os.unlink(path)
                raise FetchError(f"The download was interrupted ({e.__class__.__name__}).")
            except BaseException:
                os.unlink(path)
                raise
            kind = media.sniff(head)
            if kind not in ("image", "video"):
                os.unlink(path)
                raise FetchError("That link did not give a photo or video file that this tool can read (it must be JPG, PNG, WebP, GIF, BMP, MP4, MOV or WebM).")
            name = _name_from(resp, p)
            if not os.path.splitext(name)[1]:
                name += "." + ("mp4" if kind == "video" else _ext_for(head))
            return {"path": path, "name": name, "host": p.hostname, "url": clean_url(current), "limited": host_matches(p.hostname, SOCIAL)}
        finally:
            conn.close()
    raise FetchError("The link redirects too many times.")


def ytdlp_available() -> bool:
    return shutil.which("yt-dlp") is not None


def fetch_social(url: str, dest_dir: str, max_bytes: int, timeout: float = 300) -> dict:
    """Use yt-dlp for the listed social hosts. Needs yt-dlp installed. Best effort: these sites change often."""
    p, _ = parse(url)
    if not host_matches(p.hostname, YTDLP_HOSTS):
        raise FetchError("This link is not on a supported site.")
    exe = shutil.which("yt-dlp")
    if not exe:
        raise FetchError("yt-dlp is not installed.")
    work = tempfile.mkdtemp(prefix="plab_ytdlp_", dir=dest_dir)
    cmd = [exe, "--no-playlist", "--no-part", "--quiet", "--no-warnings", "--socket-timeout", "20", "--max-filesize", str(max_bytes),
           "-o", "item.%(ext)s", "--", url]
    try:
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise FetchError("yt-dlp took too long.")
    files = [f for f in os.listdir(work) if os.path.isfile(os.path.join(work, f))]
    if r.returncode != 0 or not files:
        last = (r.stderr or "").strip().splitlines()[-1:] or [""]
        raise FetchError("yt-dlp could not get that post (" + re.sub(r"[^\x20-\x7e]", "?", last[0])[:140] + "). Private posts and changes on the site are common causes.")
    src = os.path.join(work, files[0])
    with open(src, "rb") as fh:
        kind = media.sniff(fh.read(64))
    if kind not in ("image", "video"):
        raise FetchError("yt-dlp returned something that is not a photo or video.")
    fd, path = tempfile.mkstemp(prefix="plab_url_", suffix=".bin", dir=dest_dir)
    os.close(fd)
    shutil.move(src, path)
    shutil.rmtree(work, ignore_errors=True)
    return {"path": path, "name": files[0], "host": p.hostname, "url": clean_url(url), "limited": True}


def get(url: str, dest_dir: str, max_bytes: int) -> dict:
    """Pick the right way to fetch this link."""
    p, _ = parse(url)
    if host_matches(p.hostname, YTDLP_HOSTS) and ytdlp_available():
        return fetch_social(url, dest_dir, max_bytes)
    return fetch(url, dest_dir, max_bytes)
